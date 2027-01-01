# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

cimport awkward._cpp.kernels as kernels
from awkward._backends.backend cimport Backend
from awkward._regularize cimport is_array_like, is_integer, is_integer_like
from awkward.contents.bitmaskedarray cimport BitMaskedArray
from awkward.contents.bytemaskedarray cimport ByteMaskedArray
from awkward.contents.content cimport Content, first
from awkward.contents.emptyarray cimport EmptyArray
from awkward.contents.indexedarray cimport IndexedArray
from awkward.contents.indexedoptionarray cimport IndexedOptionArray
from awkward.contents.listarray cimport ListArray
from awkward.contents.listoffsetarray cimport ListOffsetArray
from awkward.contents.numpyarray cimport NumpyArray
from awkward.contents.recordarray cimport RecordArray
from awkward.contents.regulararray cimport RegularArray, new_regulararray
from awkward.contents.unionarray cimport UnionArray
from awkward.contents.unmaskedarray cimport UnmaskedArray
from awkward.index cimport Index, Index64, last_of

import math
import operator

import awkward as ak
from awkward._nplikes import to_nplike
from awkward._nplikes.dispatch import nplike_of_obj
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import is_unknown_scalar
from awkward._regularize import is_sized_iterable
from awkward._typing import TYPE_CHECKING, Sequence, TypeAlias, TypeVar

if TYPE_CHECKING:
    from awkward._nplikes.numpy_like import ArrayLike, NumpyLike

np = NumpyMetadata.instance()


SliceItem: TypeAlias = "int | slice | str | Ellipsis | ArrayLike | Content | None"


cdef object _clip(object x, object limit):
    # most slice items are None, and `is_integer` is slow for them
    if x is None or not is_integer(x):
        return x
    return max(-limit, min(x, limit))


cpdef object normalize_slice(object slice_, object nplike):
    """
    Args:
        slice_: slice object
        nplike: NumpyLike of array

    Return a slice of (start, stop, step) for which the slice items have been
    normalized into index types.

    Raises a ValueError for a zero step, as NumPy does.
    """

    start = slice_.start
    stop = slice_.stop
    step = slice_.step

    # a zero step would loop forever in the kernels, which advance with `j += step`
    if step is not None and step is not unknown_length and not is_unknown_scalar(step):
        try:
            step_as_index = operator.index(step)
        except TypeError:
            pass
        else:
            if step_as_index == 0:
                raise ValueError("slice step cannot be zero")

    if nplike.known_data:
        # kernels take 64-bit integers, of which the largest one means None, and add
        # the step to positions
        return slice(
            _clip(start, ak._util.kMaxInt64),
            _clip(stop, ak._util.kMaxInt64),
            _clip(step, ak._util.kMaxInt64 // 2),
        )
    # Unknown lengths mean that the slice index is unknown
    else:
        start = nplike.shape_item_as_index(start) if start is unknown_length else start
        stop = nplike.shape_item_as_index(stop) if stop is unknown_length else stop
        step = nplike.shape_item_as_index(step) if step is unknown_length else step

        return slice(start, stop, step)


T = TypeVar("T")


class _NoHead:
    def __repr__(self):
        return f"{__name__}.NO_HEAD"


cdef object NO_HEAD = _NoHead()
S = TypeVar("S", bound=Sequence)


cpdef tuple head_tail(object sequence):
    if len(sequence) == 0:
        return NO_HEAD, ()
    else:
        return sequence[0], sequence[1:]


cpdef tuple prepare_advanced_indexing(
    object items, Backend backend, bint broadcast_integers=True
):
    """Broadcast index objects to satisfy NumPy indexing rules

    Args:
        items: iterable of index items.
        backend: backend of items
        broadcast_integers: if False, leave integers as they are

    Returns a tuple of broadcasted index items.

    Raises a ValueError if an invalid-style index is used, and a TypeError if an invalid
    index item type is given.
    """
    # NumPy broadcasts the positions that a boolean array selects, not the array
    nplike = backend.nplike
    expanded = []
    mask_lengths = []
    for item in items:
        if (
            nplike.is_own_array(item)
            and np.issubdtype(item.dtype, np.bool_)
            and item.ndim != 0
        ):
            expanded.extend(nplike.nonzero(item))
            mask_lengths.extend(item.shape)
        else:
            expanded.append(item)
            mask_lengths.append(None)
    items = expanded

    # First identify which items need to be broadcast
    broadcastable_index = []
    broadcastable = []
    n_awkward_contents = 0
    for item in items:
        if isinstance(item, Content):
            n_awkward_contents += 1
        if (
            isinstance(
                item,
                (
                    slice,
                    list,  # of strings
                    ListOffsetArray,
                    IndexedOptionArray,
                    str,
                ),
            )
            or item is np.newaxis
            or item is Ellipsis
            or (not broadcast_integers and is_integer_like(item))
        ):
            broadcastable_index.append(None)
        else:
            # this includes integers (which broadcast to arrays)
            broadcastable_index.append(len(broadcastable))
            broadcastable.append(item)

    # Now ensure that we don't have mixed Awkward-NumPy style indexing
    if n_awkward_contents > 1 or (n_awkward_contents == 1 and len(broadcastable) != 0):
        raise ValueError(
            "cannot mix Awkward slicing (using an array with missing or variable-length lists in the slice) with "
            "NumPy advanced slicing (using more than one broadcastable array or integer in the slice), "
            "though you can perform multiple slices "
        )

    # There is nothing else to do for slices, field names and Awkward Arrays
    if len(broadcastable) == 0:
        return tuple(items)

    # Then broadcast the index items
    broadcasted = nplike.broadcast_arrays(*[nplike.asarray(x) for x in broadcastable])

    # And re-assemble the index with the broadcasted items
    prepared = []
    for i_broadcast, item, mask_length in zip(
        broadcastable_index, items, mask_lengths, strict=True
    ):
        # Non-broadcasted item
        if i_broadcast is None:
            prepared.append(item)
            continue

        x = broadcasted[i_broadcast]
        if len(x.shape) == 0:
            prepared.append(x)
        elif np.issubdtype(x.dtype, np.int64):
            prepared.append(Index64(nplike.reshape(x, (-1,))))
            prepared[-1].metadata["shape"] = x.shape
        elif np.issubdtype(x.dtype, np.integer):
            prepared.append(
                Index64(
                    nplike.reshape(nplike.astype(x, dtype=np.int64), (-1,))
                )
            )
            prepared[-1].metadata["shape"] = x.shape
        else:
            raise TypeError(
                "array slice must be an array of integers or booleans, not\n\n    {}".format(
                    repr(x).replace("\n", "\n    ")
                )
            )

        # The dimension that a boolean array slices has to have the same length
        if mask_length is not None:
            prepared[-1].metadata["mask_length"] = mask_length

    # Finally, ensure that we don't have an unsupported mode of NumPy indexing
    # We do this here, rather than above the broadcast, because unlike the
    # Awkward-NumPy case, we don't want to treat integer indices as "advanced"
    # indices, i.e. `0, :, 0` should not trigger this case, but `0, :, [0]` should
    # (it is broadcast to `[0], :, [0]`)
    # We'll perform this validation using a simple finite-state machine
    it = iter(prepared)
    # Find an array
    for item in it:
        if isinstance(item, Index):
            break
    # Then find a separator
    for item in it:
        if (item is np.newaxis) or (item is Ellipsis) or isinstance(item, slice):
            break
    # Now error if we find another array
    for item in it:
        if isinstance(item, Index):
            raise ValueError(
                "NumPy advanced indexing with array indices separated by None "
                "(np.newaxis), Ellipsis, or slice are not permitted with Awkward Arrays"
            )
    return tuple(prepared)


cpdef object normalize_integer_like(object x):
    if is_array_like(x):
        if np.issubdtype(x.dtype, np.integer) and x.ndim == 0:
            return x
        else:
            raise TypeError("only 0D integer arrays are considered integral")
    else:
        return operator.index(x)


cpdef object normalise_item(object item, Backend backend):
    """
    Args:
        item: content to normalise
        backend: backend of the result

    Normalise each slice item into a fixed set of possible types, such as slices
    integers, strings, np.newaxis, Ellipsis, bare integer arrays, or ragged arrays
    of integers.
    """
    # Basic indices
    if is_integer_like(item):
        return normalize_integer_like(item)

    elif isinstance(item, slice):
        return normalize_slice(item, nplike=backend.nplike)

    elif isinstance(item, str):
        return item

    elif item is np.newaxis:
        return item

    elif item is Ellipsis:
        return item

    elif isinstance(item, ak.highlevel.Array):
        return normalise_item(item.layout, backend)

    # Advanced / Ragged / Masked index items
    elif isinstance(item, EmptyArray):
        return normalise_item(item.to_NumpyArray(np.int64), backend)

    elif isinstance(item, NumpyArray):
        return to_nplike(item.data, backend.nplike)

    elif isinstance(item, RegularArray):
        # Pure NumPy arrays (without masks) follow NumPy advanced indexing
        # If we can produce such a content, return the underlying NumPy array
        # Otherwise, we probably have options or are not purelist_regular, etc.
        # As such, we then follow Awkward indexing. This logic should follow
        # the generic `isinstance(item, ak.contents.Content)` case below
        as_numpy = item.maybe_to_NumpyArray()

        if as_numpy is None:
            out = _normalise_item_nested(item).to_backend(backend)
            assert not isinstance(out, NumpyArray)
            return out
        else:
            return to_nplike(
                as_numpy.data, backend.nplike, from_nplike=as_numpy.backend.nplike
            )

    # Ragged indexing should be performed with integer contents
    elif isinstance(item, Content):
        out = _normalise_item_nested(item)
        if isinstance(out, NumpyArray):
            return out.to_backend(backend).data
        elif is_jagged_bool(out):
            nextout = _normalise_item_bool_to_int(out, backend)
            nextout.index.metadata["mask_length"] = out.length
            return nextout
        else:
            return out.to_backend(backend)

    # Fallback for sized objects
    elif is_sized_iterable(item):
        # Do we have an array
        nplike = nplike_of_obj(item, default=None)
        # We can end up with non-array objects associated with an nplike
        if nplike is not None and nplike.is_own_array(item):
            layout = ak.operations.ak_to_layout._impl(
                item,
                allow_record=False,
                allow_unknown=False,
                none_policy="error",
                regulararray=False,
                use_from_iter=False,
                primitive_policy="error",
                string_policy="as-characters",
            )
            return normalise_item(layout, backend)

        # Empty index array
        elif len(item) == 0:
            return backend.nplike.empty(0, dtype=np.int64)

        # List of strings
        elif all([isinstance(x, str) for x in item]):
            return list(item)

        # Other iterable
        else:
            layout = ak.operations.ak_to_layout._impl(
                item,
                allow_record=False,
                allow_unknown=False,
                none_policy="error",
                regulararray=False,
                use_from_iter=True,
                primitive_policy="error",
                string_policy="as-characters",
            )
            return normalise_item(layout, backend)

    else:
        raise TypeError(
            "only integers, slices (`:`), ellipsis (`...`), np.newaxis (`None`), "
            "integer/boolean arrays (possibly with variable-length nested "
            "lists or missing values), field name (str) or names (non-tuple "
            "iterable of str) are valid indices for slicing, not\n\n    "
            + repr(item).replace("\n", "\n    ")
        )


cpdef list normalise_items(object where, Backend backend):
    # First prepare items for broadcasting into like-types
    return [normalise_item(x, backend=backend) for x in where]


cdef Content _normalise_item_RegularArray_to_ListOffsetArray64(Content item):
    if isinstance(item, RegularArray):
        next = item.to_ListOffsetArray64()
        return ListOffsetArray(
            next.offsets,
            _normalise_item_RegularArray_to_ListOffsetArray64(next.content),
            parameters=item.parameters,
        )

    elif isinstance(item, NumpyArray) and item.purelist_depth == 1:
        return item

    else:
        raise AssertionError(type(item))


cdef Content _normalise_item_nested(Content item):
    if isinstance(item, EmptyArray):
        # policy: unknown -> int
        return _normalise_item_nested(item.to_NumpyArray(np.int64))

    elif isinstance(item, NumpyArray) and issubclass(
        item.dtype.type, (bool, np.bool_, np.integer)
    ):
        if issubclass(item.dtype.type, (bool, np.bool_, np.int64)):
            next = item
        else:
            next = NumpyArray(
                item.backend.nplike.astype(item.data, np.int64),
                parameters=item.parameters,
                backend=item.backend,
            )
        # Any NumpyArray at this point is part of a non-Numpy indexing
        # slice item. Therefore, we want to invoke ragged indexing by
        # converting N-dimensional layouts to ListOffsetArray, and converting the
        # dtype to int if not a supported index type
        return _normalise_item_RegularArray_to_ListOffsetArray64(next.to_RegularArray())

    elif isinstance(
        item,
        (
            ListOffsetArray,
            ListArray,
            RegularArray,
        ),
    ):
        # drop any content before the first list and after the last one
        next = item.to_ListOffsetArray64(True)
        return ListOffsetArray(
            next.offsets,
            _normalise_item_nested(next.content[: next.offsets[-1]]),
            parameters=item.parameters,
        )

    elif isinstance(
        item,
        (
            IndexedArray,
            IndexedOptionArray,
            ByteMaskedArray,
            BitMaskedArray,
            UnmaskedArray,
        ),
    ) and isinstance(
        item.content,
        (
            IndexedArray,
            IndexedOptionArray,
            ByteMaskedArray,
            BitMaskedArray,
            UnmaskedArray,
        ),
    ):
        return _normalise_item_nested(item)

    elif isinstance(
        item,
        IndexedArray,
    ):
        next = item.project()
        return _normalise_item_nested(next)

    elif isinstance(
        item,
        IndexedOptionArray,
    ):
        nextindex = item.backend.nplike.astype(
            item.index.data, dtype=np.int64
        )  # this ALWAYS copies
        nonnull = nextindex >= 0

        projected = item.content._carry(Index64(nextindex[nonnull]), False)

        # content has been projected; index must agree
        nextindex[nonnull] = item.backend.nplike.arange(
            projected.length, dtype=np.int64
        )

        return IndexedOptionArray(
            Index64(nextindex),
            _normalise_item_nested(projected),
            parameters=item.parameters,
        )

    elif isinstance(
        item,
        (
            ByteMaskedArray,
            BitMaskedArray,
            UnmaskedArray,
        ),
    ):
        is_valid = item.mask_as_bool(valid_when=True)
        positions_where_valid = item.backend.nplike.nonzero(is_valid)[0]

        nextcontent = _normalise_item_nested(
            item.content._carry(Index64(positions_where_valid), False)
        )

        nextindex = item.backend.nplike.full(is_valid.shape[0], -1, dtype=np.int64)
        nextindex[positions_where_valid] = item.backend.nplike.arange(
            positions_where_valid.shape[0], dtype=np.int64
        )

        return IndexedOptionArray(
            Index64(nextindex, nplike=item.backend.nplike),
            nextcontent,
            parameters=item.parameters,
        )

    elif isinstance(item, UnionArray):
        raise TypeError(
            "irreducible unions (different types at the same level in an array) can't be used as slices"
        )

    elif isinstance(item, RecordArray):
        raise TypeError("record arrays can't be used as slices")

    else:
        raise TypeError(
            "only integers, slices (`:`), ellipsis (`...`), np.newaxis (`None`), "
            "integer/boolean arrays (possibly with variable-length nested "
            "lists or missing values), field name (str) or names (non-tuple "
            "iterable of str) are valid indices for slicing, not\n\n    "
            + repr(item).replace("\n", "\n    ")
        )


cpdef bint is_jagged_bool(Content slicecontent) except -1:
    if slicecontent.is_option:
        slicecontent = slicecontent.content
    return slicecontent.is_numpy and np.issubdtype(slicecontent.dtype, np.bool_)


cpdef Content normalise_jagged(Index starts, Index stops, Content content):
    """
    Args:
        starts: starts of the lists of a slice
        stops: stops of the lists of a slice
        content: content of the lists of a slice

    Returns the lists without gaps between them. There are gaps if some of the lists
    that they slice are missing, for example.
    """
    cdef bint known_data = content._backend.known_data
    out = ListArray(starts, stops, content).to_ListOffsetArray64(known_data)
    if known_data and out.content is not content and not content.is_numpy:
        # the lists have been moved, so options have to be normalised again
        out = _normalise_item_nested(out)
    return out


cpdef Content normalise_jagged_bool(Index starts, Index stops, Content content):
    """
    Like #normalise_jagged, but the content is booleans, of which some may be missing,
    and the lists have the positions of the ones that are True.

    The lists that these booleans slice call this function, after they have compared
    the lengths, because lists of positions can have any length.
    """
    cdef Content item = normalise_jagged(starts, stops, content)
    return _normalise_item_bool_to_int(item, item._backend)


cpdef Content _normalise_item_bool_to_int(Content item, Backend backend):
    """
    Args:
        item: content to normalise, whose lists have no gaps between them
        backend: backend of the result

    Normalise boolean mask advanced indices into integer advanced indices.
    """
    cdef Backend item_backend = item._backend
    cdef Index nextoffsets

    # actually convert leaf-node booleans to integers
    if (
        isinstance(item, ListOffsetArray)
        and isinstance(item.content, NumpyArray)
        and np.issubdtype(item.content.dtype, np.bool_)
    ):
        if item_backend.known_data:
            nplike = item_backend.nplike
            offsets = (<ListOffsetArray>item)._offsets
            flat_mask = item.content.data[: last_of(offsets)]

            # bool and int8 have the same width, so this is a view, not a copy
            mask_data = nplike.ascontiguousarray(flat_mask).view(np.int8)
            nextoffsets = Index64.empty(offsets.length_(), nplike)
            carrylength = nplike.index_as_shape_item(nplike.count_nonzero(mask_data))
            nextcarry = Index64.empty(carrylength, nplike)
            item_backend.maybe_kernel_error(
                kernels.awkward_ListOffsetArray_getitem_boolmask(
                    item_backend,
                    nextoffsets._data,
                    nextcarry._data,
                    mask_data,
                    offsets._data,
                    item.length,
                    carrylength,
                )
            )
            nextcontent = nextcarry._data

        else:
            item._touch_data(recursive=True)
            nextoffsets = item.offsets
            nextcontent = item_backend.nplike.empty(unknown_length, dtype=np.int64)

        return ListOffsetArray(
            nextoffsets,
            NumpyArray(nextcontent, backend=item_backend),
        ).to_backend(backend)

    elif (
        isinstance(item, ListOffsetArray)
        and isinstance(item.content, IndexedOptionArray)
        and isinstance(item.content.content, NumpyArray)
        and np.issubdtype(item.content.content.dtype, np.bool_)
    ):
        if item_backend.known_data:
            item = ListOffsetArray(item.offsets, item.content[: item.offsets[-1]])

            # missing values as any integer other than -1 are extremely rare
            isnegative = item.content.index.data < 0
            if item_backend.nplike.any(item.content.index.data < -1):
                safeindex = item.content.index.data.copy()
                safeindex[isnegative] = -1
            else:
                safeindex = item.content.index.data

            # expanded is a new buffer (can be modified in-place)
            if item.content.content.data.shape[0] > 0:
                expanded = item.content.content.data[safeindex]
            else:
                expanded = item.content.content.backend.nplike.ones(
                    safeindex.shape[0], dtype=np.bool_
                )

            localindex = ak._do.local_index(item, axis=1)

            # nextcontent does not include missing values
            expanded[isnegative] = False
            nextcontent = localindex.content.data[expanded]

            # list offsets do include missing values
            expanded[isnegative] = True
            cumsum = item_backend.nplike.empty(expanded.shape[0] + 1, dtype=np.int64)

            cumsum[0] = 0
            item_backend.nplike.cumsum(expanded, maybe_out=cumsum[1:])
            item_offsets = item_backend.nplike.asarray(item.offsets.data)
            nextoffsets = Index(cumsum[item_offsets])

            # outindex fits into the lists; non-missing are sequential
            outindex = Index64(
                item_backend.nplike.full(nextoffsets[-1], -1, dtype=np.int64)
            )
            outindex[~isnegative[expanded]] = item_backend.nplike.arange(
                nextcontent.shape[0], dtype=np.int64
            )

        else:
            item._touch_data(recursive=False)
            nextoffsets = item.offsets
            outindex = item.content.index
            nextcontent = item_backend.nplike.empty(unknown_length, dtype=np.int64)

        return ListOffsetArray(
            nextoffsets,
            IndexedOptionArray(
                outindex,
                NumpyArray(nextcontent, backend=item_backend),
            ),
        ).to_backend(backend)

    elif isinstance(item, IndexedOptionArray):
        if isinstance(item.content, NumpyArray) and issubclass(
            item.content.dtype.type, (bool, np.bool_)
        ):
            if item_backend.known_data:
                # missing values as any integer other than -1 are extremely rare
                isnegative = item.index.data < 0
                if item_backend.nplike.any(item.index.data < -1):
                    safeindex = item.index.data.copy()
                    safeindex[isnegative] = -1
                else:
                    safeindex = item.index.data

                # expanded is a new buffer (can be modified in-place)
                if item.content.data.shape[0] > 0:
                    expanded = item.content.data[safeindex]
                else:
                    expanded = item.content.backend.nplike.ones(
                        safeindex.shape[0], dtype=np.bool_
                    )

                # nextcontent does not include missing values
                expanded[isnegative] = False
                nextcontent = item_backend.nplike.nonzero(expanded)[0]

                # outindex does include missing values
                expanded[isnegative] = True
                lenoutindex = item_backend.nplike.count_nonzero(expanded)

                # non-missing are sequential
                non_negative = item_backend.nplike.logical_not(isnegative[expanded])
                outindex = Index64(
                    item_backend.nplike.full(lenoutindex, -1, dtype=np.int64)
                )
                outindex[to_nplike(non_negative, item_backend.nplike)] = (
                    item_backend.nplike.arange(nextcontent.shape[0], dtype=np.int64)
                )

            else:
                item._touch_data(recursive=False)
                outindex = item.index
                nextcontent = item_backend.nplike.empty(unknown_length, dtype=np.int64)

            return IndexedOptionArray(
                outindex,
                NumpyArray(nextcontent, backend=item_backend),
            ).to_backend(backend)

        else:
            return IndexedOptionArray(
                item.index, _normalise_item_bool_to_int(item.content, backend)
            ).to_backend(backend)

    elif isinstance(item, NumpyArray):
        assert item.data.shape == (item.length,)
        return item

    else:
        raise AssertionError(type(item))


cpdef Content getitem_next_array_wrap(
    Content outcontent, object shape, object outer_length
):
    for i in range(len(shape))[::-1]:
        # the number of lists, which the content does not tell for size 0
        length = math.prod(shape[:i], start=outer_length)
        size = shape[i]
        if size is None:
            size = 1
        outcontent = new_regulararray(outcontent, size, length, parameters=None)
    return outcontent
