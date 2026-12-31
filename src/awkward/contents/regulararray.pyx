# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

from awkward._extension_types cimport check_signals
cimport awkward._cpp.kernels as kernels
from awkward._meta.meta cimport IS_LIST, IS_REGULAR, Meta
from awkward._slicing cimport (
    NO_HEAD,
    getitem_next_array_wrap,
    head_tail,
    normalize_integer_like,
)
from awkward.contents.content cimport (
    Content,
    copy_context,
    LazyLengthContent,
    check_string_content,
)
from awkward.contents.indexedoptionarray cimport IndexedOptionArray
from awkward.contents.listoffsetarray cimport ListOffsetArray
from awkward.contents.numpyarray cimport NumpyArray
from awkward.contents.recordarray cimport RecordArray
from awkward.contents.unmaskedarray cimport UnmaskedArray
from awkward.index cimport Index, Index64

import copy
from collections.abc import Mapping, MutableMapping, Sequence

import awkward as ak
from awkward._backends.backend import Backend
from awkward._layout import maybe_posaxis
from awkward._nplikes.array_like import ArrayLike, maybe_materialize
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.shape import unknown_length
from awkward._parameters import (
    parameters_intersect,
    parameters_union,
)
from awkward._regularize import is_integer, is_integer_like
from awkward._typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Self,
    SupportsIndex,
)
from awkward._util import UNSET
from awkward.errors import AxisError
from awkward.forms.form import Form, FormKeyPathT
from awkward.forms.regularform import RegularForm

if TYPE_CHECKING:
    from awkward._slicing import SliceItem

np = NumpyMetadata.instance()
numpy = Numpy.instance()


cdef object _calculate_regulararray_length(
    Content content, object size, object zeros_length, bint materialize=False
):
    length = content.length_() if materialize else content.maybe_length()
    if size is unknown_length or (length is unknown_length and size != 0):
        return unknown_length
    elif size != 0:
        return length // size  # floor division
    else:
        return zeros_length


cdef RegularArray new_regulararray(
    Content content, object size, object zeros_length, object parameters
):
    """RegularArray(content, size, zeros_length, parameters=parameters) with valid arguments."""
    if parameters is not None and parameters.get("__array__") is not None:
        return RegularArray(content, size, zeros_length, parameters=parameters)
    cdef RegularArray out = RegularArray.__new__(RegularArray)
    out._content = content
    out._size = size
    out._length = _calculate_regulararray_length(content, size, zeros_length)
    out._parameters = parameters
    out._backend = content._backend
    out.count_nesting()
    return out


cdef class RegularArray(LazyLengthContent):
    """RegularArray(content, size, zeros_length=0, zeros_length_generator=None, *, parameters=None)
--

    RegularArray describes lists that all have the same length, the single
    integer `size`. Its underlying `content` is a flattened view of the data;
    that is, each list is not stored separately in memory, but is inferred as a
    subinterval of the underlying data.

    If the `content` length is not an integer multiple of `size`, then the length
    of the RegularArray is truncated to the largest integer multiple.

    An extra field `zeros_length` is ignored unless the `size` is zero. This sets the
    length of the RegularArray in only those cases, so that it is possible for an
    array to contain a non-zero number of zero-length lists with regular type.

    A multidimensional #ak.contents.NumpyArray is equivalent to a one-dimensional
    #ak.layout.NumpyArray nested within several RegularArrays, one for each
    dimension. However, RegularArrays can be used to make lists of any other type.

    Like #ak.contents.ListArray and #ak.contents.ListOffsetArray, a RegularArray can
    represent strings if its `__array__` parameter is `"string"` (UTF-8 assumed) or
    `"bytestring"` (no encoding assumed) and it contains an #ak.contents.NumpyArray
    of `dtype=np.uint8` whose `__array__` parameter is `"char"` (UTF-8 assumed) or
    `"byte"` (no encoding assumed).

    RegularArray corresponds to an Apache Arrow
    [FixedSizeList](https://arrow.apache.org/docs/format/Columnar.html#fixed-size-list-layout).

    To illustrate how the constructor arguments are interpreted, the following is a
    simplified implementation of `__init__`, `__len__`, and `__getitem__`::

        class RegularArray(Content):
            def __init__(self, content, size, zeros_length=0):
                assert isinstance(content, Content)
                assert isinstance(size, int)
                assert isinstance(zeros_length, int)
                assert size >= 0
                if size != 0:
                    length = len(content) // size  # floor division
                else:
                    assert zeros_length >= 0
                    length = zeros_length
                self.content = content
                self.size = size
                self.length = length

            def __len__(self):
                return self.length

            def __getitem__(self, where):
                if isinstance(where, int):
                    if where < 0:
                        where += len(self)
                    assert 0 <= where < len(self)
                    return self.content[(where) * self.size : (where + 1) * self.size]

                elif isinstance(where, slice) and where.step is None:
                    start = where.start * self.size
                    stop = where.stop * self.size
                    zeros_length = where.stop - where.start
                    return RegularArray(
                        self.content[start:stop], self.size, zeros_length
                    )

                elif isinstance(where, str):
                    return RegularArray(self.content[where], self.size, self.length)

                else:
                    raise AssertionError(where)
    """

    is_list = True
    is_regular = True
    form_cls = RegularForm
    _state_names = (
        "_content",
        "_size",
        "_length",
        "_zeros_length_generator",
        "_backend",
        "_parameters",
    )

    def __cinit__(self):
        self.flags = IS_LIST | IS_REGULAR

    cdef Meta content_(self):
        return self._content

    cdef int set_state(self, dict state) except -1:
        self._content = state["_content"]
        self._size = state["_size"]
        return LazyLengthContent.set_state(self, state)

    def __init__(
        self,
        content,
        size,
        zeros_length=0,
        zeros_length_generator=None,
        *,
        parameters=None,
    ):
        if not isinstance(content, Content):
            raise TypeError(
                f"{type(self).__name__} 'content' must be a Content subtype, not {content!r}"
            )
        if size is unknown_length:
            if content.backend.nplike.known_data:
                raise TypeError(
                    f"{type(self).__name__} 'size' must be a non-negative integer for backends with known shapes, not None"
                )
        elif not (is_integer(size) and size >= 0):
            raise TypeError(
                f"{type(self).__name__} 'size' must be a non-negative integer, not {size}"
            )

        if zeros_length is not unknown_length and not (
            is_integer(zeros_length) and zeros_length >= 0
        ):
            raise TypeError(
                f"{type(self).__name__} 'zeros_length' must be a non-negative integer, not {zeros_length}"
            )

        if parameters is not None:
            check_string_content(self, parameters, content)

        self._content = content
        self._size = size
        self.init_length(
            _calculate_regulararray_length(content, size, zeros_length),
            zeros_length_generator,
        )
        self._init(parameters, content.backend)

    @property
    def size(self):
        return self._size

    @property
    def content(self) -> Content:
        return self._content

    def copy(
        self,
        content=UNSET,
        size=UNSET,
        zeros_length=UNSET,
        zeros_length_generator=UNSET,
        *,
        parameters=UNSET,
    ):
        generator = self._zeros_length_generator
        return RegularArray(
            self._content if content is UNSET else content,
            self._size if size is UNSET else size,
            self._length if zeros_length is UNSET else zeros_length,
            generator
            if zeros_length_generator is UNSET
            else zeros_length_generator,
            parameters=self._parameters if parameters is UNSET else parameters,
        )

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        return self.copy(
            content=copy.deepcopy(self._content, memo),
            parameters=copy.deepcopy(self._parameters, memo),
        )

    @classmethod
    def simplified(
        cls,
        content,
        size,
        zeros_length=0,
        zeros_length_generator=None,
        *,
        parameters=None,
    ):
        return cls(
            content, size, zeros_length, zeros_length_generator, parameters=parameters
        )

    @property
    def offsets(self) -> Index:
        return self._compact_offsets64(True)

    @property
    def starts(self) -> Index:
        return self._compact_offsets64(True)[:-1]

    @property
    def stops(self):
        return self._compact_offsets64(True)[1:]

    def _form_with_key(self, getkey: Callable[[Content], str | None]) -> RegularForm:
        form_key = getkey(self)
        return self.form_cls(
            self._content._form_with_key(getkey),
            self._size,
            parameters=self._parameters,
            form_key=form_key,
        )

    def _form_with_key_path(self, path: FormKeyPathT) -> RegularForm:
        return self.form_cls(
            self._content._form_with_key_path((*path, None)),
            self._size,
            parameters=self._parameters,
            form_key=repr(path),
        )

    def _to_buffers(
        self,
        form: Form,
        getkey: Callable[[Content, Form, str], str],
        container: MutableMapping[str, ArrayLike],
        backend: Backend,
        byteorder: str,
    ):
        assert isinstance(form, self.form_cls)
        self._content._to_buffers(form.content, getkey, container, backend, byteorder)

    def _to_typetracer(self, forget_length: bool) -> Self:
        return RegularArray(
            self._content._to_typetracer(forget_length),
            self._size,
            unknown_length if forget_length else self._length,
            parameters=self._parameters,
        )

    def _touch_data(self, recursive: bool):
        if recursive:
            self._content._touch_data(recursive)

    def _touch_shape(self, recursive: bool):
        if recursive:
            self._content._touch_shape(recursive)

    cdef object compute_length(self, object generator):
        length = _calculate_regulararray_length(
            self._content,
            self._size,
            unknown_length if generator is None else generator(),
            materialize=True,
        )
        assert is_integer(length), (
            f"RegularArray length must be an integer for an array with concrete data, not {type(length)}"
        )
        return length

    @property
    def _zeros_length_generator(self):
        return self.get_generator()

    def __repr__(self):
        return self._repr("", "", "")

    def _repr(self, indent, pre, post):
        out = [indent, pre, "<RegularArray size="]
        out.append(repr(str(self._size)))
        out.append(" len=")
        out.append(repr(str(ak._util.maybe_length_of(self))))
        out.append(">")
        out.extend(self._repr_extra(indent + "    "))
        out.append("\n")
        out.append(self._content._repr(indent + "    ", "<content>", "</content>\n"))
        out.append(indent + "</RegularArray>")
        out.append(post)
        return "".join(out)

    def to_ListOffsetArray64(self, start_at_zero: bool = False) -> ListOffsetArray:
        offsets = self._compact_offsets64(start_at_zero)
        return self._broadcast_tooffsets64(offsets)

    def to_RegularArray(self):
        return self

    def maybe_to_NumpyArray(self) -> NumpyArray | None:
        content = self._content[: self.length_() * self._size].maybe_to_NumpyArray()

        if content is not None:
            shape = (self.length_(), self._size, *content.data.shape[1:])
            return NumpyArray(
                self._backend.nplike.reshape(content.data, shape),
                parameters=parameters_union(self._parameters, content.parameters),
                backend=content.backend,
            )
        else:
            return None

    cpdef Content _getitem_nothing(self):
        return self._content._getitem_range(0, 0)

    def _is_getitem_at_placeholder(self) -> bool:
        return False

    def _is_getitem_at_virtual(self) -> bool:
        return False

    cpdef object _getitem_at(self, object where):
        nplike = self._backend.nplike
        where = nplike.regularize_index_for_length(where, self.length_())
        size_scalar = nplike.shape_item_as_index(self._size)
        start, stop = where * size_scalar, (where + 1) * size_scalar
        return self._content._getitem_range(start, stop)

    cpdef Content _getitem_range(self, object start, object stop):
        nplike = self._backend.nplike
        if not self._backend.known_data:
            self._touch_shape(recursive=False)
            return self

        stop = max(start, stop)
        zeros_length = nplike.index_as_shape_item(stop - start)
        size = self._size
        return new_regulararray(
            self._content._getitem_range(start * size, stop * size),
            size,
            zeros_length,
            self._parameters,
        )

    def _getitem_field(
        self, where: str | SupportsIndex, only_fields: tuple[str, ...] = ()
    ) -> Content:
        generator = self._zeros_length_generator
        return RegularArray(
            self._content._getitem_field(where, only_fields),
            self._size,
            self._length,
            generator,
            parameters=None,
        )

    def _getitem_fields(
        self, where: list[str | SupportsIndex], only_fields: tuple[str, ...] = ()
    ) -> Content:
        generator = self._zeros_length_generator
        return RegularArray(
            self._content._getitem_fields(where, only_fields),
            self._size,
            self._length,
            generator,
            parameters=None,
        )

    def _carry(self, Index carry, allow_lazy: bool) -> Content:
        assert isinstance(carry, Index)

        where = carry._data

        copied = allow_lazy == "copied"
        if not issubclass(where.dtype.type, np.int64):
            where = self._backend.nplike.astype(where, dtype=np.int64)
            copied = True

        negative = where < 0
        if self._backend.known_data:
            if self._backend.nplike.any(negative):
                if not copied:
                    where = where.copy()
                    copied = True
                where[negative] += self.length_()

            if self._backend.nplike.any(where >= self.length_()):
                raise ak._errors.index_error(self, where)

        if where.shape[0] is unknown_length or self._size is unknown_length:
            nextcarry = Index64.empty(unknown_length, self._backend.nplike)
        else:
            nextcarry = Index64.empty(
                where.shape[0] * self._size, self._backend.nplike
            )
        assert nextcarry._nplike is self._backend.nplike
        self._maybe_index_error(
            kernels.awkward_RegularArray_getitem_carry(
                self._backend,
                nextcarry._data,
                where,
                where.shape[0],
                self._size,
            ),
            slicer=carry,
        )

        return RegularArray(
            self._content._carry(nextcarry, allow_lazy),
            self._size,
            where.shape[0],
            parameters=self._parameters,
        )

    def _compact_offsets64(self, start_at_zero):
        nplike = self._backend.nplike
        if self._size is not unknown_length and self._size == 0:
            return Index64.zeros(self.length_() + 1, nplike=nplike)
        else:
            return Index64(
                nplike.arange(
                    0,
                    nplike.shape_item_as_index(self.length_() * self._size) + 1,
                    nplike.shape_item_as_index(self._size),
                    dtype=np.int64,
                ),
                nplike=nplike,
            )

    def _broadcast_tooffsets64(self, Index offsets) -> ListOffsetArray:
        self._touch_data(recursive=False)
        offsets._touch_data()

        nplike = self._backend.nplike
        assert offsets._nplike is nplike
        if offsets.length_() is not unknown_length and offsets.length_() == 0:
            raise AssertionError(
                "broadcast_tooffsets64 can only be used with non-empty offsets"
            )
        elif nplike.known_data and offsets[0] != 0:
            raise AssertionError(
                f"broadcast_tooffsets64 can only be used with offsets that start at 0, not {offsets[0]}"
            )
        elif (
            offsets.length_() is not unknown_length
            and self.length_() is not unknown_length
            and offsets.length_() - 1 != self.length_()
        ):
            raise AssertionError(
                f"cannot broadcast RegularArray of length {self.length_()} to length {offsets.length_() - 1}"
            )

        if self._size is not unknown_length and self._size == 1:
            count = offsets._data[1:] - offsets._data[:-1]
            # Sanity check that our kernel isn't losing values here
            assert (
                not self._backend.known_data
                or count.size is unknown_length
                or count.size == 0
                or count.dtype == np.intp
                or self._backend.nplike.max(count) <= np.iinfo(np.intp).max
            )
            carry = Index64(
                nplike.repeat(
                    nplike.arange(
                        nplike.shape_item_as_index(self.length_()), dtype=np.int64
                    ),
                    nplike.astype(count, np.intp),
                ),
                nplike=nplike,
            )
            next_content = self._content._carry(carry, True)
        else:
            this_offsets = self._compact_offsets64(True)
            if nplike.known_data and not nplike.array_equal(
                offsets._data, this_offsets.data
            ):
                raise ValueError("cannot broadcast nested list")

            next_content = self._content[: offsets[-1]]
        return ListOffsetArray(
            offsets, next_content, parameters=self._parameters
        )

    def _getitem_next_jagged(
        self, Index slicestarts, Index slicestops, slicecontent: Content, tail
    ) -> Content:
        out = self.to_ListOffsetArray64(True)
        return out._getitem_next_jagged(slicestarts, slicestops, slicecontent, tail)

    def _getitem_next(
        self,
        head: SliceItem | tuple,
        tail: tuple[SliceItem, ...],
        Index advanced,
    ) -> Content:
        nplike = self._backend.nplike

        if head is NO_HEAD:
            return self

        elif is_integer_like(head):
            nexthead, nexttail = head_tail(tail)
            nextcarry = Index64.empty(self.length_(), nplike)
            assert nextcarry._nplike is nplike
            head = normalize_integer_like(head)
            self._maybe_index_error(
                kernels.awkward_RegularArray_getitem_next_at(
                    self._backend,
                    nextcarry._data,
                    head,
                    self.length_(),
                    self._size,
                ),
                slicer=head,
            )
            nextcontent = self._content._carry(nextcarry, True)
            return nextcontent._getitem_next(nexthead, nexttail, advanced)

        elif isinstance(head, slice):
            nexthead, nexttail = head_tail(tail)
            start, _stop, step, nextsize = nplike.derive_slice_for_length(
                head, length=self._size
            )

            nextcarry = Index64.empty(self.length_() * nextsize, nplike)
            assert nextcarry._nplike is nplike
            self._maybe_index_error(
                kernels.awkward_RegularArray_getitem_next_range(
                    self._backend,
                    nextcarry._data,
                    start,
                    step,
                    self.length_(),
                    self._size,
                    nextsize,
                ),
                slicer=head,
            )

            nextcontent = self._content._carry(nextcarry, True)

            if advanced is None or (
                advanced.length_() is not unknown_length and advanced.length_() == 0
            ):
                return RegularArray(
                    nextcontent._getitem_next(nexthead, nexttail, advanced),
                    nextsize,
                    self.length_(),
                    parameters=self._parameters,
                )
            else:
                nextadvanced = Index64.empty(nextcarry.length_(), nplike)
                advanced = advanced.to_nplike(nplike)
                assert nextadvanced._nplike is nplike and advanced._nplike is nplike
                self._maybe_index_error(
                    kernels.awkward_RegularArray_getitem_next_range_spreadadvanced(
                        self._backend,
                        nextadvanced._data,
                        advanced._data,
                        self.length_(),
                        nextsize,
                    ),
                    slicer=head,
                )
                return RegularArray(
                    nextcontent._getitem_next(nexthead, nexttail, nextadvanced),
                    nextsize,
                    self.length_(),
                    parameters=self._parameters,
                )

        elif isinstance(head, str):
            return self._getitem_next_field(head, tail, advanced)

        elif isinstance(head, list):
            return self._getitem_next_fields(head, tail, advanced)

        elif head is np.newaxis:
            return self._getitem_next_newaxis(tail, advanced)

        elif head is Ellipsis:
            return self._getitem_next_ellipsis(tail, advanced)

        elif isinstance(head, Index64):
            self._maybe_mask_length_error(
                head.metadata.get("mask_length"), self._size, head.data
            )
            head = head.to_nplike(nplike)
            flathead = nplike.reshape(nplike.asarray(head.data), (-1,))
            regular_flathead = Index64.empty(flathead.shape[0], nplike)
            assert regular_flathead._nplike is nplike
            self._maybe_index_error(
                kernels.awkward_RegularArray_getitem_next_array_regularize(
                    self._backend,
                    regular_flathead._data,
                    flathead,
                    flathead.shape[0],
                    self._size,
                ),
                slicer=head,
            )

            nexthead, nexttail = head_tail(tail)
            if advanced is None or (
                advanced.length_() is not unknown_length and advanced.length_() == 0
            ):
                nextcarry = Index64.empty(
                    self.length_() * flathead.shape[0],
                    nplike,
                )
                nextadvanced = Index64.empty(nextcarry.length_(), nplike)
                assert (
                    nextcarry._nplike is nplike
                    and nextadvanced._nplike is nplike
                    and regular_flathead._nplike is nplike
                )
                self._maybe_index_error(
                    kernels.awkward_RegularArray_getitem_next_array(
                        self._backend,
                        nextcarry._data,
                        nextadvanced._data,
                        regular_flathead._data,
                        self.length_(),
                        regular_flathead.length_(),
                        self._size,
                    ),
                    slicer=head,
                )
                nextcontent = self._content._carry(nextcarry, True)

                out = nextcontent._getitem_next(nexthead, nexttail, nextadvanced)
                if advanced is None:
                    return getitem_next_array_wrap(
                        out, head.metadata.get("shape", (head.length,)), self.length_()
                    )
                else:
                    return out

            elif self._size == 0:
                nextcarry = Index64.empty(0, nplike)
                nextadvanced = Index64.empty(0, nplike)
                nextcontent = self._content._carry(nextcarry, True)
                return nextcontent._getitem_next(nexthead, nexttail, nextadvanced)

            else:
                nextcarry = Index64.empty(self.length_(), nplike)
                nextadvanced = Index64.empty(self.length_(), nplike)
                advanced = advanced.to_nplike(nplike)
                assert (
                    nextcarry._nplike is nplike
                    and nextadvanced._nplike is nplike
                    and advanced._nplike is nplike
                    and regular_flathead._nplike is nplike
                )
                self._maybe_index_error(
                    kernels.awkward_RegularArray_getitem_next_array_advanced(
                        self._backend,
                        nextcarry._data,
                        nextadvanced._data,
                        advanced._data,
                        regular_flathead._data,
                        self.length_(),
                        self._size,
                    ),
                    slicer=head,
                )
                nextcontent = self._content._carry(nextcarry, True)
                return nextcontent._getitem_next(nexthead, nexttail, nextadvanced)

        elif isinstance(head, ListOffsetArray):
            headlength = head.length
            head = head.to_backend(self._backend)

            if advanced is not None:
                raise ak._errors.index_error(
                    self,
                    head,
                    "cannot mix jagged slice with NumPy-style advanced indexing",
                )

            if self._backend.known_data and head.length != self._size:
                raise ak._errors.index_error(
                    self,
                    head,
                    f"cannot fit jagged slice with length {head.length} into {type(self).__name__} of size {self._size}",
                )

            if self.length_() is not unknown_length and self.length_() == 1:
                # there is only one list, for which the slice is not repeated
                down = self._content._getitem_next_jagged(
                    head.starts, head.stops, head._content, tail
                )
                return RegularArray(down, head.length, 1, parameters=self._parameters)

            multistarts = Index64.empty(head.length * self.length_(), nplike)
            multistops = Index64.empty(head.length * self.length_(), nplike)

            assert head.offsets.nplike is nplike
            self._maybe_index_error(
                kernels.awkward_RegularArray_getitem_jagged_expand(
                    self._backend,
                    multistarts._data,
                    multistops._data,
                    head.offsets.data,
                    head.length,
                    self.length_(),
                ),
                slicer=head,
            )
            down = self._content._getitem_next_jagged(
                multistarts, multistops, head._content, tail
            )

            return RegularArray(
                down, headlength, self.length_(), parameters=self._parameters
            )

        elif isinstance(head, IndexedOptionArray):
            return self._getitem_next_missing(head, tail, advanced)

        else:
            raise AssertionError(repr(head))

    def _offsets_and_flattened(self, axis: int, depth: int) -> tuple[Index, Content]:
        return self.to_ListOffsetArray64(True)._offsets_and_flattened(axis, depth)

    def _mergemany(self, others: Sequence[Content]) -> Content:
        if len(others) == 0:
            return self

        if any(x.is_option for x in others):
            return UnmaskedArray(self)._mergemany(others)

        # Regularize NumpyArray into RegularArray (or NumpyArray if 1D)
        others = [
            o.to_RegularArray() if isinstance(o, NumpyArray) else o
            for o in others
        ]

        if all(x.is_regular and x.size == self.size for x in others):
            parameters = self._parameters
            tail_contents = []
            zeros_length = self.length_()
            for x in others:
                parameters = parameters_intersect(parameters, x._parameters)
                tail_contents.append(x._content[: x.length * x._size])
                zeros_length += x.length

            return RegularArray(
                self._content[: self.length_() * self._size]._mergemany(tail_contents),
                self._size,
                zeros_length,
                parameters=parameters,
            )

        else:
            return self.to_ListOffsetArray64(True)._mergemany(others)

    def _fill_none(self, value: Content) -> Content:
        return RegularArray(
            self._content._fill_none(value),
            self._size,
            self.length_(),
            parameters=self._parameters,
        )

    def _local_index(self, axis, depth):
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            return self._local_index_axis0()
        elif posaxis is not None and posaxis + 1 == depth + 1:
            localindex = Index64.empty(
                self.length_() * self._size, nplike=self._backend.nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_RegularArray_localindex(
                    self._backend,
                    localindex._data,
                    self._size,
                    self.length_(),
                )
            )
            return RegularArray(
                NumpyArray(localindex._data), self._size, self.length_()
            )
        else:
            return RegularArray(
                self._content._local_index(axis, depth + 1), self._size, self.length_()
            )

    def _numbers_to_type(self, name, including_unknown):
        return RegularArray(
            self._content._numbers_to_type(name, including_unknown),
            self._size,
            self.length_(),
            parameters=self._parameters,
        )

    def _is_unique(self, negaxis, starts, offsets, outlength):
        if self.length_() == 0:
            return True

        return self.to_ListOffsetArray64(True)._is_unique(
            negaxis,
            starts,
            offsets,
            outlength,
        )

    def _unique(self, negaxis, starts, offsets, outlength):
        if self.length_() == 0:
            return self
        out = self.to_ListOffsetArray64(True)._unique(
            negaxis,
            starts,
            offsets,
            outlength,
        )

        if isinstance(out, RegularArray):
            if isinstance(out._content, ListOffsetArray):
                return RegularArray(
                    out._content.to_RegularArray(),
                    out._size,
                    out.length,
                    parameters=out._parameters,
                )

        return out

    def _argsort_next(
        self, negaxis, starts, shifts, offsets, outlength, ascending, stable
    ):
        next = self.to_ListOffsetArray64(True)
        out = next._argsort_next(
            negaxis, starts, shifts, offsets, outlength, ascending, stable
        )

        if isinstance(out, RegularArray):
            if isinstance(out._content, ListOffsetArray):
                return RegularArray(
                    out._content.to_RegularArray(),
                    out._size,
                    out.length,
                    parameters=out._parameters,
                )

        return out

    def _sort_next(self, negaxis, starts, offsets, outlength, ascending, stable):
        out = self.to_ListOffsetArray64(True)._sort_next(
            negaxis, starts, offsets, outlength, ascending, stable
        )
        return out

    def _combinations(self, n, replacement, recordlookup, parameters, axis, depth):
        cdef Index tocarryraw
        nplike = self._backend.nplike

        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            return self._combinations_axis0(n, replacement, recordlookup, parameters)
        elif posaxis is not None and posaxis + 1 == depth + 1:
            if (
                self.parameter("__array__") == "string"
                or self.parameter("__array__") == "bytestring"
            ):
                raise ValueError(
                    "ak.combinations does not compute combinations of the characters of a string; please split it into lists"
                )

            size = self._size
            if replacement:
                size = size + (n - 1)
            thisn = n
            if thisn > size:
                combinationslen = 0
            elif thisn == size:
                combinationslen = 1
            else:
                if thisn * 2 > size:
                    thisn = size - thisn
                combinationslen = size
                for j in range(2, thisn + 1):
                    combinationslen = combinationslen * (size - j + 1)
                    combinationslen = combinationslen // j

            totallen = combinationslen * self.length_()
            tocarryraw = Index.empty(n, dtype=np.intp, nplike=nplike)
            tocarry = []
            for i in range(n):
                ptr = Index64.empty(
                    totallen,
                    nplike=nplike,
                    dtype=np.int64,
                )
                tocarry.append(ptr)
                if self._backend.known_data:
                    tocarryraw[i] = ptr.ptr

            toindex = Index64.empty(n, nplike, dtype=np.int64)
            fromindex = Index64.empty(n, nplike, dtype=np.int64)

            if self._size != 0:
                assert toindex._nplike is nplike and fromindex._nplike is nplike
                self._backend.maybe_kernel_error(
                    kernels.awkward_RegularArray_combinations_64(
                        self._backend,
                        tocarryraw._data,
                        toindex._data,
                        fromindex._data,
                        n,
                        replacement,
                        self._size,
                        self.length_(),
                    )
                )

            contents = []
            length = UNSET
            for ptr in tocarry:
                contents.append(self._content._carry(ptr, True))
                length = contents[-1].length
            assert length is not UNSET
            recordarray = RecordArray(
                contents,
                recordlookup,
                length,
                parameters=parameters,
                backend=self._backend,
            )
            return RegularArray(
                recordarray, combinationslen, self.length_(), parameters=self._parameters
            )
        else:
            length = self.length_() * self._size
            next = self._content._getitem_range(
                0, nplike.shape_item_as_index(length)
            )._combinations(n, replacement, recordlookup, parameters, axis, depth + 1)
            return RegularArray(
                next, self._size, self.length_(), parameters=self._parameters
            )

    def _reduce_next(
        self,
        reducer,
        negaxis,
        starts,
        shifts,
        offsets,
        outlength,
        mask,
        keepdims,
        behavior,
    ):
        if self.parameter("__array__") in ("string", "bytestring"):
            raise TypeError(
                "cannot reduce strings or bytestrings: the reduction would act on "
                "their bytes, one character position at a time"
            )

        nplike = self._backend.nplike
        branch, depth = self.branch_depth
        nextlen = self.length_() * self._size

        if not branch and negaxis == depth:
            nextcarry = Index64.empty(nextlen, nplike=nplike)
            nextoutlength = outlength * self._size
            nextoffsets = Index64.empty(nextoutlength + 1, nplike=nplike)

            assert (
                offsets.nplike is nplike
                and nextcarry._nplike is nplike
                and nextoffsets.nplike is nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_RegularArray_reduce_nonlocal_preparenext_64(
                    self._backend,
                    nextcarry._data,
                    nextoffsets.data,
                    offsets.data,
                    self._size,
                    self.length_(),
                    outlength,
                )
            )

            # In the offsets representation, nextstarts is just nextoffsets[:-1]
            # (no parents->nextstarts derivation needed).
            nextstarts = nextoffsets[:-1]

            if reducer.needs_position:
                # Regular rows introduce no shifts, but option parents may do so.
                nextshifts = Index64.zeros(nextcarry.length_(), nplike=nplike)
                if shifts is not None and self._size != 0:
                    nextrows = nextcarry._data // self._size
                    nextparents = (
                        nplike.searchsorted(offsets.data, nextrows, side="right") - 1
                    )
                    nextshifts = Index64(
                        shifts.data[nextrows]
                        + offsets.data[nextparents]
                        - starts.data[nextparents],
                        nplike=nplike,
                    )
            else:
                nextshifts = None

            nextcontent = self._content._carry(nextcarry, False)
            outcontent = nextcontent._reduce_next(
                reducer,
                negaxis - 1,
                nextstarts,
                nextshifts,
                nextoffsets,
                nextoutlength,
                mask,
                False,
                behavior,
            )

            out = RegularArray(
                outcontent, self._size, outlength, parameters=None
            )

            if keepdims:
                out = RegularArray(out, 1, self.length_(), parameters=None)
            return out

        else:
            # Local reduction case: nextoffsets is just `arange(0, nextlen+1, size)`,
            # which is exactly what `_compact_offsets64(True)` returns. No kernel needed.
            nextoffsets = self._compact_offsets64(True)
            nextstarts = nextoffsets[:-1]

            # the content may be longer than size * length and nodes below expect
            # their offsets to cover every row
            content = self._content
            if nplike.known_data and content.length != nextlen:
                content = content._getitem_range(0, nextlen)

            outcontent = content._reduce_next(
                reducer,
                negaxis,
                nextstarts,
                shifts,
                nextoffsets,
                self.length_(),
                mask,
                keepdims,
                behavior,
            )

            # Same "is the reduction immediately below us?" handling as before,
            # unchanged because it doesn't touch parents/offsets.
            if keepdims and depth == negaxis + 1:
                assert outcontent.is_regular
            elif depth >= negaxis + 2:
                if outcontent.is_list:
                    outcontent = outcontent.to_ListOffsetArray64(False)
                    start, stop = (
                        outcontent.offsets[0],
                        outcontent.offsets[-1],
                    )
                    trimmed = outcontent.content._getitem_range(start, stop)
                    assert (
                        trimmed.length is unknown_length
                        or outcontent.length is unknown_length
                        or trimmed.length == self._size * outcontent.length
                    )
                    outcontent = RegularArray(
                        trimmed,
                        size=self._size,
                        zeros_length=self.length_(),
                    )
                else:
                    assert outcontent.is_regular

            # In the offsets representation the output offsets are the offsets we
            # already hold (the old parents->offsets conversion is unnecessary).
            assert (
                offsets.length is unknown_length
                or outlength is unknown_length
                or offsets.length == outlength + 1
            )
            outoffsets = offsets

            return ListOffsetArray(outoffsets, outcontent, parameters=None)

    def _validity_error(self, path):
        if self._backend.known_data and self.size < 0:
            return f"at {path} ({type(self)!r}): size < 0"

        return self._content._validity_error(path + ".content")

    def _nbytes_part(self):
        return self.content._nbytes_part()

    def _pad_none(self, target, axis, depth, clip):
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            return self._pad_none_axis0(target, clip)

        elif self.parameter("__array__") in ("string", "bytestring"):
            raise AxisError(f"axis={axis} exceeds the depth of this array ({depth})")

        elif posaxis is not None and posaxis + 1 == depth + 1:
            if not clip:
                if target < self._size:
                    return self
                else:
                    return self._pad_none(target, axis, depth, True)

            else:
                index = Index64.empty(
                    self.length_() * target,
                    self._backend.nplike,
                )
                assert index._nplike is self._backend.nplike
                self._backend.maybe_kernel_error(
                    kernels.awkward_RegularArray_rpad_and_clip_axis1(self._backend, index._data, target, self._size, self.length_())
                )
                next = IndexedOptionArray.simplified(
                    index, self._content, parameters=self._parameters
                )
                return RegularArray(
                    next,
                    target,
                    self.length_(),
                    parameters=self._parameters,
                )

        else:
            return RegularArray(
                self._content._pad_none(target, axis, depth + 1, clip),
                self._size,
                self.length_(),
                parameters=self._parameters,
            )

    def _to_backend_array(self, allow_missing, backend):
        array_param = self.parameter("__array__")
        if array_param == "string":
            offsets = self._compact_offsets64(True)
            # Determine the widest string (in code points)
            _max_code_points = backend.nplike.empty(1, dtype=np.int64)
            kernels.awkward_NumpyArray_prepare_utf8_to_utf32_padded(
                backend,
                self._content.data,
                offsets.data,
                offsets.length,
                _max_code_points,
            )
            max_code_points = backend.nplike.index_as_shape_item(_max_code_points[0])
            # Ensure that we have at-least length-1 bytestrings
            if max_code_points is not unknown_length:
                max_code_points = max(1, max_code_points)

            # Allocate the correct size buffer
            total_code_points = max_code_points * self.length_()
            buffer = backend.nplike.empty(total_code_points, dtype=np.uint32)

            # Fill buffer with new uint32_t
            kernels.awkward_NumpyArray_utf8_to_utf32_padded(
                self.backend,
                self._content.data,
                offsets.data,
                offsets.length,
                max_code_points,
                buffer,
            )
            return buffer.view(np.dtype(("U", max_code_points)))
        elif array_param == "bytestring":
            # Ensure that we have at-least length-1 bytestrings
            if self._size is not unknown_length and self._size == 0:
                # Create new empty-buffer
                return backend.nplike.zeros(self.length_(), dtype=np.uint8).view(
                    np.dtype(("S", 1))
                )
            else:
                return self._content.data.view(np.dtype(("S", self._size)))
        else:
            out = self._content._to_backend_array(allow_missing, backend)
            shape = (self.length_(), self._size, *out.shape[1:])

            # ShapeItem is a defined type, but some nplikes don't map onto the entire space; e.g.
            # NumPy never has `None` shape items. We require that if a shape-item is used between nplikes
            # they both be the same "known-shape-ness".
            assert self._backend.known_data == backend.nplike.known_data
            return self._backend.nplike.reshape(
                out[
                    : self._backend.nplike.shape_item_as_index(self.length_() * self._size)
                ],
                shape,
            )

    def _to_arrow(
        self,
        pyarrow: Any,
        mask_node: Content | None,
        validbytes: Content | None,
        length: int,
        options: ToArrowOptions,
    ):
        assert self._backend.known_data

        if self.parameter("__array__") == "string":
            return self.to_ListOffsetArray64(False)._to_arrow(
                pyarrow, mask_node, validbytes, length, options
            )

        is_bytestring = self.parameter("__array__") == "bytestring"

        akcontent = self._content[: length * self._size]

        if is_bytestring:
            assert isinstance(akcontent, NumpyArray)

            return pyarrow.Array.from_buffers(
                ak._connect.pyarrow.to_awkwardarrow_type(
                    pyarrow.binary(self._size),
                    options["extensionarray"],
                    options["record_is_scalar"],
                    mask_node,
                    self,
                ),
                length,
                [
                    ak._connect.pyarrow.to_validbits(validbytes),
                    pyarrow.py_buffer(
                        *maybe_materialize(akcontent.to_contiguous()._raw(numpy))
                    ),
                ],
            )

        else:
            paarray = akcontent._to_arrow(
                pyarrow, None, None, length * self._size, options
            )

            content_type = pyarrow.list_(paarray.type).value_field.with_nullable(
                akcontent._arrow_needs_option_type()
            )

            return pyarrow.Array.from_buffers(
                ak._connect.pyarrow.to_awkwardarrow_type(
                    pyarrow.list_(content_type, self._size),
                    options["extensionarray"],
                    options["record_is_scalar"],
                    mask_node,
                    self,
                ),
                length,
                [
                    ak._connect.pyarrow.to_validbits(validbytes),
                ],
                children=[paarray],
                null_count=ak._connect.pyarrow.to_null_count(
                    validbytes, options["count_nulls"]
                ),
            )

    def _remove_structure(
        self, backend: Backend, options: RemoveStructureOptions
    ) -> list[Content]:
        if (
            self.parameter("__array__") == "string"
            or self.parameter("__array__") == "bytestring"
        ):
            return [self]
        else:
            nplike = self._backend.nplike
            content = self._content[
                : nplike.shape_item_as_index(self.length_() * self._size)
            ]
            contents = content._remove_structure(backend, options)
            if options["keepdims"]:
                return [
                    RegularArray(
                        c,
                        size=c.length,
                        zeros_length=1,
                        parameters=self._parameters,
                    )
                    for c in contents
                ]
            else:
                return contents

    def _drop_none(self) -> Content:
        if self._content.dimension_optiontype:
            return self.to_ListOffsetArray64()._drop_none()
        else:
            return self

    def _recursively_apply(
        self,
        action: ImplementsApplyAction,
        depth: int,
        depth_context: Mapping[str, Any] | None,
        lateral_context: Mapping[str, Any] | None,
        options: ApplyActionOptions,
    ) -> Content | None:
        if options["regular_to_jagged"]:
            return self.to_ListOffsetArray64(False)._recursively_apply(
                action, depth, depth_context, lateral_context, options
            )

        if self._backend.known_data:
            content = self._content[: self.length_() * self._size]
        else:
            self._touch_data(recursive=False)
            content = self._content

        if options["return_array"]:

            def continuation():
                return new_regulararray(
                    content._recursively_apply(
                        action,
                        depth + 1,
                        copy_context(depth_context),
                        lateral_context,
                        options,
                    ),
                    self._size,
                    self.length_(),
                    self._parameters if options["keep_parameters"] else None,
                )

        else:

            def continuation():
                content._recursively_apply(
                    action,
                    depth + 1,
                    copy_context(depth_context),
                    lateral_context,
                    options,
                )

        result = action(
            self,
            depth=depth,
            depth_context=depth_context,
            lateral_context=lateral_context,
            continuation=continuation,
            backend=self._backend,
            options=options,
        )

        if isinstance(result, Content):
            return result
        elif result is None:
            return continuation()
        else:
            raise AssertionError(result)

    def _to_packed(self, recursive: bool = True) -> Self:
        nplike = self._backend.nplike
        length = self.length_() * self._size
        content = self._content[: nplike.shape_item_as_index(length)]

        return RegularArray(
            content.to_packed(True) if recursive else content,
            self._size,
            self.length_(),
            parameters=self._parameters,
        )

    def _to_list(self, behavior, json_conversions):
        if not self._backend.known_data:
            raise TypeError("cannot convert typetracer arrays to Python lists")

        if self.parameter("__array__") == "bytestring":
            convert_bytes = (
                None if json_conversions is None else json_conversions["convert_bytes"]
            )
            content = ak._util.tobytes(self._content.data)
            length, size = self.length_(), self._size
            out = [None] * length
            if convert_bytes is None:
                for i in range(length):
                    check_signals(i)
                    out[i] = content[(i) * size : (i + 1) * size]
            else:
                for i in range(length):
                    check_signals(i)
                    out[i] = convert_bytes(content[(i) * size : (i + 1) * size])
            return out

        elif self.parameter("__array__") == "string":
            data = self._content.data

            def tostring(x):
                return x.tobytes().decode(errors="surrogateescape")

            length, size = self.length_(), self._size
            out = [None] * length
            for i in range(length):
                check_signals(i)
                out[i] = tostring(data[(i) * size : (i + 1) * size])
            return out

        else:
            out = self._to_list_custom(behavior, json_conversions)
            if out is not None:
                return out

            content = self._content._to_list(behavior, json_conversions)
            length, size = self.length_(), self._size
            out = [None] * length
            for i in range(length):
                check_signals(i)
                out[i] = content[(i) * size : (i + 1) * size]
            return out

    def _to_backend(self, backend: Backend) -> Self:
        content = self._content.to_backend(backend)
        generator = self._zeros_length_generator
        return RegularArray(
            content,
            self._size,
            zeros_length=self._length,
            zeros_length_generator=generator,
            parameters=self._parameters,
        )

    def _materialize(self, type_) -> Self:
        content = self._content.materialize(type_)
        return RegularArray(
            content, self._size, zeros_length=self.length_(), parameters=self._parameters
        )

    @property
    def _is_all_materialized(self) -> bool:
        return self._content.is_all_materialized

    @property
    def _is_any_materialized(self) -> bool:
        return self._content.is_any_materialized

    def _is_equal_to(
        self, other: Self, index_dtype: bool, numpyarray: bool, all_parameters: bool
    ) -> bool:
        return (
            self._is_equal_to_generic(other, all_parameters)
            and (
                self._size is unknown_length
                or other.size is unknown_length
                or self._size == other.size
            )
            and self._content._is_equal_to(
                other._content, index_dtype, numpyarray, all_parameters
            )
        )
