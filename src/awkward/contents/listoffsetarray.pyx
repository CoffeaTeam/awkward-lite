# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

from awkward._extension_types cimport allow_patching, check_signals
cimport numpy as cnp

cimport awkward._cpp.kernels as kernels
from awkward._meta.meta cimport IS_LIST, Meta
from awkward._slicing cimport NO_HEAD, head_tail
from awkward.contents.content cimport Content, copy_context, check_string_content
from awkward._backends.backend cimport Backend
from awkward.contents.indexedoptionarray cimport IndexedOptionArray
from awkward.contents.listarray cimport ListArray
from awkward.contents.numpyarray cimport NumpyArray
from awkward.contents.recordarray cimport RecordArray
from awkward.contents.regulararray cimport RegularArray
from awkward.contents.unionarray cimport UnionArray
from awkward.index cimport (
    Index,
    Index32,
    Index64,
    Index8,
    IndexU32,
    first_of,
    last_of,
)

import copy
from collections.abc import Mapping, MutableMapping, Sequence

import awkward as ak
from awkward._layout import maybe_posaxis
from awkward._nplikes.array_like import ArrayLike, maybe_materialize
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.placeholder import PlaceholderArray
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import TypeTracer, is_unknown_scalar
from awkward._nplikes.virtual import VirtualNDArray
from awkward._regularize import is_integer_like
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
from awkward.forms.listoffsetform import ListOffsetForm

if TYPE_CHECKING:
    from awkward._slicing import SliceItem

np = NumpyMetadata.instance()
numpy = Numpy.instance()


cdef ListOffsetArray new_listoffsetarray(
    Index offsets, Content content, object parameters
):
    """ListOffsetArray(offsets, content, parameters=parameters) with valid arguments."""
    if parameters is not None and parameters.get("__array__") is not None:
        return ListOffsetArray(offsets, content, parameters=parameters)
    assert offsets._nplike is content._backend.nplike
    cdef ListOffsetArray out = ListOffsetArray.__new__(ListOffsetArray)
    out._offsets = offsets
    out._content = content
    out._parameters = parameters
    out._backend = content._backend
    out.count_nesting()
    return out


cdef class ListOffsetArray(Content):
    """ListOffsetArray(offsets, content, *, parameters=None)
--

    ListOffsetArray describes unequal-length lists (often called a
    "jagged" or "ragged" array). Like #ak.contents.RegularArray, the
    underlying data for all lists are in a contiguous `content`. It is
    subdivided into lists according to an `offsets` buffer, which specifies
    the starting and stopping index of each list.

    The `offsets` must have at least length 1 (corresponding to an empty array),
    but it need not start with `0` or include all of the `content`. Just as
    #ak.contents.RegularArray can have unreachable `content` if it is not
    an integer multiple of `size`, a ListOffsetArray can have unreachable
    content before the start of the first list and after the end of the last list.

    Like #ak.contents.RegularArray and #ak.contents.ListArray, a ListOffsetArray can
    represent strings if its `__array__` parameter is `"string"` (UTF-8 assumed) or
    `"bytestring"` (no encoding assumed) and it contains an #ak.contents.NumpyArray
    of `dtype=np.uint8` whose `__array__` parameter is `"char"` (UTF-8 assumed) or
    `"byte"` (no encoding assumed).

    ListOffsetArray corresponds to Apache Arrow
    [List type](https://arrow.apache.org/docs/format/Columnar.html#variable-size-list-layout).

    To illustrate how the constructor arguments are interpreted, the following is a
    simplified implementation of `__init__`, `__len__`, and `__getitem__`::

        class ListOffsetArray(Content):
            def __init__(self, offsets, content):
                assert isinstance(offsets, (Index32, IndexU32, Index64))
                assert isinstance(content, Content)
                assert len(offsets) != 0
                for i in range(len(offsets) - 1):
                    start = offsets[i]
                    stop = offsets[i + 1]
                    if start != stop:
                        assert start < stop  # i.e. start <= stop
                        assert start >= 0
                        assert stop <= len(content)
                self.offsets = offsets
                self.content = content

            def __len__(self):
                return len(self.offsets) - 1

            def __getitem__(self, where):
                if isinstance(where, int):
                    if where < 0:
                        where += len(self)
                    assert 0 <= where < len(self)
                    return self.content[self.offsets[where] : self.offsets[where + 1]]

                elif isinstance(where, slice) and where.step is None:
                    offsets = self.offsets[where.start : where.stop + 1]
                    if len(offsets) == 0:
                        offsets = [0]
                    return ListOffsetArray(offsets, self.content)

                elif isinstance(where, str):
                    return ListOffsetArray(self.offsets, self.content[where])

                else:
                    raise AssertionError(where)
    """

    is_list = True
    form_cls = ListOffsetForm
    _state_names = ("_offsets", "_content", "_backend", "_parameters")

    def __cinit__(self):
        self.flags = IS_LIST

    cdef Meta content_(self):
        return self._content

    cdef int set_state(self, dict state) except -1:
        self._offsets = state["_offsets"]
        self._content = state["_content"]
        return Content.set_state(self, state)

    def __init__(self, offsets, content, *, parameters=None):
        if not isinstance(offsets, (Index64, Index32, IndexU32)):
            raise TypeError(
                f"{type(self).__name__} 'offsets' must be an Index with dtype in (int32, uint32, int64), "
                f"not {offsets!r}"
            )
        if not isinstance(content, Content):
            raise TypeError(
                f"{type(self).__name__} 'content' must be a Content subtype, not {content!r}"
            )
        cdef Backend backend = (<Content>content)._backend
        if backend.known_data:
            length = (<Index>offsets).maybe_length()
            if length is not unknown_length and length == 0:
                raise ValueError(
                    f"{type(self).__name__} len(offsets) ({offsets.length}) must be >= 1"
                )

        if parameters is not None:
            check_string_content(self, parameters, content)

        assert (<Index>offsets)._nplike is backend.nplike

        self._offsets = offsets
        self._content = content
        self._init(parameters, backend)

    @property
    def offsets(self) -> Index:
        return self._offsets

    @property
    def content(self) -> Content:
        return self._content

    def copy(self, offsets=UNSET, content=UNSET, *, parameters=UNSET):
        return ListOffsetArray(
            self._offsets if offsets is UNSET else offsets,
            self._content if content is UNSET else content,
            parameters=self._parameters if parameters is UNSET else parameters,
        )

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        return self.copy(
            offsets=copy.deepcopy(self._offsets, memo),
            content=copy.deepcopy(self._content, memo),
            parameters=copy.deepcopy(self._parameters, memo),
        )

    @classmethod
    def simplified(cls, offsets, content, *, parameters=None):
        return cls(offsets, content, parameters=parameters)

    @property
    def starts(self) -> Index:
        return self._offsets[:-1]

    @property
    def stops(self):
        return self._offsets[1:]

    def _form_with_key(self, getkey: Callable[[Content], str | None]) -> ListOffsetForm:
        form_key = getkey(self)
        return self.form_cls(
            self._offsets.form,
            self._content._form_with_key(getkey),
            parameters=self._parameters,
            form_key=form_key,
        )

    def _form_with_key_path(self, path: FormKeyPathT) -> ListOffsetForm:
        return self.form_cls(
            self._offsets.form,
            self._content._form_with_key_path((*path, None)),
            parameters=self._parameters,
            form_key=repr(path),
        )

    def _to_buffers(
        self,
        form: Form,
        getkey: Callable[[Content, Form, str], str],
        container: MutableMapping[str, ArrayLike],
        Backend backend,
        byteorder: str,
    ):
        assert isinstance(form, self.form_cls)
        key = getkey(self, form, "offsets")
        container[key] = ak._util.native_to_byteorder(
            self._offsets.raw(backend.nplike), byteorder
        )
        self._content._to_buffers(form.content, getkey, container, backend, byteorder)

    def _to_typetracer(self, forget_length: bool) -> Self:
        offsets = self._offsets.to_nplike(TypeTracer.instance())
        return ListOffsetArray(
            offsets.forget_length() if forget_length else offsets,
            self._content._to_typetracer(forget_length),
            parameters=self._parameters,
        )

    def _touch_data(self, recursive: bool):
        self._offsets._touch_data()
        if recursive:
            self._content._touch_data(recursive)

    def _touch_shape(self, recursive: bool):
        self._offsets._touch_shape()
        if recursive:
            self._content._touch_shape(recursive)

    cdef object length_(self):
        return self._offsets.length_() - 1

    cdef object maybe_length(self):
        return self._offsets.maybe_length() - 1

    def __repr__(self):
        return self._repr("", "", "")

    def _repr(self, indent, pre, post):
        out = [indent, pre, "<ListOffsetArray len="]
        out.append(repr(str(ak._util.maybe_length_of(self))))
        out.append(">")
        out.extend(self._repr_extra(indent + "    "))
        out.append("\n")
        out.append(self._offsets._repr(indent + "    ", "<offsets>", "</offsets>\n"))
        out.append(self._content._repr(indent + "    ", "<content>", "</content>\n"))
        out.append(indent + "</ListOffsetArray>")
        out.append(post)
        return "".join(out)

    def to_ListOffsetArray64(self, start_at_zero: bool = False) -> ListOffsetArray:
        cdef Index offsets
        known_starts_at_zero = self._backend.known_data and self._offsets[0] == 0
        if start_at_zero and not known_starts_at_zero:
            offsets = Index64(
                self._offsets._data - self._offsets[0],
                nplike=self._backend.nplike,
            )
            return ListOffsetArray(
                offsets, self._content[self._offsets[0] :], parameters=self._parameters
            )
        else:
            return ListOffsetArray(
                self._offsets.to64(), self._content, parameters=self._parameters
            )

    def to_RegularArray(self):
        cdef Index _size
        start, stop = (
            self._offsets[0],
            self._offsets[
                self._backend.nplike.shape_item_as_index(self._offsets.length_() - 1)
            ],
        )
        content = self._content._getitem_range(start, stop)
        _size = Index64.empty(1, self._backend.nplike)
        assert (
            _size._nplike is self._backend.nplike
            and self._offsets._nplike is self._backend.nplike
        )
        self._backend.maybe_kernel_error(
            kernels.awkward_ListOffsetArray_toRegularArray(
                self._backend,
                _size._data,
                self._offsets._data,
                self._offsets.length_(),
            )
        )
        size = self._backend.nplike.index_as_shape_item(_size[0])
        length = self._offsets.length_() - 1
        return RegularArray(
            content, size, length, parameters=self._parameters
        )

    cpdef Content _getitem_nothing(self):
        return self._content._getitem_range(0, 0)

    def _is_getitem_at_placeholder(self) -> bool:
        return (
            isinstance(self._offsets._data, PlaceholderArray)
            or self._content._is_getitem_at_placeholder()
        )

    def _is_getitem_at_virtual(self) -> bool:
        is_virtual = (
            isinstance(self._offsets._data, VirtualNDArray)
            and not self._offsets._data.is_materialized
        )
        return is_virtual or self._content._is_getitem_at_virtual()

    cpdef object _getitem_at(self, object where):
        # Wrap `where` by length
        if not is_unknown_scalar(where) and where < 0:
            length_index = self._backend.nplike.shape_item_as_index(self.length_())
            where += length_index
        # Validate `where`
        if not (
            is_unknown_scalar(where)
            or self.length_() is unknown_length
            or (0 <= where < self.length_())
        ):
            raise ak._errors.index_error(self, where)
        start, stop = self._offsets[where], self._offsets[where + 1]
        return self._content._getitem_range(start, stop)

    cpdef Content _getitem_range(self, object start, object stop):
        if not self._backend.known_data:
            self._touch_shape(recursive=False)
            return self

        # if all lengths are known, we can check if the slice is a no-op (i.e. slicing the full array)
        if start == 0 and stop == self.length_():
            return self

        cdef Index offsets = self._offsets[start : stop + 1]
        length = offsets.length_()
        if length is not unknown_length and length == 0:
            offsets = Index(
                self._backend.nplike.zeros(1, dtype=self._offsets.dtype),
                nplike=self._backend.nplike,
            )
        return new_listoffsetarray(offsets, self._content, self._parameters)

    def _getitem_field(
        self, where: str | SupportsIndex, only_fields: tuple[str, ...] = ()
    ) -> Content:
        return ListOffsetArray(
            self._offsets,
            self._content._getitem_field(where, only_fields),
            parameters=None,
        )

    def _getitem_fields(
        self, where: list[str | SupportsIndex], only_fields: tuple[str, ...] = ()
    ) -> Content:
        return ListOffsetArray(
            self._offsets,
            self._content._getitem_fields(where, only_fields),
            parameters=None,
        )

    def _carry(self, Index carry, allow_lazy: bool) -> Content:
        assert isinstance(carry, Index)

        try:
            nextstarts = self.starts[carry._data]
            nextstops = self.stops[carry._data]
        except IndexError as err:
            raise ak._errors.index_error(self, carry._data, str(err)) from err

        return ListArray(
            nextstarts, nextstops, self._content, parameters=self._parameters
        )

    cdef Index compact_offsets(self, bint start_at_zero):
        if not start_at_zero or (
            self._backend.known_data and first_of(self._offsets) == 0
        ):
            return self._offsets
        else:
            return Index64(
                self._offsets._data - self._offsets[0],
                nplike=self._backend.nplike,
            )

    def _compact_offsets64(self, start_at_zero: bool) -> Index64:
        return self.compact_offsets(start_at_zero)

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
            and self._offsets.length_() is not unknown_length
            and offsets.length_() != self._offsets.length_()
        ):
            raise AssertionError(
                f"cannot broadcast RegularArray of length {self.length_()} to length {offsets.length_() - 1}"
            )

        # Check whether we need to slice the content, shift our offsets
        this_start = self._offsets[0]
        this_zero_offsets = self._offsets._data
        if nplike.known_data and this_start == 0:
            next_content = self._content
        else:
            this_zero_offsets = this_zero_offsets - this_start
            next_content = self._content[this_start:]

        if nplike.known_data and not nplike.array_equal(
            this_zero_offsets, offsets._data
        ):
            raise ValueError("cannot broadcast nested list")

        return ListOffsetArray(
            offsets, next_content[: offsets[-1]], parameters=self._parameters
        )

    def _getitem_next_jagged(
        self, Index slicestarts, Index slicestops, slicecontent: Content, tail
    ) -> Content:
        out = ListArray(
            self.starts, self.stops, self._content, parameters=self._parameters
        )
        return out._getitem_next_jagged(slicestarts, slicestops, slicecontent, tail)

    def _getitem_next(
        self,
        head: SliceItem | tuple,
        tail: tuple[SliceItem, ...],
        Index advanced,
    ) -> Content:
        cdef Index nextcarry
        if head is NO_HEAD:
            return self

        elif is_integer_like(head):
            assert advanced is None
            lenstarts = self._offsets.length_() - 1
            starts, stops = self.starts, self.stops
            nexthead, nexttail = head_tail(tail)
            nextcarry = Index64.empty(lenstarts, self._backend.nplike)

            assert (
                nextcarry._nplike is self._backend.nplike
                and starts.nplike is self._backend.nplike
                and stops.nplike is self._backend.nplike
            )
            self._maybe_index_error(
                kernels.awkward_ListArray_getitem_next_at(
                    self._backend,
                    nextcarry._data,
                    starts.data,
                    stops.data,
                    lenstarts,
                    head,
                ),
                slicer=head,
            )
            nextcontent = self._content._carry(nextcarry, True)
            return nextcontent._getitem_next(nexthead, nexttail, advanced)

        elif isinstance(head, slice):
            # This branch is equivalent to ListArray's; delegate to avoid
            # duplicating the kernel logic (which referenced ``self._starts``,
            # an attribute that only ListArray has).
            listarray = ListArray(
                self.starts, self.stops, self._content, parameters=self._parameters
            )
            return listarray._getitem_next(head, tail, advanced)

        elif isinstance(head, str):
            return self._getitem_next_field(head, tail, advanced)

        elif isinstance(head, list):
            return self._getitem_next_fields(head, tail, advanced)

        elif head is np.newaxis:
            return self._getitem_next_newaxis(tail, advanced)

        elif head is Ellipsis:
            return self._getitem_next_ellipsis(tail, advanced)

        elif isinstance(head, Index64):
            # This branch is equivalent to ListArray's; delegate to avoid
            # duplicating the kernel logic (which referenced ``self._starts``,
            # an attribute that only ListArray has).
            listarray = ListArray(
                self.starts, self.stops, self._content, parameters=self._parameters
            )
            return listarray._getitem_next(head, tail, advanced)

        elif isinstance(head, ListOffsetArray):
            listarray = ListArray(
                self.starts, self.stops, self._content, parameters=self._parameters
            )
            return listarray._getitem_next(head, tail, advanced)

        elif isinstance(head, IndexedOptionArray):
            return self._getitem_next_missing(head, tail, advanced)

        else:
            raise AssertionError(repr(head))

    def _offsets_and_flattened(self, axis: int, depth: int) -> tuple[Index, Content]:
        cdef Index offsets
        cdef Index tooffsets
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            raise AxisError("axis=0 not allowed for flatten")

        elif posaxis is not None and posaxis + 1 == depth + 1:
            if (
                self.parameter("__array__") == "string"
                or self.parameter("__array__") == "bytestring"
            ):
                raise ValueError(
                    "array of strings cannot be directly flattened. "
                    'To flatten this array, drop the `"__array__"="string"` parameter using '
                    "`ak.enforce_type`, `ak.with_parameter`, or `ak.without_parameters`/"
                )
            listoffsetarray = self.to_ListOffsetArray64(True)
            stop = listoffsetarray.offsets[-1]
            content = listoffsetarray.content._getitem_range(0, stop)
            return (listoffsetarray.offsets, content)

        else:
            inneroffsets, flattened = self._content._offsets_and_flattened(
                axis, depth + 1
            )
            offsets = Index64.zeros(
                0,
                nplike=self._backend.nplike,
                dtype=np.int64,
            )

            if inneroffsets.length is not unknown_length and inneroffsets.length == 0:
                return (
                    offsets,
                    ListOffsetArray(
                        self._offsets, flattened, parameters=self._parameters
                    ),
                )

            elif (
                self._offsets.length_() is not unknown_length and self._offsets.length_() == 1
            ):
                tooffsets = Index64([inneroffsets[0]])
                return (
                    offsets,
                    ListOffsetArray(tooffsets, flattened, parameters=self._parameters),
                )

            else:
                tooffsets = Index64.empty(
                    self._offsets.length_(),
                    self._backend.nplike,
                    dtype=np.int64,
                )
                assert (
                    tooffsets._nplike is self._backend.nplike
                    and self._offsets._nplike is self._backend.nplike
                    and inneroffsets.nplike is self._backend.nplike
                )
                self._backend.maybe_kernel_error(
                    kernels.awkward_ListOffsetArray_flatten_offsets(
                        self._backend,
                        tooffsets._data,
                        self._offsets._data,
                        self._offsets.length_(),
                        inneroffsets.data,
                    )
                )
                return (
                    offsets,
                    ListOffsetArray(tooffsets, flattened, parameters=self._parameters),
                )

    def _mergemany(self, others: Sequence[Content]) -> Content:
        if len(others) == 0:
            return self
        listarray = ListArray(
            self.starts, self.stops, self._content, parameters=self._parameters
        )
        out = listarray._mergemany(others)

        if all(
            isinstance(x, ListOffsetArray) and x._offsets.dtype == self._offsets.dtype
            for x in others
        ):
            return out.to_ListOffsetArray64(False)
        else:
            return out

    def _fill_none(self, value: Content) -> Content:
        return ListOffsetArray(
            self._offsets, self._content._fill_none(value), parameters=self._parameters
        )

    def _local_index(self, axis, depth):
        cdef Index localindex
        nplike = self._backend.nplike
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            return self._local_index_axis0()
        elif posaxis is not None and posaxis + 1 == depth + 1:
            offsets = self._compact_offsets64(True)
            if self._backend.known_data:
                innerlength = nplike.index_as_shape_item(
                    offsets[nplike.shape_item_as_index(offsets.length) - 1]
                )
            else:
                self._touch_data(recursive=False)
                innerlength = unknown_length
            localindex = Index64.empty(innerlength, nplike)
            assert localindex._nplike is nplike and offsets.nplike is nplike
            self._backend.maybe_kernel_error(
                kernels.awkward_ListArray_localindex(
                    self._backend,
                    localindex._data,
                    offsets.data,
                    offsets.length - 1,
                )
            )
            return ListOffsetArray(
                offsets, NumpyArray(localindex._data)
            )
        else:
            return ListOffsetArray(
                self._offsets, self._content._local_index(axis, depth + 1)
            )

    def _numbers_to_type(self, name, including_unknown):
        return ListOffsetArray(
            self._offsets,
            self._content._numbers_to_type(name, including_unknown),
            parameters=self._parameters,
        )

    def _is_unique(self, negaxis, starts, offsets, outlength):
        if self._offsets.length_() is not unknown_length and self._offsets.length_() - 1 == 0:
            return True

        branch, depth = self.branch_depth

        if (
            self.parameter("__array__") == "string"
            or self.parameter("__array__") == "bytestring"
        ):
            if branch or (negaxis is not None and negaxis != depth):
                raise ValueError(
                    "array with strings can only be checked on uniqueness with axis=-1"
                )

            if isinstance(self._content, NumpyArray):
                out, outoffsets = self._content._as_unique_strings(self._offsets)
                out2 = ListOffsetArray(
                    outoffsets, out, parameters=self._parameters
                )
                return out2.length == self.length_()

        if negaxis is None:
            return self._content._is_unique(negaxis, starts, self._offsets, outlength)

        if not branch and (negaxis == depth):
            return self._content._is_unique(
                negaxis - 1, starts, self._offsets, outlength
            )
        else:
            # In the offsets representation, the next layer's offsets ARE self._offsets
            # (no kernel call needed for a local "parents" build).
            starts = self._offsets[:-1]
            return self._content._is_unique(negaxis, starts, self._offsets, outlength)

    def _unique(self, negaxis, starts, offsets, outlength):
        cdef Index outcarry
        if self._offsets.length_() is not unknown_length and self._offsets.length_() - 1 == 0:
            return self

        branch, depth = self.branch_depth

        if (
            self.parameter("__array__") == "string"
            or self.parameter("__array__") == "bytestring"
        ):
            if branch or (negaxis != depth):
                raise AxisError("array with strings can only be sorted with axis=-1")

            if isinstance(self._content, NumpyArray):
                out, nextoffsets = self._content._as_unique_strings(self._offsets)
                return ListOffsetArray(
                    nextoffsets, out, parameters=self._parameters
                )

        if not branch and (negaxis == depth):
            if (
                self.parameter("__array__") == "string"
                or self.parameter("__array__") == "bytestring"
            ):
                raise AxisError("array with strings can only be sorted with axis=-1")

            if self._backend.known_data and offsets.nplike.known_data:
                # In the offsets representation, "parents.length" is the *value*
                # offsets[outlength] (the total number of rows covered by the
                # bins), which must equal self._offsets.length_() - 1 (one entry
                # per row of *this* layout).
                assert self._offsets.length_() - 1 == offsets[-1]

            (
                _distincts,
                _maxcount,
                maxnextparents,
                nextcarry,
                nextoffsets,
                nextstarts,
            ) = self._rearrange_prepare_next(outlength, offsets)

            nextcontent = self._content._carry(nextcarry, False)
            outcontent = nextcontent._unique(
                negaxis - 1,
                nextstarts,
                nextoffsets,
                maxnextparents + 1,
            )

            outcarry = Index64.empty(nextcarry.length, self._backend.nplike)
            assert (
                outcarry._nplike is self._backend.nplike
                and nextcarry.nplike is self._backend.nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_ListOffsetArray_local_preparenext_64(
                    self._backend,
                    outcarry._data,
                    nextcarry.data,
                    nextcarry.length,
                )
            )

            return ListOffsetArray(
                outcontent._compact_offsets64(True),
                outcontent._content._carry(outcarry, False),
                parameters=self._parameters,
            )

        else:
            # Local reduction: nextoffsets is just self._offsets, normalized to start at 0.
            nplike = self._backend.nplike
            if nplike.known_data and self._offsets[0] == 0:
                nextoffsets = self._offsets
            else:
                nextoffsets = Index64(
                    self._offsets._data - self._offsets[0], nplike=nplike
                )

            trimmed = self._content[self._offsets[0] : self._offsets[-1]]
            outcontent = trimmed._unique(
                negaxis,
                nextoffsets[:-1],
                nextoffsets,
                self._offsets.length_() - 1,
            )

            if negaxis is None or negaxis == depth - 1:
                return outcontent

            outoffsets = self._compact_offsets64(True)
            return ListOffsetArray(
                outoffsets, outcontent, parameters=self._parameters
            )

    def _argsort_next(
        self,
        negaxis,
        starts,
        shifts,
        offsets,
        outlength,
        ascending,
        stable,
    ):
        cdef Index nextcarry
        cdef Index nummissing
        cdef Index missing
        cdef Index nextshifts
        cdef Index outcarry
        cdef Index nextoffsets
        branch, depth = self.branch_depth
        nplike = self._backend.nplike

        if (
            self.parameter("__array__") == "string"
            or self.parameter("__array__") == "bytestring"
        ):
            if branch or (negaxis != depth):
                raise AxisError("array with strings can only be sorted with axis=-1")

            if isinstance(self._content, NumpyArray):
                nextcarry = Index64.empty(
                    self._offsets.length_() - 1, self._backend.nplike
                )

                self_starts, self_stops = self._offsets[:-1], self._offsets[1:]

                assert (
                    nextcarry._nplike is self._backend.nplike
                    and offsets.nplike is self._backend.nplike
                    and self._content.backend is self._backend
                    and self_starts.nplike is self._backend.nplike
                    and self_stops.nplike is self._backend.nplike
                )
                self._backend.maybe_kernel_error(
                    kernels.awkward_ListOffsetArray_argsort_strings(
                        self._backend,
                        nextcarry._data,
                        offsets.data,
                        outlength,
                        self._content._data,
                        self_starts.data,
                        self_stops.data,
                        stable,
                        ascending,
                        True,
                    )
                )
                if shifts is not None:
                    ak.contents.numpyarray._argsort_rearrange_shifted(
                        self._backend, nextcarry, shifts, offsets, outlength, starts
                    )
                return NumpyArray(
                    nextcarry._data, parameters=None, backend=self._backend
                )

        if self._offsets.dtype != np.dtype(np.int64):
            return self.to_ListOffsetArray64(False)._argsort_next(
                negaxis, starts, shifts, offsets, outlength, ascending, stable
            )

        if not branch and (negaxis == depth):
            if (
                self.parameter("__array__") == "string"
                or self.parameter("__array__") == "bytestring"
            ):
                raise AxisError("array with strings can only be sorted with axis=-1")

            (
                _distincts,
                maxcount,
                _maxnextparents,
                nextcarry,
                nextoffsets,
                nextstarts,
            ) = self._rearrange_prepare_next(outlength, offsets)

            nummissing = Index64.empty(maxcount, self._backend.nplike)
            missing = Index64.empty(
                nplike.index_as_shape_item(self._offsets[-1]), nplike
            )
            nextshifts = Index64.empty(nextcarry.length_(), self._backend.nplike)
            assert (
                nummissing._nplike is self._backend.nplike
                and missing._nplike is self._backend.nplike
                and nextshifts._nplike is self._backend.nplike
                and self._offsets._nplike is self._backend.nplike
                and starts.nplike is self._backend.nplike
                and offsets.nplike is self._backend.nplike
                and nextcarry._nplike is self._backend.nplike
            )

            self._backend.maybe_kernel_error(
                kernels.awkward_ListOffsetArray_reduce_nonlocal_nextshifts_64(
                    self._backend,
                    nummissing._data,
                    missing._data,
                    nextshifts._data,
                    self._offsets._data,
                    self._offsets.length_() - 1,
                    starts.data,
                    offsets.data,
                    outlength,
                    maxcount,
                    nextcarry.length_(),
                    nextcarry._data,
                )
            )

            nextcontent = self._content._carry(nextcarry, False)
            outcontent = nextcontent._argsort_next(
                negaxis - 1,
                nextstarts,
                nextshifts,
                nextoffsets,
                nextstarts.length,
                ascending,
                stable,
            )

            outcarry = Index64.empty(nextcarry.length_(), self._backend.nplike)
            assert (
                outcarry._nplike is self._backend.nplike
                and nextcarry._nplike is self._backend.nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_ListOffsetArray_local_preparenext_64(
                    self._backend,
                    outcarry._data,
                    nextcarry._data,
                    nextcarry.length_(),
                )
            )

            out_offsets = self._compact_offsets64(True)
            out = outcontent._carry(outcarry, False)
            return ListOffsetArray(
                out_offsets, out, parameters=self._parameters
            )
        else:
            # Local reduction: nextoffsets = self._offsets normalized to start at 0.
            if nplike.known_data and self._offsets[0] == 0:
                nextoffsets = self._offsets
            else:
                nextoffsets = Index64(
                    self._offsets._data - self._offsets[0], nplike=nplike
                )

            trimmed = self._content[self._offsets[0] : self._offsets[-1]]
            outcontent = trimmed._argsort_next(
                negaxis,
                nextoffsets[:-1],
                shifts,
                nextoffsets,
                self._offsets.length_() - 1,
                ascending,
                stable,
            )
            outoffsets = self._compact_offsets64(True)
            return ListOffsetArray(
                outoffsets, outcontent, parameters=self._parameters
            )

    def _sort_next(self, negaxis, starts, offsets, outlength, ascending, stable):
        cdef Index nextcarry
        cdef Index outcarry
        cdef Index nextoffsets
        branch, depth = self.branch_depth

        nplike = self._backend.nplike

        if (
            self.parameter("__array__") == "string"
            or self.parameter("__array__") == "bytestring"
        ):
            if branch or (negaxis != depth):
                raise AxisError("array with strings can only be sorted with axis=-1")

            if isinstance(self._content, NumpyArray):
                nextcarry = Index64.empty(self._offsets.length_() - 1, nplike)

                self_starts, self_stops = self._offsets[:-1], self._offsets[1:]

                assert (
                    nextcarry._nplike is nplike
                    and offsets.nplike is nplike
                    and self._content.backend is self._backend
                    and self_starts.nplike is nplike
                    and self_stops.nplike is nplike
                )
                self._backend.maybe_kernel_error(
                    kernels.awkward_ListOffsetArray_argsort_strings(
                        self._backend,
                        nextcarry._data,
                        offsets.data,
                        outlength,
                        self._content._data,
                        self_starts.data,
                        self_stops.data,
                        stable,
                        ascending,
                        False,
                    )
                )
                return self._carry(nextcarry, False)

        if self._offsets.dtype != np.dtype(np.int64):
            return self.to_ListOffsetArray64(False)._sort_next(
                negaxis, starts, offsets, outlength, ascending, stable
            )

        if not branch and (negaxis == depth):
            if (
                self.parameter("__array__") == "string"
                or self.parameter("__array__") == "bytestring"
            ):
                raise AxisError("array with strings can only be sorted with axis=-1")

            (
                _distincts,
                _maxcount,
                maxnextparents,
                nextcarry,
                nextoffsets,
                nextstarts,
            ) = self._rearrange_prepare_next(outlength, offsets)

            nextcontent = self._content._carry(nextcarry, False)
            outcontent = nextcontent._sort_next(
                negaxis - 1,
                nextstarts,
                nextoffsets,
                maxnextparents + 1,
                ascending,
                stable,
            )

            outcarry = Index64.empty(nextcarry.length_(), nplike)
            assert outcarry._nplike is nplike and nextcarry._nplike is nplike
            self._backend.maybe_kernel_error(
                kernels.awkward_ListOffsetArray_local_preparenext_64(
                    self._backend,
                    outcarry._data,
                    nextcarry._data,
                    nextcarry.length_(),
                )
            )

            return ListOffsetArray(
                self._compact_offsets64(True),
                outcontent._carry(outcarry, False),
                parameters=self._parameters,
            )
        else:
            if nplike.known_data and self._offsets[0] == 0:
                nextoffsets = self._offsets
            else:
                nextoffsets = Index64(
                    self._offsets._data - self._offsets[0], nplike=nplike
                )
            lenstarts = self._offsets.length_() - 1

            trimmed = self._content[self._offsets[0] : self._offsets[-1]]
            outcontent = trimmed._sort_next(
                negaxis,
                nextoffsets[:-1],
                nextoffsets,
                lenstarts,
                ascending,
                stable,
            )
            outoffsets = self._compact_offsets64(True)
            return ListOffsetArray(
                outoffsets, outcontent, parameters=self._parameters
            )

    def _combinations(self, n, replacement, recordlookup, parameters, axis, depth):
        return ListOffsetArray.list_combinations(
            self, n, replacement, recordlookup, parameters, axis, depth
        )

    # `self` is any kind of list
    @staticmethod
    cdef object list_combinations(
        Content self,
        object n,
        object replacement,
        object recordlookup,
        object parameters,
        object axis,
        object depth,
    ):
        cdef Index _totallen
        cdef Index offsets
        cdef Index tocarryraw
        cdef Index toindex
        cdef Index fromindex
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

            starts = self.starts
            stops = self.stops

            _totallen = Index64.empty(1, nplike, dtype=np.int64)
            offsets = Index64.empty(
                self.length + 1,
                nplike,
                dtype=np.int64,
            )
            assert (
                offsets._nplike is nplike
                and starts.nplike is nplike
                and stops.nplike is nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_ListArray_combinations_length(
                    self._backend,
                    _totallen._data,
                    offsets._data,
                    n,
                    replacement,
                    starts.data,
                    stops.data,
                    self.length,
                )
            )
            totallen = self._backend.nplike.index_as_shape_item(_totallen[0])

            tocarryraw = Index.empty(n, dtype=np.intp, nplike=nplike)
            tocarry = []

            for i in range(n):
                ptr = Index64.empty(
                    totallen,
                    nplike=nplike,
                    dtype=np.int64,
                )
                tocarry.append(ptr)
                if self._backend.nplike.known_data:
                    tocarryraw[i] = ptr.ptr

            toindex = Index64.empty(n, nplike, dtype=np.int64)
            fromindex = Index64.empty(n, nplike, dtype=np.int64)
            assert (
                toindex._nplike is nplike
                and fromindex._nplike is nplike
                and starts.nplike is nplike
                and stops.nplike is nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_ListArray_combinations(
                    self._backend,
                    tocarryraw._data,
                    toindex._data,
                    fromindex._data,
                    n,
                    replacement,
                    starts.data,
                    stops.data,
                    self.length,
                )
            )
            contents = []

            for ptr in tocarry:
                contents.append(self._content._carry(ptr, True))

            recordarray = RecordArray(
                contents,
                recordlookup,
                parameters=parameters,
                backend=self._backend,
            )
            return ListOffsetArray(
                offsets, recordarray, parameters=self._parameters
            )
        else:
            compact = self.to_ListOffsetArray64(True)
            next = compact._content._combinations(
                n, replacement, recordlookup, parameters, axis, depth + 1
            )
            return ListOffsetArray(
                compact.offsets, next, parameters=self._parameters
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
        cdef Index outstarts
        cdef Index outstops
        cdef Index nummissing
        cdef Index missing
        cdef Index nextoffsets
        if self.parameter("__array__") in ("string", "bytestring"):
            raise TypeError(
                "cannot reduce strings or bytestrings: the reduction would act on "
                "their bytes, one character position at a time"
            )

        nplike = self._backend.nplike

        if self._offsets.dtype != np.dtype(np.int64) or (
            self._offsets._nplike.known_data and self._offsets[0] != 0
        ):
            next = self.to_ListOffsetArray64(True)
            return next._reduce_next(
                reducer,
                negaxis,
                starts,
                shifts,
                offsets,
                outlength,
                mask,
                keepdims,
                behavior,
            )

        branch, depth = self.branch_depth
        globalstarts_length = self._offsets.length_() - 1

        if not branch and negaxis == depth:
            (
                distincts,
                maxcount,
                maxnextparents,
                nextcarry,
                nextoffsets,
                nextstarts,
            ) = self._rearrange_prepare_next(outlength, offsets)

            outstarts = Index64.empty(outlength, nplike)
            outstops = Index64.empty(outlength, nplike)
            assert (
                outstarts._nplike is nplike
                and outstops._nplike is nplike
                and distincts.nplike is nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_ListOffsetArray_reduce_nonlocal_outstartsstops_64(
                    self._backend,
                    outstarts._data,
                    outstops._data,
                    distincts.data,
                    distincts.length,
                    outlength,
                )
            )

            if reducer.needs_position:
                nextshifts = Index64.empty(nextcarry.length, nplike)
                nummissing = Index64.empty(maxcount, nplike)
                missing = Index64.empty(
                    nplike.index_as_shape_item(self._offsets[-1]),
                    nplike,
                )
                assert (
                    nummissing._nplike is nplike
                    and missing._nplike is nplike
                    and nextshifts.nplike is nplike
                    and self._offsets._nplike is nplike
                    and starts.nplike is nplike
                    and offsets.nplike is nplike
                    and nextcarry.nplike is nplike
                )

                self._backend.maybe_kernel_error(
                    kernels.awkward_ListOffsetArray_reduce_nonlocal_nextshifts_64(
                        self._backend,
                        nummissing._data,
                        missing._data,
                        nextshifts.data,
                        self._offsets._data,
                        globalstarts_length,
                        starts.data,
                        offsets.data,
                        outlength,
                        maxcount,
                        nextcarry.length,
                        nextcarry.data,
                    )
                )
                if shifts is not None:
                    # Carry missing-list shifts relative to each original group.
                    nextrows = (
                        nplike.searchsorted(
                            self._offsets._data, nextcarry.data, side="right"
                        )
                        - 1
                    )
                    nextparents = (
                        nplike.searchsorted(offsets.data, nextrows, side="right") - 1
                    )
                    nextshifts = Index64(
                        nextshifts.data
                        + shifts.data[nextrows]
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
                maxnextparents + 1,
                mask,
                False,
                behavior,
            )

            out = ListArray(
                outstarts, outstops, outcontent, parameters=None
            )

            if keepdims:
                out = RegularArray(out, 1, self.length_(), parameters=None)

            return out

        else:
            # Local reduction: nextoffsets is self._offsets normalized to start at 0,
            # so the per-bin parents kernel disappears entirely.
            if nplike.known_data and self._offsets[0] == 0:
                nextoffsets = self._offsets
            else:
                nextoffsets = Index64(
                    self._offsets._data - self._offsets[0], nplike=nplike
                )

            trimmed = self._content[self.offsets[0] : self.offsets[-1]]
            nextstarts = nextoffsets[:-1]

            outcontent = trimmed._reduce_next(
                reducer,
                negaxis,
                nextstarts,
                shifts,
                nextoffsets,
                globalstarts_length,
                mask,
                keepdims,
                behavior,
            )

            # In the offsets representation the output offsets are the offsets we
            # already hold (the old parents->offsets conversion is unnecessary).
            outoffsets = offsets

            # Same "is the reduction immediately below us?" handling as before.
            if keepdims and depth == negaxis + 1:
                assert outcontent.is_regular
            elif depth >= negaxis + 2:
                assert outcontent.is_list or outcontent.is_regular
                outcontent = outcontent.to_ListOffsetArray64(False)

            return ListOffsetArray(outoffsets, outcontent, parameters=None)

    def _rearrange_prepare_next(self, outlength, offsets):
        cdef Index _maxcount
        cdef Index offsetscopy
        cdef Index nextcarry
        cdef Index _maxnextparents
        cdef Index distincts
        nplike = self._backend.nplike
        nextlen = nplike.index_as_shape_item(self._offsets[-1] - self._offsets[0])
        # Clamp nextlen to actual content length to avoid out-of-bounds access
        if nextlen is not unknown_length and self.content.length is not unknown_length:
            nextlen = min(nextlen, self.content.length)
        lenstarts = self._offsets.length_() - 1

        _maxcount = Index64.empty(1, nplike)
        offsetscopy = Index64.empty(self.offsets.length, nplike)
        assert (
            _maxcount._nplike is nplike
            and offsetscopy._nplike is nplike
            and self._offsets._nplike is nplike
        )
        self._backend.maybe_kernel_error(
            kernels.awkward_ListOffsetArray_reduce_nonlocal_maxcount_offsetscopy_64(
                self._backend,
                _maxcount._data,
                offsetscopy._data,
                self._offsets._data,
                lenstarts,
            )
        )
        maxcount = nplike.index_as_shape_item(_maxcount[0])

        nextcarry = Index64.empty(nextlen, nplike=nplike)
        _maxnextparents = Index64.empty(1, nplike)
        if maxcount is unknown_length or outlength is unknown_length:
            distincts = Index64.empty(unknown_length, nplike)
            nextoffsets = Index64.empty(unknown_length, nplike)
        else:
            distincts = Index64.empty(outlength * maxcount, nplike)
            # Pessimistic upper bound: maxnextparents + 1 <= outlength * maxcount,
            # so nextoffsets has at most outlength * maxcount + 1 entries.
            nextoffsets = Index64.empty(outlength * maxcount + 1, nplike)

        assert (
            _maxnextparents._nplike is nplike
            and distincts._nplike is nplike
            and nextoffsets.nplike is nplike
            and self._offsets._nplike is nplike
            and offsetscopy._nplike is nplike
            and offsets.nplike is nplike
        )
        self._backend.maybe_kernel_error(
            kernels.awkward_ListOffsetArray_reduce_nonlocal_preparenext_64(
                self._backend,
                nextcarry._data,
                nextoffsets.data,
                nextlen,
                _maxnextparents._data,
                distincts._data,
                distincts.length_(),
                offsetscopy._data,
                self._offsets._data,
                lenstarts,
                offsets.data,
                outlength,
                maxcount,
            )
        )

        maxnextparents = nplike.index_as_shape_item(_maxnextparents[0])

        # Trim nextoffsets to its actual size (maxnextparents + 2 entries).
        # In typetracer mode maxnextparents is unknown_length, in which case
        # the slice itself is an unknown-length Index.
        if maxnextparents is not unknown_length:
            nextoffsets = nextoffsets[: maxnextparents + 2]

        # In the offsets representation, nextstarts is just nextoffsets[:-1]
        # (no parents->nextstarts derivation needed).
        nextstarts = nextoffsets[:-1]

        return (
            distincts,
            maxcount,
            maxnextparents,
            nextcarry,
            nextoffsets,
            nextstarts,
        )

    def _validity_error(self, path):
        if self._backend.known_data and self.offsets.length < 1:
            return f"at {path} ({type(self)!r}): len(offsets) < 1"
        assert (
            self.starts.nplike is self._backend.nplike
            and self.stops.nplike is self._backend.nplike
        )
        error = kernels.awkward_ListArray_validity(
            self._backend,
            self.starts.data,
            self.stops.data,
            self.starts.length,
            self._content.length_(),
        )
        if error is not None and error.str is not None:
            if error.filename is None:
                filename = ""
            else:
                filename = " (in compiled code: " + error.filename.decode(
                    errors="surrogateescape"
                ).lstrip("\n").lstrip("(")
            message = error.str.decode(errors="surrogateescape")
            return f'at {path} ("{type(self)}"): {message} at i={error.id}{filename}'
        else:
            return self._content._validity_error(path + ".content")

    def _nbytes_part(self):
        return self.offsets._nbytes_part() + self.content._nbytes_part()

    def _pad_none(self, target, axis, depth, clip):
        cdef Index _tolength
        cdef Index offsets_
        cdef Index outindex
        cdef Index starts_
        cdef Index stops_
        posaxis = maybe_posaxis(self, axis, depth)
        nplike = self._backend.nplike

        if posaxis is not None and posaxis + 1 == depth:
            return self._pad_none_axis0(target, clip)
        if self.parameter("__array__") in ("string", "bytestring"):
            raise AxisError(f"axis={axis} exceeds the depth of this array ({depth})")
        if posaxis is not None and posaxis + 1 == depth + 1:
            if not clip:
                # The canonical length kernel requires matching input/output
                # offset types. Padding produces int64 offsets, so widen the
                # input on-device before selecting its signature.
                fromoffsets = self._offsets.to64()
                _tolength = Index64.empty(1, nplike)
                offsets_ = Index64.empty(self._offsets.length_(), nplike)
                assert (
                    offsets_._nplike is nplike
                    and fromoffsets.nplike is nplike
                    and _tolength._nplike is nplike
                )
                self._backend.maybe_kernel_error(
                    kernels.awkward_ListOffsetArray_rpad_length_axis1(
                        self._backend,
                        offsets_._data,
                        fromoffsets.data,
                        self._offsets.length_() - 1,
                        target,
                        _tolength._data,
                    )
                )
                tolength = nplike.index_as_shape_item(_tolength[0])
                outindex = Index64.empty(tolength, nplike)
                assert outindex._nplike is nplike and self._offsets._nplike is nplike
                self._backend.maybe_kernel_error(
                    kernels.awkward_ListOffsetArray_rpad_axis1(
                        self._backend,
                        outindex._data,
                        self._offsets._data,
                        self._offsets.length_() - 1,
                        target,
                    )
                )
                next = IndexedOptionArray.simplified(
                    outindex, self._content, parameters=self._parameters
                )
                return ListOffsetArray(
                    offsets_, next, parameters=self._parameters
                )
            else:
                starts_ = Index64.empty(
                    self._offsets.length_() - 1,
                    nplike,
                )
                stops_ = Index64.empty(
                    self._offsets.length_() - 1,
                    nplike,
                )
                assert starts_._nplike is nplike and stops_._nplike is nplike
                self._backend.maybe_kernel_error(
                    kernels.awkward_index_rpad_and_clip_axis1(
                        self._backend,
                        starts_._data,
                        stops_._data,
                        target,
                        starts_.length_(),
                    )
                )

                outindex = Index64.empty(
                    target * (self._offsets.length_() - 1),
                    nplike,
                )
                assert outindex._nplike is nplike and self._offsets._nplike is nplike
                self._backend.maybe_kernel_error(
                    kernels.awkward_ListOffsetArray_rpad_and_clip_axis1(
                        self._backend,
                        outindex._data,
                        self._offsets._data,
                        self._offsets.length_() - 1,
                        target,
                    )
                )
                next = IndexedOptionArray.simplified(
                    outindex, self._content, parameters=self._parameters
                )
                return RegularArray(
                    next,
                    target,
                    self.length_(),
                    parameters=self._parameters,
                )
        else:
            return ListOffsetArray(
                self._offsets,
                self._content._pad_none(target, axis, depth + 1, clip),
                parameters=self._parameters,
            )

    def _to_arrow(
        self,
        pyarrow: Any,
        mask_node: Content | None,
        validbytes: Content | None,
        length: int,
        options: ToArrowOptions,
    ):
        is_string = self.parameter("__array__") == "string"
        is_bytestring = self.parameter("__array__") == "bytestring"
        if is_string:
            downsize = options["string_to32"]
        elif is_bytestring:
            downsize = options["bytestring_to32"]
        else:
            downsize = options["list_to32"]
        (npoffsets,) = maybe_materialize(self._offsets.raw(numpy))
        akcontent = self._content[npoffsets[0] : npoffsets[length]]
        if len(npoffsets) > length + 1:
            npoffsets = npoffsets[: length + 1]
        if npoffsets[0] != 0:
            npoffsets = npoffsets - npoffsets[0]

        # ArrowNotImplementedError: Lists with non-zero length null components
        # are not supported. So make the null'ed lists empty.
        if validbytes is not None:
            nonzeros = npoffsets[1:] != npoffsets[:-1]
            maskedbytes = validbytes == 0
            if numpy.any(maskedbytes & nonzeros):  # null and count > 0
                new_starts = numpy.asarray(npoffsets[:-1], copy=True)
                new_stops = numpy.asarray(npoffsets[1:], copy=True)
                new_starts[maskedbytes] = 0
                new_stops[maskedbytes] = 0
                next = ListArray(
                    Index(new_starts),
                    Index(new_stops),
                    akcontent,
                    parameters=self._parameters,
                )
                return next._to_arrow(pyarrow, mask_node, validbytes, length, options)

        if issubclass(npoffsets.dtype.type, np.int64):
            if downsize and npoffsets[-1] < np.iinfo(np.int32).max:
                npoffsets = numpy.astype(npoffsets, np.int32)

        if issubclass(npoffsets.dtype.type, np.uint32):
            if npoffsets[-1] < np.iinfo(np.int32).max:
                npoffsets = numpy.astype(npoffsets, np.int32)
            else:
                npoffsets = numpy.astype(npoffsets, np.int64)

        if is_string or is_bytestring:
            assert isinstance(akcontent, NumpyArray)

            if issubclass(npoffsets.dtype.type, np.int32):
                if is_string:
                    string_type = pyarrow.string()
                else:
                    string_type = pyarrow.binary()
            else:
                if is_string:
                    string_type = pyarrow.large_string()
                else:
                    string_type = pyarrow.large_binary()

            return pyarrow.Array.from_buffers(
                ak._connect.pyarrow.to_awkwardarrow_type(
                    string_type,
                    options["extensionarray"],
                    options["record_is_scalar"],
                    mask_node,
                    self,
                ),
                length,
                [
                    ak._connect.pyarrow.to_validbits(validbytes),
                    pyarrow.py_buffer(npoffsets),
                    pyarrow.py_buffer(*maybe_materialize(akcontent._raw(numpy))),
                ],
            )

        else:
            paarray = akcontent._to_arrow(
                pyarrow, None, None, akcontent.length, options
            )

            content_type = pyarrow.list_(paarray.type).value_field.with_nullable(
                akcontent._arrow_needs_option_type()
            )

            if issubclass(npoffsets.dtype.type, np.int32):
                list_type = pyarrow.list_(content_type)
            else:
                list_type = pyarrow.large_list(content_type)

            return pyarrow.Array.from_buffers(
                ak._connect.pyarrow.to_awkwardarrow_type(
                    list_type,
                    options["extensionarray"],
                    options["record_is_scalar"],
                    mask_node,
                    self,
                ),
                length,
                [
                    ak._connect.pyarrow.to_validbits(validbytes),
                    pyarrow.py_buffer(npoffsets),
                ],
                children=[paarray],
                null_count=ak._connect.pyarrow.to_null_count(
                    validbytes, options["count_nulls"]
                ),
            )

    def _to_backend_array(self, allow_missing, backend):
        array_param = self.parameter("__array__")
        if array_param == "string":
            # Determine the widest string (in code points)
            _max_code_points = backend.nplike.empty(1, dtype=np.int64)
            kernels.awkward_NumpyArray_prepare_utf8_to_utf32_padded(
                backend,
                self._content.data,
                self._offsets._data,
                self._offsets.length_(),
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
                self._offsets._data,
                self._offsets.length_(),
                max_code_points,
                buffer,
            )
            return buffer.view(np.dtype(("U", max_code_points)))
        elif array_param == "bytestring":
            # Handle length=0 case
            if self.starts.length is not unknown_length and self.starts.length == 0:
                max_count = 0
            else:
                max_count = backend.nplike.index_as_shape_item(
                    backend.nplike.max(self.stops.data - self.starts.data)
                )

            # Ensure that we have at-least length-1 bytestrings
            if max_count is not unknown_length:
                max_count = max(1, max_count)

            buffer = backend.nplike.empty(max_count * self.length_(), dtype=np.uint8)

            kernels.awkward_NumpyArray_pad_zero_to_length(
                self.backend,
                self._content.data,
                self._offsets._data,
                self._offsets.length_(),
                max_count,
                buffer,
            )
            return buffer.view(np.dtype(("S", max_count)))
        else:
            return self.to_RegularArray()._to_backend_array(allow_missing, backend)

    def _remove_structure(
        self, Backend backend, options: RemoveStructureOptions
    ) -> list[Content]:
        if (
            self.parameter("__array__") == "string"
            or self.parameter("__array__") == "bytestring"
        ):
            return [self]
        else:
            content = self._content[self._offsets[0] : self._offsets[-1]]
            contents = content._remove_structure(backend, options)
            if options["keepdims"]:
                if options["list_to_regular"]:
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
                    return [
                        ListOffsetArray(
                            Index64(
                                backend.nplike.asarray(
                                    [
                                        0,
                                        backend.nplike.shape_item_as_index(c.length),
                                    ]
                                )
                            ),
                            c,
                            parameters=self._parameters,
                        )
                        for c in contents
                    ]
            else:
                return contents

    def _drop_none(self) -> Content:
        if self._content.is_option:
            _, _, none_indexes = self._content._nextcarry_outindex()
            new_content = self._content._drop_none()
            return self._rebuild_without_nones(none_indexes, new_content)
        else:
            return self

    def _rebuild_without_nones(self, none_indexes, new_content):
        cdef Index new_offsets
        new_offsets = Index64.empty(self._offsets.length_(), self._backend.nplike)

        assert (
            new_offsets._nplike is self._backend.nplike
            and self._offsets._nplike is self._backend.nplike
            and none_indexes.nplike is self._backend.nplike
        )

        offsets = self._offsets.to64()

        self._backend.maybe_kernel_error(
            kernels.awkward_ListOffsetArray_drop_none_indexes(
                self._backend,
                new_offsets._data,
                none_indexes.data,
                offsets.data,
                offsets.length,
                none_indexes.length,
            )
        )
        return ListOffsetArray(new_offsets, new_content)

    def _recursively_apply(
        self,
        action: ImplementsApplyAction,
        depth: int,
        depth_context: Mapping[str, Any] | None,
        lateral_context: Mapping[str, Any] | None,
        options: ApplyActionOptions,
    ) -> Content | None:
        if self._backend.known_data:
            offsetsmin = first_of(self._offsets)
            if offsetsmin == 0 and type(self._offsets._data) is cnp.ndarray:
                # shared with the result, which saves a copy
                offsets = self._offsets
            else:
                offsets = Index(
                    self._offsets._data - offsetsmin, nplike=self._backend.nplike
                )
            content = self._content[offsetsmin : last_of(self._offsets)]
        else:
            self._touch_data(recursive=False)
            offsets, content = self._offsets, self._content

        if options["return_array"]:

            def continuation():
                return new_listoffsetarray(
                    offsets,
                    content._recursively_apply(
                        action,
                        depth + 1,
                        copy_context(depth_context),
                        lateral_context,
                        options,
                    ),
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
        next = self.to_ListOffsetArray64(True)
        next_content = next._content[: next._offsets[-1]]
        return ListOffsetArray(
            next._offsets,
            next_content.to_packed(True) if recursive else next_content,
            parameters=next._parameters,
        )

    def _to_list(self, behavior, json_conversions):
        return ListOffsetArray.list_to_list(self, behavior, json_conversions)

    # `self` is any kind of list
    @staticmethod
    cdef object list_to_list(Content self, object behavior, object json_conversions):
        if not self._backend.nplike.known_data:
            raise TypeError("cannot convert typetracer arrays to Python lists")

        starts, stops = self.starts, self.stops
        (starts_data,) = maybe_materialize(starts.raw(numpy))
        (stops_data,) = maybe_materialize(stops.raw(numpy)[: len(starts_data)])

        nonempty = starts_data != stops_data
        if numpy.count_nonzero(nonempty) == 0:
            mini, maxi = 0, 0
        else:
            mini = self._backend.nplike.min(starts_data)
            maxi = self._backend.nplike.max(stops_data)

        # lists, because each item of an array would be a new NumPy scalar
        starts_data = (starts_data - mini).tolist()
        stops_data = (stops_data - mini).tolist()

        nextcontent = self._content._getitem_range(mini, maxi)

        if self.parameter("__array__") == "bytestring":
            convert_bytes = (
                None if json_conversions is None else json_conversions["convert_bytes"]
            )
            data = nextcontent.data
            out = [None] * starts.length
            if convert_bytes is None:
                for i in range(starts.length):
                    check_signals(i)
                    out[i] = ak._util.tobytes(data[starts_data[i] : stops_data[i]])
            else:
                for i in range(starts.length):
                    check_signals(i)
                    out[i] = convert_bytes(
                        ak._util.tobytes(data[starts_data[i] : stops_data[i]])
                    )
            return out

        elif self.parameter("__array__") == "string":
            data = nextcontent.data
            out = [None] * starts.length
            for i in range(starts.length):
                check_signals(i)
                out[i] = ak._util.tobytes(data[starts_data[i] : stops_data[i]]).decode(
                    errors="surrogateescape"
                )
            return out

        else:
            out = self._to_list_custom(behavior, json_conversions)
            if out is not None:
                return out

            content = nextcontent._to_list(behavior, json_conversions)
            out = [None] * starts.length

            for i in range(starts.length):
                check_signals(i)
                out[i] = content[starts_data[i] : stops_data[i]]
            return out

    def _to_backend(self, Backend backend) -> Self:
        content = self._content.to_backend(backend)
        offsets = self._offsets.to_nplike(backend.nplike)
        return ListOffsetArray(offsets, content, parameters=self._parameters)

    def _materialize(self, type_) -> Self:
        content = self._content.materialize(type_)
        offsets = self._offsets.materialize(type_)
        return ListOffsetArray(offsets, content, parameters=self._parameters)

    @property
    def _is_all_materialized(self) -> bool:
        return self._content.is_all_materialized and self._offsets.is_all_materialized

    @property
    def _is_any_materialized(self) -> bool:
        return self._content.is_any_materialized or self._offsets.is_any_materialized

    def _awkward_strings_to_nonfinite(self, nonfinit_dict):
        cdef Index union_tags
        cdef Index union_index
        if self.parameter("__array__") == "string":
            strings = self.to_list()
            if any(item in nonfinit_dict for item in strings):
                numbers = self._backend.nplike.empty(
                    self.starts.length, dtype=np.float64
                )
                has_another_string = False
                for i, val in enumerate(strings):
                    if val in nonfinit_dict:
                        numbers[i] = nonfinit_dict[val]
                    else:
                        numbers[i] = None
                        has_another_string = True

                content = NumpyArray(numbers)

                if has_another_string:
                    union_tags = Index8.zeros(
                        content.length, nplike=self._backend.nplike
                    )
                    content.backend.nplike.isnan(content._data, union_tags._data)
                    union_index = Index64(
                        self._backend.nplike.arange(content.length, dtype=np.int64),
                        nplike=self._backend.nplike,
                    )

                    return UnionArray(
                        tags=union_tags,
                        index=union_index,
                        contents=[content, self.to_ListOffsetArray64(True)],
                    )

                return content

    def _is_equal_to(
        self, other: Self, index_dtype: bool, numpyarray: bool, all_parameters: bool
    ) -> bool:
        return (
            self._is_equal_to_generic(other, all_parameters)
            and self._offsets.is_equal_to(other.offsets, index_dtype, numpyarray)
            and self._content._is_equal_to(
                other.content, index_dtype, numpyarray, all_parameters
            )
        )


allow_patching(ListOffsetArray)
