# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

from awkward._backends.backend cimport Backend
cimport awkward._cpp.kernels as kernels
from awkward._meta.meta cimport IS_LIST, Meta
from awkward._slicing cimport (
    NO_HEAD,
    getitem_next_array_wrap,
    head_tail,
    is_jagged_bool,
    normalise_jagged,
    normalise_jagged_bool,
    normalize_integer_like,
)
from awkward.contents.content cimport Content, copy_context, check_string_content
from awkward.contents.emptyarray cimport EmptyArray
from awkward.contents.indexedoptionarray cimport IndexedOptionArray
from awkward.contents.listoffsetarray cimport ListOffsetArray
from awkward.contents.numpyarray cimport NumpyArray
from awkward.contents.regulararray cimport RegularArray
from awkward.contents.unmaskedarray cimport UnmaskedArray
from awkward.index cimport (
    Index,
    Index32,
    Index64,
    IndexU32,
)

import copy
from collections.abc import Mapping, MutableMapping, Sequence

import awkward as ak
from awkward._layout import maybe_posaxis
from awkward._nplikes.array_like import ArrayLike
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.placeholder import PlaceholderArray
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import TypeTracer
from awkward._nplikes.virtual import VirtualNDArray
from awkward._parameters import (
    parameters_intersect,
)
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
from awkward.forms.listform import ListForm

if TYPE_CHECKING:
    from awkward._slicing import SliceItem

np = NumpyMetadata.instance()


cdef class ListArray(Content):
    """ListArray(starts, stops, content, *, parameters=None)
--

    ListArray generalizes #ak.contents.ListOffsetArray by not
    requiring its `content` to be in increasing order and by allowing it to
    have unreachable elements between lists. Instead of a single `offsets` buffer,
    ListArray has

    * `starts`: The starting index of each list.
    * `stops`: The stopping index of each list.

    #ak.contents.ListOffsetArray `offsets` may be related to `starts` and
    `stops` by::

        starts = offsets[:-1]
        stops = offsets[1:]

    ListArrays are a common by-product of structure manipulation: as a result of
    some operation, we might want to view slices or permutations of the `content`
    without copying it to make a contiguous version of it. For that reason,
    ListArrays are more useful in a data-manipulation library like Awkward Array
    than in a data-representation library like Apache Arrow.

    Like #ak.contents.ListOffsetArray and #ak.contents.RegularArray, a ListArray can
    represent strings if its `__array__` parameter is `"string"` (UTF-8 assumed) or
    `"bytestring"` (no encoding assumed) and it contains an #ak.contents.NumpyArray
    of `dtype=np.uint8` whose `__array__` parameter is `"char"` (UTF-8 assumed) or
    `"byte"` (no encoding assumed).

    There is no equivalent of ListArray in Apache Arrow.

    To illustrate how the constructor arguments are interpreted, the following is a
    simplified implementation of `__init__`, `__len__`, and `__getitem__`::

        class ListArray(Content):
            def __init__(self, starts, stops, content):
                assert isinstance(starts, (Index32, IndexU32, Index64))
                assert isinstance(stops, type(starts))
                assert isinstance(content, Content)
                assert len(stops) >= len(starts)  # usually equal
                for i in range(len(starts)):
                    start = starts[i]
                    stop = stops[i]
                    if start != stop:
                        assert start < stop  # i.e. start <= stop
                        assert start >= 0
                        assert stop <= len(content)
                self.starts = starts
                self.stops = stops
                self.content = content

            def __len__(self):
                return len(self.starts)

            def __getitem__(self, where):
                if isinstance(where, int):
                    if where < 0:
                        where += len(self)
                    assert 0 <= where < len(self)
                    return self.content[self.starts[where] : self.stops[where]]

                elif isinstance(where, slice) and where.step is None:
                    starts = self.starts[where.start : where.stop]
                    stops = self.stops[where.start : where.stop]
                    return ListArray(starts, stops, self.content)

                elif isinstance(where, str):
                    return ListArray(self.starts, self.stops, self.content[where])

                else:
                    raise AssertionError(where)
    """

    is_list = True
    form_cls = ListForm
    _state_names = ("_starts", "_stops", "_content", "_backend", "_parameters")

    def __cinit__(self):
        self.flags = IS_LIST

    cdef Meta content_(self):
        return self._content

    cdef int set_state(self, dict state) except -1:
        self._starts = state["_starts"]
        self._stops = state["_stops"]
        self._content = state["_content"]
        return Content.set_state(self, state)

    def __init__(self, starts, stops, content, *, parameters=None):
        if not isinstance(starts, (Index64, Index32, IndexU32)):
            raise TypeError(
                f"{type(self).__name__} 'starts' must be an Index with dtype in (int32, uint32, int64), "
                f"not {starts!r}"
            )
        if not (
            type(stops) is type(starts)
            or (isinstance(stops, Index) and starts.dtype == stops.dtype)
        ):
            raise TypeError(
                f"{type(self).__name__} 'stops' must be an Index with the same dtype as 'starts' ({starts.dtype!r}), "
                f"not {stops!r}"
            )
        if not isinstance(content, Content):
            raise TypeError(
                f"{type(self).__name__} 'content' must be a Content subtype, not {content!r}"
            )
        cdef Backend backend = (<Content>content)._backend
        if backend.known_data:
            num_starts = (<Index>starts).maybe_length()
            num_stops = (<Index>stops).maybe_length()
            if (
                num_starts is not unknown_length
                and num_stops is not unknown_length
                and num_starts > num_stops
            ):
                raise ValueError(
                    f"{type(self).__name__} len(starts) ({num_starts}) must be <= len(stops) ({num_stops})"
                )

        if parameters is not None:
            check_string_content(self, parameters, content)

        assert (<Index>starts)._nplike is backend.nplike
        assert (<Index>stops)._nplike is backend.nplike

        self._starts = starts
        self._stops = stops
        self._content = content
        self._init(parameters, backend)

    @property
    def starts(self) -> Index:
        return self._starts

    @property
    def stops(self) -> Index:
        starts_length = ak._util.maybe_length_of(self._starts)
        stops_length = ak._util.maybe_length_of(self._stops)
        if (
            starts_length is not unknown_length
            and stops_length is not unknown_length
            and starts_length != stops_length
        ):
            # there may be more stops than lists
            return self._stops[:starts_length]
        else:
            return self._stops

    @property
    def content(self) -> Content:
        return self._content

    def copy(self, starts=UNSET, stops=UNSET, content=UNSET, *, parameters=UNSET):
        return ListArray(
            self._starts if starts is UNSET else starts,
            self._stops if stops is UNSET else stops,
            self._content if content is UNSET else content,
            parameters=self._parameters if parameters is UNSET else parameters,
        )

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        return self.copy(
            starts=copy.deepcopy(self._starts, memo),
            stops=copy.deepcopy(self._stops, memo),
            content=copy.deepcopy(self._content, memo),
            parameters=copy.deepcopy(self._parameters, memo),
        )

    @classmethod
    def simplified(cls, starts, stops, content, *, parameters=None):
        return cls(starts, stops, content, parameters=parameters)

    def _form_with_key(self, getkey: Callable[[Content], str | None]) -> ListForm:
        form_key = getkey(self)
        return self.form_cls(
            self._starts.form,
            self._stops.form,
            self._content._form_with_key(getkey),
            parameters=self._parameters,
            form_key=form_key,
        )

    def _form_with_key_path(self, path: FormKeyPathT) -> ListForm:
        return self.form_cls(
            self._starts.form,
            self._stops.form,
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
        key1 = getkey(self, form, "starts")
        key2 = getkey(self, form, "stops")
        container[key1] = ak._util.native_to_byteorder(
            self._starts.raw(backend.nplike), byteorder
        )
        container[key2] = ak._util.native_to_byteorder(
            self._stops.raw(backend.nplike), byteorder
        )
        self._content._to_buffers(form.content, getkey, container, backend, byteorder)

    def _to_typetracer(self, forget_length: bool) -> Self:
        tt = TypeTracer.instance()
        starts = self._starts.to_nplike(tt)
        return ListArray(
            starts.forget_length() if forget_length else starts,
            self._stops.to_nplike(tt),
            self._content._to_typetracer(forget_length),
            parameters=self._parameters,
        )

    def _touch_data(self, recursive: bool):
        self._starts._touch_data()
        self._stops._touch_data()
        if recursive:
            self._content._touch_data(recursive)

    def _touch_shape(self, recursive: bool):
        self._starts._touch_shape()
        self._stops._touch_shape()
        if recursive:
            self._content._touch_shape(recursive)

    cdef object length_(self):
        return self._starts.length_()

    cdef object maybe_length(self):
        return self._starts.maybe_length()

    def __repr__(self):
        return self._repr("", "", "")

    def _repr(self, indent, pre, post):
        out = [indent, pre, "<ListArray len="]
        out.append(repr(str(ak._util.maybe_length_of(self))))
        out.append(">")
        out.extend(self._repr_extra(indent + "    "))
        out.append("\n")
        out.append(self._starts._repr(indent + "    ", "<starts>", "</starts>\n"))
        out.append(self._stops._repr(indent + "    ", "<stops>", "</stops>\n"))
        out.append(self._content._repr(indent + "    ", "<content>", "</content>\n"))
        out.append(indent + "</ListArray>")
        out.append(post)
        return "".join(out)

    def to_ListOffsetArray64(self, start_at_zero: bool = False) -> ListOffsetArray:
        nplike = self._backend.nplike

        starts = self._starts._data
        stops = self._stops._data

        lenoffsets = self._starts.length_() + 1
        if (not nplike.known_data) or nplike.array_equal(starts[1:], stops[:-1]):
            offsets = nplike.empty(lenoffsets, dtype=starts.dtype)
            if lenoffsets is not unknown_length and lenoffsets == 1:
                offsets[0] = 0
            else:
                offsets[:-1] = starts
                offsets[-1] = stops[-1]
            return ListOffsetArray(
                Index(offsets, nplike=self._backend.nplike),
                self._content,
                parameters=self._parameters,
            ).to_ListOffsetArray64(start_at_zero=start_at_zero)

        else:
            offsets = self._compact_offsets64(start_at_zero)
            return self._broadcast_tooffsets64(offsets)

    def to_RegularArray(self):
        offsets = self._compact_offsets64(True)
        return self._broadcast_tooffsets64(offsets).to_RegularArray()

    cpdef Content _getitem_nothing(self):
        return self._content._getitem_range(0, 0)

    def _is_getitem_at_placeholder(self) -> bool:
        return isinstance(self._starts._data, PlaceholderArray) or isinstance(
            self._stops._data, PlaceholderArray
        )

    def _is_getitem_at_virtual(self) -> bool:
        is_virtual_starts = (
            isinstance(self._starts._data, VirtualNDArray)
            and not self._starts._data.is_materialized
        )
        is_virtual_stops = (
            isinstance(self._stops._data, VirtualNDArray)
            and not self._stops._data.is_materialized
        )
        is_virtual = is_virtual_starts or is_virtual_stops
        return is_virtual

    cpdef object _getitem_at(self, object where):
        if not self._backend.known_data:
            self._touch_data(recursive=False)
            return self._content._getitem_range(0, 0)

        if where < 0:
            where += self.length_()
        if not (0 <= where < self.length_()) and self._backend.known_data:
            raise ak._errors.index_error(self, where)
        start, stop = self._starts[where], self._stops[where]
        return self._content._getitem_range(start, stop)

    cpdef Content _getitem_range(self, object start, object stop):
        if not self._backend.known_data:
            self._touch_shape(recursive=False)
            return self

        # in non-typetracer mode (and if all lengths are known) we can check if the slice is a no-op
        # (i.e. slicing the full array) and shortcut to avoid noticeable python overhead
        if self._backend.known_data and (start == 0 and stop == self.length_()):
            return self

        return ListArray(
            self._starts[start:stop],
            self._stops[start:stop],
            self._content,
            parameters=self._parameters,
        )

    def _getitem_field(
        self, where: str | SupportsIndex, only_fields: tuple[str, ...] = ()
    ) -> Content:
        return ListArray(
            self._starts,
            self._stops,
            self._content._getitem_field(where, only_fields),
            parameters=None,
        )

    def _getitem_fields(
        self, where: list[str | SupportsIndex], only_fields: tuple[str, ...] = ()
    ) -> Content:
        return ListArray(
            self._starts,
            self._stops,
            self._content._getitem_fields(where, only_fields),
            parameters=None,
        )

    def _carry(self, Index carry, allow_lazy: bool) -> Content:
        assert isinstance(carry, Index)

        try:
            nextstarts = self._starts[carry._data]
            nextstops = self._stops[: self._starts.length_()][carry._data]
        except IndexError as err:
            raise ak._errors.index_error(self, carry._data, str(err)) from err

        return ListArray(
            nextstarts, nextstops, self._content, parameters=self._parameters
        )

    def _compact_offsets64(self, start_at_zero):
        starts_len = self._starts.length_()
        out = Index64.empty(
            starts_len + 1,
            self._backend.nplike,
        )
        assert (
            out._nplike is self._backend.nplike
            and self._starts._nplike is self._backend.nplike
            and self._stops._nplike is self._backend.nplike
        )
        self._backend.maybe_kernel_error(
            kernels.awkward_ListArray_compact_offsets(
                self._backend,
                out._data,
                self._starts._data,
                self._stops._data,
                starts_len,
            )
        )
        return out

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
            and self._starts.length_() is not unknown_length
            and offsets.length_() - 1 != self._starts.length_()
        ):
            raise AssertionError(
                f"cannot broadcast RegularArray of length {self._starts.length_()} to length {offsets.length_() - 1}"
            )

        offsets = offsets.to64()
        nextcarry = Index64.empty(
            self._backend.nplike.index_as_shape_item(offsets[-1]),
            self._backend.nplike,
        )
        assert (
            nextcarry._nplike is self._backend.nplike
            and offsets._nplike is self._backend.nplike
            and self._starts._nplike is self._backend.nplike
            and self._stops._nplike is self._backend.nplike
        )
        self._backend.maybe_kernel_error(
            kernels.awkward_ListArray_broadcast_tooffsets(
                self._backend,
                nextcarry._data,
                offsets._data,
                offsets.length_(),
                self._starts._data,
                self._stops._data,
                self._content.length_(),
            )
        )

        nextcontent = self._content._carry(nextcarry, True)

        return ListOffsetArray(offsets, nextcontent, parameters=self._parameters)

    cdef Index _getitem_jagged_descend(
        self, Index slicestarts, Index slicestops, Content slicecontent
    ):
        """
        Returns the offsets of the output if the lists of the slice have the same
        lengths as the lists of this array, and raises an error if they don't.
        """
        cdef Index outoffsets = Index64.empty(
            slicestarts.length_() + 1,
            self._backend.nplike,
        )
        assert (
            outoffsets._nplike is self._backend.nplike
            and slicestarts._nplike is self._backend.nplike
            and slicestops._nplike is self._backend.nplike
            and self._starts._nplike is self._backend.nplike
            and self._stops._nplike is self._backend.nplike
        )
        error = kernels.awkward_ListArray_getitem_jagged_descend(
            self._backend,
            outoffsets._data,
            slicestarts._data,
            slicestops._data,
            slicestarts.length_(),
            self._starts._data,
            self._stops._data,
        )
        if error is not None:
            self.raise_index_error(error, ListArray(slicestarts, slicestops, slicecontent))

        return outoffsets

    def _getitem_next_jagged(
        self, Index slicestarts, Index slicestops, slicecontent: Content, tail
    ) -> Content:
        slicestarts = slicestarts.to_nplike(self._backend.nplike)
        slicestops = slicestops.to_nplike(self._backend.nplike)
        if self._backend.known_data and slicestarts.length_() != self.length_():
            raise ak._errors.index_error(
                self,
                ListArray(
                    slicestarts, slicestops, slicecontent, parameters=None
                ),
                f"cannot fit jagged slice with length {slicestarts.length_()} into {type(self).__name__} of size {self.length_()}",
            )

        carrylen = None
        if is_jagged_bool(slicecontent):
            nplike = self._backend.nplike
            if self._backend.known_data and not nplike.array_equal(
                slicestops._data - slicestarts._data,
                self.stops.data - self._starts._data,
            ):
                # raises the error for lists of different lengths
                self._getitem_jagged_descend(slicestarts, slicestops, slicecontent)
            lists = normalise_jagged_bool(slicestarts, slicestops, slicecontent)
            slicestarts, slicestops = lists.starts, lists.stops
            slicecontent = lists.content
            # every position selects an element
            carrylen = slicecontent.length

        elif slicecontent.is_option or slicecontent.is_list:
            lists = normalise_jagged(slicestarts, slicestops, slicecontent)
            slicestarts, slicestops = lists.starts, lists.stops
            slicecontent = lists.content

        if isinstance(slicecontent, ListOffsetArray):
            outoffsets = self._getitem_jagged_descend(
                slicestarts, slicestops, slicecontent
            )

            as_list_offset_array = self.to_ListOffsetArray64(False)
            next_content = as_list_offset_array._content[
                as_list_offset_array.offsets[0] : as_list_offset_array.offsets[-1]
            ]

            sliceoffsets = slicecontent._offsets

            outcontent = next_content._getitem_next_jagged(
                sliceoffsets[:-1], sliceoffsets[1:], slicecontent._content, tail
            )

            return ListOffsetArray(
                outoffsets, outcontent, parameters=self._parameters
            )

        elif isinstance(slicecontent, NumpyArray):
            if carrylen is None:
                _carrylen = Index64.empty(1, self._backend.nplike)
                assert (
                    _carrylen._nplike is self._backend.nplike
                    and slicestarts._nplike is self._backend.nplike
                    and slicestops._nplike is self._backend.nplike
                )
                error = kernels.awkward_ListArray_getitem_jagged_carrylen(
                    self._backend,
                    _carrylen._data,
                    slicestarts._data,
                    slicestops._data,
                    slicestarts.length_(),
                )
                if error is not None:
                    self.raise_index_error(error, ListArray(slicestarts, slicestops, slicecontent))
                carrylen = self._backend.nplike.index_as_shape_item(_carrylen[0])

            sliceindex = Index64(slicecontent._data)
            outoffsets = Index64.empty(
                slicestarts.length_() + 1,
                self._backend.nplike,
            )
            nextcarry = Index64.empty(carrylen, self._backend.nplike)

            assert (
                outoffsets._nplike is self._backend.nplike
                and nextcarry._nplike is self._backend.nplike
                and slicestarts._nplike is self._backend.nplike
                and slicestops._nplike is self._backend.nplike
                and sliceindex._nplike is self._backend.nplike
                and self._starts._nplike is self._backend.nplike
                and self._stops._nplike is self._backend.nplike
            )
            error = kernels.awkward_ListArray_getitem_jagged_apply(
                self._backend,
                outoffsets._data,
                nextcarry._data,
                slicestarts._data,
                slicestops._data,
                slicestarts.length_(),
                sliceindex._data,
                sliceindex.length_(),
                self._starts._data,
                self._stops._data,
                self._content.length_(),
            )
            if error is not None:
                self.raise_index_error(error, ListArray(slicestarts, slicestops, slicecontent))
            nextcontent = self._content._carry(nextcarry, True)
            nexthead, nexttail = head_tail(tail)
            outcontent = nextcontent._getitem_next(nexthead, nexttail, None)

            return ListOffsetArray(outoffsets, outcontent, parameters=None)

        elif isinstance(slicecontent, IndexedOptionArray):
            if (
                self._backend.known_data
                and self._starts.length_() < slicestarts.length_()
            ):
                raise ak._errors.index_error(
                    self,
                    ListArray(
                        slicestarts, slicestops, slicecontent, parameters=None
                    ),
                    "jagged slice length differs from array length",
                )

            missing = slicecontent._index
            _numvalid = Index64.empty(1, self._backend.nplike)
            assert (
                _numvalid._nplike is self._backend.nplike
                and slicestarts._nplike is self._backend.nplike
                and slicestops._nplike is self._backend.nplike
                and missing.nplike is self._backend.nplike
            )
            error = kernels.awkward_ListArray_getitem_jagged_numvalid(
                self._backend,
                _numvalid._data,
                slicestarts._data,
                slicestops._data,
                slicestarts.length_(),
                missing.data,
                missing.length,
            )
            if error is not None:
                self.raise_index_error(error, ListArray(slicestarts, slicestops, slicecontent))
            numvalid = self._backend.nplike.index_as_shape_item(_numvalid[0])

            nextcarry = Index64.empty(numvalid, self._backend.nplike)

            smalloffsets = Index64.empty(
                slicestarts.length_() + 1,
                self._backend.nplike,
            )
            largeoffsets = Index64.empty(
                slicestarts.length_() + 1,
                self._backend.nplike,
            )

            assert (
                nextcarry._nplike is self._backend.nplike
                and smalloffsets._nplike is self._backend.nplike
                and largeoffsets._nplike is self._backend.nplike
                and slicestarts._nplike is self._backend.nplike
                and slicestops._nplike is self._backend.nplike
                and missing.nplike is self._backend.nplike
            )
            error = kernels.awkward_ListArray_getitem_jagged_shrink(
                self._backend,
                nextcarry._data,
                smalloffsets._data,
                largeoffsets._data,
                slicestarts._data,
                slicestops._data,
                slicestarts.length_(),
                missing.data,
            )
            if error is not None:
                self.raise_index_error(error, ListArray(slicestarts, slicestops, slicecontent))

            if isinstance(
                slicecontent._content,
                ListOffsetArray,
            ):
                self._getitem_jagged_descend(slicestarts, slicestops, slicecontent)
                # Generate ranges between starts and stops
                as_list_offset_array = self.to_ListOffsetArray64(True)
                nextcontent = as_list_offset_array._content._carry(nextcarry, True)
                next = ListOffsetArray(
                    smalloffsets, nextcontent, parameters=self._parameters
                )
                out = next._getitem_next_jagged(
                    smalloffsets[:-1], smalloffsets[1:], slicecontent._content, tail
                )

            else:
                out = self._getitem_next_jagged(
                    smalloffsets[:-1], smalloffsets[1:], slicecontent._content, tail
                )

            if isinstance(out, ListOffsetArray):
                content = out._content
                if largeoffsets._nplike.known_data:
                    missing_trim = missing[0 : largeoffsets[-1]]
                else:
                    missing_trim = missing
                out = IndexedOptionArray.simplified(
                    missing_trim, content, parameters=self._parameters
                )
                return ListOffsetArray(
                    largeoffsets,
                    out,
                    parameters=self._parameters,
                )
            else:
                raise AssertionError(
                    f"expected ListOffsetArray from ListArray._getitem_next_jagged, got {type(out).__name__}"
                )

        elif isinstance(slicecontent, EmptyArray):
            return self

        else:
            raise AssertionError(
                f"expected Index/IndexedOptionArray/ListOffsetArray in ListArray._getitem_next_jagged, got {type(slicecontent).__name__}"
            )

    def _getitem_next(
        self,
        head: SliceItem | tuple,
        tail: tuple[SliceItem, ...],
        Index advanced,
    ) -> Content:
        cdef Index nextoffsets
        if head is NO_HEAD:
            return self

        elif is_integer_like(head):
            assert advanced is None
            nexthead, nexttail = head_tail(tail)
            lenstarts = self._starts.length_()
            nextcarry = Index64.empty(lenstarts, self._backend.nplike)
            head = normalize_integer_like(head)
            assert (
                nextcarry._nplike is self._backend.nplike
                and self._starts._nplike is self._backend.nplike
                and self._stops._nplike is self._backend.nplike
            )
            self._maybe_index_error(
                kernels.awkward_ListArray_getitem_next_at(
                    self._backend,
                    nextcarry._data,
                    self._starts._data,
                    self._stops._data,
                    lenstarts,
                    head,
                ),
                slicer=head,
            )
            nextcontent = self._content._carry(nextcarry, True)
            return nextcontent._getitem_next(nexthead, nexttail, advanced)

        elif isinstance(head, slice):
            lenstarts = self._starts.length_()

            nexthead, nexttail = head_tail(tail)

            start, stop, step = head.start, head.stop, head.step

            step = 1 if step is None else step
            start = ak._util.kSliceNone if start is None else start
            stop = ak._util.kSliceNone if stop is None else stop

            if self._backend.known_data:
                carrylength = Index64.empty(1, self._backend.nplike)
                assert (
                    carrylength._nplike is self._backend.nplike
                    and self._starts._nplike is self._backend.nplike
                    and self._stops._nplike is self._backend.nplike
                )
                self._maybe_index_error(
                    kernels.awkward_ListArray_getitem_next_range_carrylength(
                        self._backend,
                        carrylength._data,
                        self._starts._data,
                        self._stops._data,
                        lenstarts,
                        start,
                        stop,
                        step,
                    ),
                    slicer=head,
                )
                nextcarry = Index64.empty(carrylength[0], self._backend.nplike)
            else:
                self._touch_data(recursive=False)
                nextcarry = Index64.empty(unknown_length, self._backend.nplike)

            lennextoffsets = lenstarts + 1
            if self._starts.dtype == "int64":
                nextoffsets = Index64.empty(
                    lennextoffsets, self._backend.nplike
                )
            elif self._starts.dtype == "int32":
                nextoffsets = Index32.empty(
                    lennextoffsets, self._backend.nplike
                )
            elif self._starts.dtype == "uint32":
                nextoffsets = IndexU32.empty(
                    lennextoffsets, self._backend.nplike
                )

            assert (
                nextoffsets._nplike is self._backend.nplike
                and nextcarry._nplike is self._backend.nplike
                and self._starts._nplike is self._backend.nplike
                and self._stops._nplike is self._backend.nplike
            )
            self._maybe_index_error(
                kernels.awkward_ListArray_getitem_next_range(
                    self._backend,
                    nextoffsets._data,
                    nextcarry._data,
                    self._starts._data,
                    self._stops._data,
                    lenstarts,
                    start,
                    stop,
                    step,
                ),
                slicer=head,
            )

            nextcontent = self._content._carry(nextcarry, True)

            if advanced is None or (
                advanced.length_() is not unknown_length and advanced.length_() == 0
            ):
                return ListOffsetArray(
                    nextoffsets,
                    nextcontent._getitem_next(nexthead, nexttail, advanced),
                    parameters=self._parameters,
                )
            else:
                if self._backend.known_data:
                    total = Index64.empty(1, self._backend.nplike)
                    assert (
                        total._nplike is self._backend.nplike
                        and nextoffsets._nplike is self._backend.nplike
                    )
                    self._maybe_index_error(
                        kernels.awkward_ListArray_getitem_next_range_counts(
                            self._backend,
                            total._data,
                            nextoffsets._data,
                            lenstarts,
                        ),
                        slicer=head,
                    )
                    nextadvanced = Index64.empty(
                        total[0], self._backend.nplike
                    )
                else:
                    self._touch_data(recursive=False)
                    nextadvanced = Index64.empty(
                        unknown_length, self._backend.nplike
                    )
                advanced = advanced.to_nplike(self._backend.nplike)
                assert (
                    nextadvanced._nplike is self._backend.nplike
                    and advanced._nplike is self._backend.nplike
                    and nextoffsets._nplike is self._backend.nplike
                )
                self._maybe_index_error(
                    kernels.awkward_ListArray_getitem_next_range_spreadadvanced(
                        self._backend,
                        nextadvanced._data,
                        advanced._data,
                        nextoffsets._data,
                        lenstarts,
                    ),
                    slicer=head,
                )
                return ListOffsetArray(
                    nextoffsets,
                    nextcontent._getitem_next(nexthead, nexttail, nextadvanced),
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
            lenstarts = self._starts.length_()
            if "mask_length" in head.metadata:
                self._maybe_mask_length_error(
                    head.metadata["mask_length"],
                    self.stops.data - self.starts.data,
                    head.data,
                )

            nexthead, nexttail = head_tail(tail)
            flathead = self._backend.nplike.reshape(
                self._backend.nplike.asarray(head.data), (-1,)
            )
            regular_flathead = Index64(flathead, nplike=self._backend.nplike)
            if advanced is None or (
                advanced.length_() is not unknown_length and advanced.length_() == 0
            ):
                nextcarry = Index64.empty(
                    lenstarts * flathead.shape[0],
                    self._backend.nplike,
                )
                nextadvanced = Index64.empty(
                    lenstarts * flathead.shape[0],
                    self._backend.nplike,
                )
                assert (
                    nextcarry._nplike is self._backend.nplike
                    and nextadvanced._nplike is self._backend.nplike
                    and self._starts._nplike is self._backend.nplike
                    and self._stops._nplike is self._backend.nplike
                    and regular_flathead._nplike is self._backend.nplike
                )
                self._maybe_index_error(
                    kernels.awkward_ListArray_getitem_next_array(
                        self._backend,
                        nextcarry._data,
                        nextadvanced._data,
                        self._starts._data,
                        self._stops._data,
                        regular_flathead._data,
                        lenstarts,
                        regular_flathead.length_(),
                        self._content.length_(),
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

            else:
                nextcarry = Index64.empty(lenstarts, self._backend.nplike)
                nextadvanced = Index64.empty(lenstarts, self._backend.nplike)
                advanced = advanced.to_nplike(self._backend.nplike)
                assert (
                    nextcarry._nplike is self._backend.nplike
                    and nextadvanced._nplike is self._backend.nplike
                    and self._starts._nplike is self._backend.nplike
                    and self._stops._nplike is self._backend.nplike
                    and regular_flathead._nplike is self._backend.nplike
                    and advanced._nplike is self._backend.nplike
                )
                self._maybe_index_error(
                    kernels.awkward_ListArray_getitem_next_array_advanced(
                        self._backend,
                        nextcarry._data,
                        nextadvanced._data,
                        self._starts._data,
                        self._stops._data,
                        regular_flathead._data,
                        advanced._data,
                        lenstarts,
                        self._content.length_(),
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
            length = self.length_()
            singleoffsets = Index64(head.offsets.data)
            multistarts = Index64.empty(
                head.length * length, self._backend.nplike
            )
            multistops = Index64.empty(
                head.length * length, self._backend.nplike
            )
            nextcarry = Index64.empty(
                head.length * length, self._backend.nplike
            )

            assert (
                multistarts._nplike is self._backend.nplike
                and multistops._nplike is self._backend.nplike
                and singleoffsets._nplike is self._backend.nplike
                and nextcarry._nplike is self._backend.nplike
                and self._starts._nplike is self._backend.nplike
                and self._stops._nplike is self._backend.nplike
            )
            self._maybe_index_error(
                kernels.awkward_ListArray_getitem_jagged_expand(
                    self._backend,
                    multistarts._data,
                    multistops._data,
                    singleoffsets._data,
                    nextcarry._data,
                    self._starts._data,
                    self._stops._data,
                    head.length,
                    length,
                ),
                slicer=head,
            )
            carried = self._content._carry(nextcarry, True)
            down = carried._getitem_next_jagged(
                multistarts, multistops, head._content, tail
            )

            return RegularArray(
                down, headlength, 1, parameters=self._parameters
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

        head, tail = self._merging_strategy(others)

        total_length = 0
        for array in head:
            total_length += array.length

        contents = []

        parameters = self._parameters

        for array in head:
            if isinstance(array, EmptyArray):
                continue

            parameters = parameters_intersect(parameters, array._parameters)
            if isinstance(
                array,
                (
                    ListArray,
                    ListOffsetArray,
                    RegularArray,
                ),
            ):
                contents.append(array.content)
            elif array.is_numpy:
                contents.append(array.to_RegularArray().content)
            else:
                raise ValueError(
                    "cannot merge "
                    + type(self).__name__
                    + " with "
                    + type(array).__name__
                    + "."
                )

        tail_contents = contents[1:]
        nextcontent = contents[0]._mergemany(tail_contents)

        nextstarts = Index64.empty(total_length, self._backend.nplike)
        nextstops = Index64.empty(total_length, self._backend.nplike)

        contentlength_so_far = 0
        length_so_far = 0

        for array in head:
            # We need contiguous content, so let's just convert to RegularArray
            # immediately.
            if array.is_numpy:
                array = array.to_RegularArray()

            if isinstance(
                array,
                (
                    ListArray,
                    ListOffsetArray,
                ),
            ):
                array_starts = array.starts
                array_stops = array.stops

                assert (
                    nextstarts._nplike is self._backend.nplike
                    and nextstops._nplike is self._backend.nplike
                    and array_starts.nplike is self._backend.nplike
                    and array_stops.nplike is self._backend.nplike
                )
                self._backend.maybe_kernel_error(
                    kernels.awkward_ListArray_fill(
                        self._backend,
                        nextstarts._data,
                        length_so_far,
                        nextstops._data,
                        length_so_far,
                        array_starts.data,
                        array_stops.data,
                        array.length,
                        contentlength_so_far,
                    )
                )
                contentlength_so_far += array.content.length

                length_so_far += array.length

            elif isinstance(array, RegularArray):
                listoffsetarray = array.to_ListOffsetArray64(True)

                array_starts = listoffsetarray.starts
                array_stops = listoffsetarray.stops

                assert (
                    nextstarts._nplike is self._backend.nplike
                    and nextstops._nplike is self._backend.nplike
                    and array_starts.nplike is self._backend.nplike
                    and array_stops.nplike is self._backend.nplike
                )
                self._backend.maybe_kernel_error(
                    kernels.awkward_ListArray_fill(
                        self._backend,
                        nextstarts._data,
                        length_so_far,
                        nextstops._data,
                        length_so_far,
                        array_starts.data,
                        array_stops.data,
                        listoffsetarray.length,
                        contentlength_so_far,
                    )
                )
                contentlength_so_far += array.content.length

                length_so_far += array.length

            elif isinstance(array, EmptyArray):
                pass

            else:
                raise AssertionError

        next = ListArray(
            nextstarts, nextstops, nextcontent, parameters=parameters
        )

        if len(tail) == 0:
            return next

        reversed = tail[0]._reverse_merge(next)
        if len(tail) == 1:
            return reversed
        else:
            return reversed._mergemany(tail[1:])

    def _fill_none(self, value: Content) -> Content:
        return ListArray(
            self._starts,
            self._stops,
            self._content._fill_none(value),
            parameters=self._parameters,
        )

    def _local_index(self, axis, depth):
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            return self._local_index_axis0()
        elif posaxis is not None and posaxis + 1 == depth + 1:
            offsets = self._compact_offsets64(True)
            innerlength = self._backend.nplike.index_as_shape_item(
                offsets[-1]
            )  # todo: removed touch_data?
            localindex = Index64.empty(innerlength, self._backend.nplike)
            assert (
                localindex._nplike is self._backend.nplike
                and offsets.nplike is self._backend.nplike
            )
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
            return ListArray(
                self._starts,
                self._stops,
                self._content._local_index(axis, depth + 1),
            )

    def _numbers_to_type(self, name, including_unknown):
        return ListArray(
            self._starts,
            self._stops,
            self._content._numbers_to_type(name, including_unknown),
            parameters=self._parameters,
        )

    def _is_unique(self, negaxis, starts, offsets, outlength):
        if self._starts.length_() is not unknown_length and self._starts.length_() == 0:
            return True

        return self.to_ListOffsetArray64(True)._is_unique(
            negaxis, starts, offsets, outlength
        )

    def _unique(self, negaxis, starts, offsets, outlength):
        if self._starts.length_() is not unknown_length and self._starts.length_() == 0:
            return self

        return self.to_ListOffsetArray64(True)._unique(
            negaxis, starts, offsets, outlength
        )

    def _argsort_next(
        self, negaxis, starts, shifts, offsets, outlength, ascending, stable
    ):
        next = self.to_ListOffsetArray64(True)
        out = next._argsort_next(
            negaxis, starts, shifts, offsets, outlength, ascending, stable
        )
        return out

    def _sort_next(self, negaxis, starts, offsets, outlength, ascending, stable):
        return self.to_ListOffsetArray64(True)._sort_next(
            negaxis, starts, offsets, outlength, ascending, stable
        )

    def _combinations(self, n, replacement, recordlookup, parameters, axis, depth):
        return ListOffsetArray.list_combinations(
            self, n, replacement, recordlookup, parameters, axis, depth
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
        return self.to_ListOffsetArray64(True)._reduce_next(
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

    def _validity_error(self, path):
        if self._backend.known_data and self.stops.length < self.starts.length:
            return f"at {path} ({type(self)!r}): len(stops) < len(starts)"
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
        return (
            self._starts._nbytes_part()
            + self._stops._nbytes_part()
            + self.content._nbytes_part()
        )

    def _pad_none(self, target, axis, depth, clip):
        cdef Index starts_
        cdef Index stops_
        if not clip:
            posaxis = maybe_posaxis(self, axis, depth)
            if posaxis is not None and posaxis + 1 == depth:
                return self._pad_none_axis0(target, clip)
            elif self.parameter("__array__") in ("string", "bytestring"):
                raise AxisError(
                    f"axis={axis} exceeds the depth of this array ({depth})"
                )
            elif posaxis is not None and posaxis + 1 == depth + 1:
                if (
                    self._starts.length_() is not unknown_length
                    and self._starts.length_() == 0
                ):
                    # awkward_ListArray_min_range always reads the first list
                    return self.to_ListOffsetArray64(True)._pad_none(
                        target, axis, depth, clip
                    )
                _min = Index64.empty(1, self._backend.nplike)
                assert (
                    _min._nplike is self._backend.nplike
                    and self._starts._nplike is self._backend.nplike
                    and self._stops._nplike is self._backend.nplike
                )
                self._backend.maybe_kernel_error(
                    kernels.awkward_ListArray_min_range(
                        self._backend,
                        _min._data,
                        self._starts._data,
                        self._stops._data,
                        self._starts.length_(),
                    )
                )
                min_ = self._backend.nplike.index_as_shape_item(_min[0])
                # TODO: Replace the kernel call with below code once typtracer supports '-'
                # min_ = self._backend.nplike.min(self._stops._data - self._starts._data)
                if min_ is not unknown_length and target < min_:
                    if self._content.is_option:
                        return self
                    # the type must not depend on the lengths of the lists
                    return ListArray(
                        self._starts,
                        self._stops,
                        UnmaskedArray.simplified(self._content),
                        parameters=self._parameters,
                    )
                else:
                    _tolength = Index64.empty(1, self._backend.nplike)
                    assert (
                        _tolength._nplike is self._backend.nplike
                        and self._starts._nplike is self._backend.nplike
                        and self._stops._nplike is self._backend.nplike
                    )
                    self._backend.maybe_kernel_error(
                        kernels.awkward_ListArray_rpad_and_clip_length_axis1(
                            self._backend,
                            _tolength._data,
                            self._starts._data,
                            self._stops._data,
                            target,
                            self._starts.length_(),
                        )
                    )
                    tolength = self._backend.nplike.index_as_shape_item(_tolength[0])

                    index = Index64.empty(tolength, self._backend.nplike)
                    starts_ = Index.empty(
                        self._starts.length_(),
                        self._backend.nplike,
                        dtype=self._starts.dtype,
                    )
                    stops_ = Index.empty(
                        self._stops.length_(),
                        self._backend.nplike,
                        dtype=self._stops.dtype,
                    )
                    assert (
                        index._nplike is self._backend.nplike
                        and self._starts._nplike is self._backend.nplike
                        and self._stops._nplike is self._backend.nplike
                        and starts_._nplike is self._backend.nplike
                        and stops_._nplike is self._backend.nplike
                    )
                    self._backend.maybe_kernel_error(
                        kernels.awkward_ListArray_rpad_axis1(
                            self._backend,
                            index._data,
                            self._starts._data,
                            self._stops._data,
                            starts_._data,
                            stops_._data,
                            target,
                            self._starts.length_(),
                        )
                    )
                    next = IndexedOptionArray.simplified(
                        index, self._content, parameters=None
                    )
                    return ListArray(
                        starts_,
                        stops_,
                        next,
                        parameters=self._parameters,
                    )
            else:
                return ListArray(
                    self._starts,
                    self._stops,
                    self._content._pad_none(target, axis, depth + 1, clip),
                    parameters=self._parameters,
                )
        else:
            return self.to_ListOffsetArray64(True)._pad_none(
                target, axis, depth, clip=True
            )

    def _to_arrow(
        self,
        pyarrow: Any,
        mask_node: Content | None,
        validbytes: Content | None,
        length: int,
        options: ToArrowOptions,
    ):
        layout = self
        if validbytes is not None:
            # ArrowNotImplementedError: Lists with non-zero length null components
            # are not supported. Empty the null'ed lists *before* to_ListOffsetArray64
            # compacts the content, so that masked-out (and possibly large) list
            # contents are never copied. ListOffsetArray._to_arrow applies the
            # equivalent fixup, but it can only do so after compaction.
            #
            # `validbytes` covers only the first `length` entries, which is fewer
            # than `self.length_()` when e.g. a ByteMaskedArray's content is longer
            # than its mask.
            nplike = self._backend.nplike
            starts = self._starts._data[:length]
            stops = self._stops._data[:length]
            maskedbytes = validbytes == 0
            if nplike.any(maskedbytes & (starts != stops)):
                zeros = nplike.zeros_like(starts)
                layout = ListArray(
                    Index(nplike.where(maskedbytes, zeros, starts)),
                    Index(nplike.where(maskedbytes, zeros, stops)),
                    self._content,
                    parameters=self._parameters,
                )
        next = layout.to_ListOffsetArray64(False)
        # `to_ListOffsetArray64` always widens the starts/stops of this `ListArray`
        # to 64-bit offsets, but `ListOffsetArray._to_arrow` picks the Arrow type
        # from the offset width. Widening here would turn `list`, `string` and
        # `binary` into their `large_` counterparts for a layout that only has
        # 32-bit indices, so restore the original width when it still fits.
        starts_dtype = layout._starts.dtype
        if starts_dtype in (np.dtype(np.int32), np.dtype(np.uint32)):
            # Only the first `length` lists are converted, and the contiguous path
            # of `to_ListOffsetArray64` keeps a nonzero first offset, so measure
            # the span that will be written, as `ListOffsetArray._to_arrow` does.
            offsets = next._offsets.data[: length + 1]
            start, stop = offsets[0], offsets[-1]
            # int32 starts can still need more than 32 bits after compaction (lists
            # may overlap), so only narrow when the offsets fit. uint32 follows
            # `ListOffsetArray._to_arrow`, which narrows only below int32 max.
            if starts_dtype == np.dtype(np.int32):
                fits = stop - start <= np.iinfo(np.int32).max
            else:
                fits = stop - start < np.iinfo(np.int32).max
            if fits:
                next = ListOffsetArray(
                    Index(
                        self._backend.nplike.astype(offsets - start, np.int32)
                    ),
                    next._content[start:stop],
                    parameters=next._parameters,
                )
        return next._to_arrow(pyarrow, mask_node, validbytes, length, options)

    def _to_backend_array(self, allow_missing, backend):
        array_param = self.parameter("__array__")
        if array_param in {"bytestring", "string"}:
            return self.to_ListOffsetArray64(False)._to_backend_array(
                allow_missing, backend
            )
        else:
            return self.to_RegularArray()._to_backend_array(allow_missing, backend)

    def _remove_structure(
        self, Backend backend, options: RemoveStructureOptions
    ) -> list[Content]:
        return self.to_ListOffsetArray64(False)._remove_structure(backend, options)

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
        if self._backend.known_data and self._starts.length_() != 0:
            startsmin = self._backend.nplike.min(self._starts._data)
            starts = Index(
                self._starts._data - startsmin, nplike=self._backend.nplike
            )
            stops = Index(
                self._stops._data - startsmin, nplike=self._backend.nplike
            )
            content = self._content[
                startsmin : self._backend.nplike.max(self._stops._data)
            ]
        else:
            self._touch_data(recursive=False)
            starts, stops, content = self._starts, self._stops, self._content

        if options["return_array"]:

            def continuation():
                return ListArray(
                    starts,
                    stops,
                    content._recursively_apply(
                        action,
                        depth + 1,
                        copy_context(depth_context),
                        lateral_context,
                        options,
                    ),
                    parameters=self._parameters if options["keep_parameters"] else None,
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
        return self.to_ListOffsetArray64(True).to_packed(recursive)

    def _to_list(self, behavior, json_conversions):
        if not self._backend.known_data:
            raise TypeError("cannot convert typetracer arrays to Python lists")

        return ListOffsetArray.list_to_list(self, behavior, json_conversions)

    def _to_backend(self, Backend backend) -> Self:
        content = self._content.to_backend(backend)
        starts = self._starts.to_nplike(backend.nplike)
        stops = self._stops.to_nplike(backend.nplike)
        return ListArray(starts, stops, content, parameters=self._parameters)

    def _materialize(self, type_) -> Self:
        content = self._content.materialize(type_)
        starts = self._starts.materialize(type_)
        stops = self._stops.materialize(type_)
        return ListArray(starts, stops, content, parameters=self._parameters)

    @property
    def _is_all_materialized(self) -> bool:
        return (
            self._content.is_all_materialized
            and self._starts.is_all_materialized
            and self._stops.is_all_materialized
        )

    @property
    def _is_any_materialized(self) -> bool:
        return (
            self._content.is_any_materialized
            or self._starts.is_any_materialized
            or self._stops.is_any_materialized
        )

    def _is_equal_to(
        self, other: Self, index_dtype: bool, numpyarray: bool, all_parameters: bool
    ) -> bool:
        return (
            self._is_equal_to_generic(other, all_parameters)
            and self._starts.is_equal_to(other.starts, index_dtype, numpyarray)
            and self.stops.is_equal_to(other.stops, index_dtype, numpyarray)
            and self._content._is_equal_to(
                other.content, index_dtype, numpyarray, all_parameters
            )
        )
