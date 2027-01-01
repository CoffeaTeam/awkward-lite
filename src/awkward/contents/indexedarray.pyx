# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

cimport awkward._cpp.kernels as kernels
from awkward._meta.meta cimport (
    IS_INDEXED,
    IS_OPTION,
    IS_UNION,
    Meta,
    contents_to_visit,
)
from awkward._slicing cimport NO_HEAD, head_tail
from awkward.contents.bitmaskedarray cimport BitMaskedArray
from awkward.contents.bytemaskedarray cimport ByteMaskedArray
from awkward.contents.content cimport Content, copy_context
from awkward.contents.emptyarray cimport EmptyArray
from awkward.contents.indexedoptionarray cimport IndexedOptionArray
from awkward.contents.listarray cimport ListArray
from awkward.contents.listoffsetarray cimport ListOffsetArray
from awkward.contents.recordarray cimport RecordArray
from awkward.contents.unionarray cimport UnionArray
from awkward.contents.unmaskedarray cimport UnmaskedArray
from awkward.index cimport Index, Index32, Index64, IndexU32

import copy
from collections.abc import MutableMapping, Sequence

import awkward as ak
from awkward._backends.backend import Backend
from awkward._categorical import are_unique
from awkward._layout import maybe_posaxis
from awkward._nplikes.array_like import ArrayLike, maybe_materialize
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.placeholder import PlaceholderArray
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import TypeTracer
from awkward._nplikes.virtual import VirtualNDArray
from awkward._parameters import (
    parameters_intersect,
    parameters_union,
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
from awkward.forms.indexedform import IndexedForm

if TYPE_CHECKING:
    from awkward._slicing import SliceItem

np = NumpyMetadata.instance()
numpy = Numpy.instance()


cdef class IndexedArray(Content):
    """IndexedArray(index, content, *, parameters=None)
--

    IndexedArray is a general-purpose tool for *lazily* changing the order of
    and/or duplicating some `content` with a
    [np.take](https://docs.scipy.org/doc/numpy/reference/generated/numpy.take.html)
    over the integer buffer `index`.

    It has many uses:

    * representing a lazily applied slice.
    * simulating pointers into another collection.
    * emulating the dictionary encoding of Apache Arrow and Parquet.

    If the `__array__` parameter is `"categorical"`, the contents must be unique.
    Some operations are optimized (for instance, `==` only compares `index` integers)
    and the array can be converted to and from Arrow/Parquet's dictionary encoding.

    To illustrate how the constructor arguments are interpreted, the following is a
    simplified implementation of `__init__`, `__len__`, and `__getitem__`::

        class IndexedArray(Content):
            def __init__(self, index, content):
                assert isinstance(index, (Index32, IndexU32, Index64))
                assert isinstance(content, Content)
                for x in index:
                    assert 0 <= x < len(content)  # index[i] must not be negative
                self.index = index
                self.content = content

            def __len__(self):
                return len(self.index)

            def __getitem__(self, where):
                if isinstance(where, int):
                    if where < 0:
                        where += len(self)
                    assert 0 <= where < len(self)
                    return self.content[self.index[where]]

                elif isinstance(where, slice) and where.step is None:
                    return IndexedArray(
                        self.index[where.start : where.stop], self.content
                    )

                elif isinstance(where, str):
                    return IndexedArray(self.index, self.content[where])

                else:
                    raise AssertionError(where)
    """

    is_indexed = True
    form_cls = IndexedForm
    _state_names = ("_index", "_content", "_backend", "_parameters")

    def __cinit__(self):
        self.flags = IS_INDEXED

    cdef Meta content_(self):
        return self._content

    cdef int set_state(self, dict state) except -1:
        self._index = state["_index"]
        self._content = state["_content"]
        return Content.set_state(self, state)

    def __init__(self, index, content, *, parameters=None):
        if not isinstance(index, (Index64, Index32, IndexU32)):
            raise TypeError(
                f"{type(self).__name__} 'index' must be an Index with dtype in (int32, uint32, int64), "
                f"not {index!r}"
            )
        if not isinstance(content, Content):
            raise TypeError(
                f"{type(self).__name__} 'content' must be a Content subtype, not {content!r}"
            )
        is_cat = parameters is not None and parameters.get("__array__") == "categorical"
        if (<Content>content).flags & (
            IS_INDEXED | IS_OPTION if is_cat else IS_UNION | IS_INDEXED | IS_OPTION
        ):
            raise TypeError(
                "{0} cannot contain a union-type (unless categorical), option-type, or indexed 'content' ({1}); try {0}.simplified instead".format(
                    type(self).__name__, type(content).__name__
                )
            )

        assert (<Index>index)._nplike is (<Content>content)._backend.nplike

        self._index = index
        self._content = content
        self._init(parameters, (<Content>content)._backend)

    @property
    def index(self):
        return self._index

    @property
    def content(self) -> Content:
        return self._content

    def copy(self, index=UNSET, content=UNSET, *, parameters=UNSET):
        return IndexedArray(
            self._index if index is UNSET else index,
            self._content if content is UNSET else content,
            parameters=self._parameters if parameters is UNSET else parameters,
        )

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        return self.copy(
            index=copy.deepcopy(self._index, memo),
            content=copy.deepcopy(self._content, memo),
            parameters=copy.deepcopy(self._parameters, memo),
        )

    @classmethod
    def simplified(cls, index, content, *, parameters=None):
        is_cat = parameters is not None and parameters.get("__array__") == "categorical"

        if content.is_union and not is_cat:
            return content._carry(index, allow_lazy=False).copy(
                parameters=parameters_union(content._parameters, parameters)
            )

        elif content.is_indexed or content.is_option:
            backend = content.backend
            if content.is_indexed:
                inner = content.index
            else:
                inner = content.to_IndexedOptionArray64().index
            result = Index64.empty(index.length, nplike=backend.nplike)

            backend.maybe_kernel_error(
                kernels.awkward_IndexedArray_simplify(
                    backend,
                    result._data,
                    index.data,
                    index.length,
                    inner.data,
                    inner.length,
                )
            )
            if isinstance(content, IndexedArray):
                return IndexedArray(
                    result,
                    content.content,
                    parameters=parameters_union(content._parameters, parameters),
                )
            else:
                return IndexedOptionArray(
                    result,
                    content.content,
                    parameters=parameters_union(content._parameters, parameters),
                )

        else:
            return cls(index, content, parameters=parameters)

    def _form_with_key(self, getkey: Callable[[Content], str | None]) -> IndexedForm:
        form_key = getkey(self)
        return self.form_cls(
            self._index.form,
            self._content._form_with_key(getkey),
            parameters=self._parameters,
            form_key=form_key,
        )

    def _form_with_key_path(self, path: FormKeyPathT) -> IndexedForm:
        return self.form_cls(
            self._index.form,
            self._content._form_with_key_path((*path, None)),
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
        key = getkey(self, form, "index")
        container[key] = ak._util.native_to_byteorder(
            self._index.raw(backend.nplike), byteorder
        )
        self._content._to_buffers(form.content, getkey, container, backend, byteorder)

    def _to_typetracer(self, forget_length: bool) -> Self:
        index = self._index.to_nplike(TypeTracer.instance())
        return IndexedArray(
            index.forget_length() if forget_length else index,
            self._content._to_typetracer(forget_length),
            parameters=self._parameters,
        )

    def _touch_data(self, recursive: bool):
        self._index._touch_data()
        if recursive:
            self._content._touch_data(recursive)

    def _touch_shape(self, recursive: bool):
        self._index._touch_shape()
        if recursive:
            self._content._touch_shape(recursive)

    cdef object length_(self):
        return self._index.length_()

    cdef object maybe_length(self):
        return self._index.maybe_length()

    def __repr__(self):
        return self._repr("", "", "")

    def _repr(self, indent, pre, post):
        out = [indent, pre, "<IndexedArray len="]
        out.append(repr(str(ak._util.maybe_length_of(self))))
        out.append(">")
        out.extend(self._repr_extra(indent + "    "))
        out.append("\n")
        out.append(self._index._repr(indent + "    ", "<index>", "</index>\n"))
        out.append(self._content._repr(indent + "    ", "<content>", "</content>\n"))
        out.append(indent + "</IndexedArray>")
        out.append(post)
        return "".join(out)

    def to_IndexedOptionArray64(self) -> IndexedOptionArray:
        index = self._index
        if index.dtype != np.dtype(np.int64):
            index = index.to64()
        return IndexedOptionArray(
            index, self._content, parameters=self._parameters
        )

    def mask_as_bool(self, valid_when: bool = True) -> ArrayLike:
        if valid_when:
            return self._index._data >= 0
        else:
            return self._index._data < 0

    cpdef Content _getitem_nothing(self):
        return self._content._getitem_range(0, 0)

    def _is_getitem_at_placeholder(self) -> bool:
        if isinstance(self._index._data, PlaceholderArray):
            return True
        return self._content._is_getitem_at_placeholder()

    def _is_getitem_at_virtual(self) -> bool:
        is_virtual = (
            isinstance(self._index._data, VirtualNDArray)
            and not self._index._data.is_materialized
        )
        if is_virtual:
            return True
        return self._content._is_getitem_at_virtual()

    cpdef object _getitem_at(self, object where):
        if not self._backend.known_data:
            self._touch_data(recursive=False)
            return self._content._getitem_at(where)

        if where < 0:
            where += self.length_()
        if self._backend.known_data and not 0 <= where < self.length_():
            raise ak._errors.index_error(self, where)
        return self._content._getitem_at(self._index[where])

    cpdef Content _getitem_range(self, object start, object stop):
        if not self._backend.known_data:
            self._touch_shape(recursive=False)
            return self

        # in non-typetracer mode (and if all lengths are known) we can check if the slice is a no-op
        # (i.e. slicing the full array) and shortcut to avoid noticeable python overhead
        if self._backend.known_data and (start == 0 and stop == self.length_()):
            return self

        return IndexedArray(
            self._index[start:stop], self._content, parameters=self._parameters
        )

    def _getitem_field(
        self, where: str | SupportsIndex, only_fields: tuple[str, ...] = ()
    ) -> Content:
        return IndexedArray.simplified(
            self._index,
            self._content._getitem_field(where, only_fields),
            parameters=None,
        )

    def _getitem_fields(
        self, where: list[str | SupportsIndex], only_fields: tuple[str, ...] = ()
    ) -> Content:
        return IndexedArray.simplified(
            self._index,
            self._content._getitem_fields(where, only_fields),
            parameters=None,
        )

    def _carry(self, Index carry, allow_lazy: bool) -> IndexedArray:
        assert isinstance(carry, Index)

        try:
            nextindex = self._index[carry._data]
        except IndexError as err:
            raise ak._errors.index_error(self, carry._data, str(err)) from err

        return IndexedArray(nextindex, self._content, parameters=self._parameters)

    def _getitem_next_jagged_generic(self, slicestarts, slicestops, slicecontent, tail):
        if self._backend.known_data and slicestarts.length != self.length_():
            raise ak._errors.index_error(
                self,
                ListArray(
                    slicestarts, slicestops, slicecontent, parameters=None
                ),
                f"cannot fit jagged slice with length {slicestarts.length} into {type(self).__name__} of size {self.length_()}",
            )

        nextcarry = Index64.empty(self.length_(), self._backend.nplike)
        assert (
            nextcarry._nplike is self._backend.nplike
            and self._index._nplike is self._backend.nplike
        )
        error = kernels.awkward_IndexedArray_getitem_nextcarry(
            self._backend,
            nextcarry._data,
            self._index._data,
            self._index.length_(),
            self._content.length_(),
        )
        if error is not None:
            self.raise_index_error(error, ListArray(slicestarts, slicestops, slicecontent))
        # an eager carry (allow_lazy = false) to avoid infinite loop (unproven)
        next = self._content._carry(nextcarry, False)
        return next._getitem_next_jagged(slicestarts, slicestops, slicecontent, tail)

    def _getitem_next_jagged(
        self, Index slicestarts, Index slicestops, slicecontent: Content, tail
    ) -> Content:
        return self._getitem_next_jagged_generic(
            slicestarts, slicestops, slicecontent, tail
        )

    def _getitem_next(
        self,
        head: SliceItem | tuple,
        tail: tuple[SliceItem, ...],
        Index advanced,
    ) -> Content:
        if head is NO_HEAD:
            return self

        elif is_integer_like(head) or isinstance(
            head, (slice, Index64, ListOffsetArray)
        ):
            _nexthead, _nexttail = head_tail(tail)

            nextcarry = Index64.empty(self._index.length_(), self._backend.nplike)
            assert (
                nextcarry._nplike is self._backend.nplike
                and self._index._nplike is self._backend.nplike
            )
            self._maybe_index_error(
                kernels.awkward_IndexedArray_getitem_nextcarry(
                    self._backend,
                    nextcarry._data,
                    self._index._data,
                    self._index.length_(),
                    self._content.length_(),
                ),
                head,
            )

            next = self._content._carry(nextcarry, False)
            return next._getitem_next(head, tail, advanced)

        elif isinstance(head, str):
            return self._getitem_next_field(head, tail, advanced)

        elif isinstance(head, list):
            return self._getitem_next_fields(head, tail, advanced)

        elif head is np.newaxis:
            return self._getitem_next_newaxis(tail, advanced)

        elif head is Ellipsis:
            return self._getitem_next_ellipsis(tail, advanced)

        elif isinstance(head, IndexedOptionArray):
            return self._getitem_next_missing(head, tail, advanced)

        else:
            raise AssertionError(repr(head))

    def project(self, mask=None):
        if mask is not None:
            if self._backend.known_data and self._index.length_() != mask.length:
                raise ValueError(
                    f"mask length ({mask.length}) is not equal to {type(self).__name__} length ({self._index.length_()})"
                )
            nextindex = Index64.empty(self._index.length_(), self._backend.nplike)
            assert (
                nextindex._nplike is self._backend.nplike
                and mask.nplike is self._backend.nplike
                and self._index._nplike is self._backend.nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_IndexedArray_overlay_mask(
                    self._backend,
                    nextindex._data,
                    mask.data,
                    self._index._data,
                    self._index.length_(),
                )
            )
            next = IndexedOptionArray(
                nextindex, self._content, parameters=self._parameters
            )
            return next.project()

        else:
            nextcarry = Index64.empty(self.length_(), self._backend.nplike)
            assert (
                nextcarry._nplike is self._backend.nplike
                and self._index._nplike is self._backend.nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_IndexedArray_getitem_nextcarry(
                    self._backend,
                    nextcarry._data,
                    self._index._data,
                    self._index.length_(),
                    self._content.length_(),
                )
            )
            next = self._content._carry(nextcarry, False)
            return next.copy(
                parameters=parameters_union(
                    next._parameters,
                    self._parameters,
                    exclude=(("__array__", "categorical"),),
                )
            )

    def _offsets_and_flattened(self, axis: int, depth: int) -> tuple[Index, Content]:
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            raise AxisError("axis=0 not allowed for flatten")

        else:
            return self.project()._offsets_and_flattened(axis, depth)

    def _merging_strategy(self, others):
        if len(others) == 0:
            raise ValueError(
                "to merge this array with 'others', at least one other must be provided"
            )

        head = [self]
        tail = []

        it_others = iter(others)
        for other in it_others:
            if isinstance(other, UnionArray):
                tail.append(other)
                tail.extend(it_others)
                break
            else:
                head.append(other)

        if any(x.backend.nplike.known_data for x in head + tail) and not all(
            x.backend.nplike.known_data for x in head + tail
        ):
            raise RuntimeError

        return head, tail

    def _reverse_merge(self, other):
        if isinstance(other, EmptyArray):
            return self

        # FIXME: support categorical-categorical merging
        if (
            other.is_indexed
            and other.parameter("__array__")
            == self.parameter("__array__")
            == "categorical"
        ):
            raise NotImplementedError(
                "merging categorical arrays is currently not implemented. "
                "Use `ak.enforce_type` to drop the categorical type and use general merging."
            )

        theirlength = other.length
        mylength = self.length_()
        index = Index64.empty((theirlength + mylength), self._backend.nplike)

        content = other._mergemany([self._content])

        # Fill `index` with a range starting at zero, up to `theirlength`
        assert index._nplike is self._backend.nplike
        self._backend.maybe_kernel_error(
            kernels.awkward_IndexedArray_fill_count(
                self._backend,
                index._data,
                0,
                theirlength,
                0,
            )
        )

        # Fill remaining indices
        assert index._nplike is self._backend.nplike
        self._backend.maybe_kernel_error(
            kernels.awkward_IndexedArray_fill(
                self._backend,
                index._data,
                theirlength,
                self.index.data,
                mylength,
                theirlength,
            )
        )
        # We can directly merge with other options and indexed types, but we must merge parameters
        if other.is_option or other.is_indexed:
            parameters = parameters_union(self._parameters, other._parameters)
        # Otherwise, this option parameters win out
        else:
            parameters = self._parameters

        # Categoricals may only survive if all contents are categorical
        if parameters is not None and parameters.get("__array__") == "categorical":
            parameters = {**parameters}
            del parameters["__array__"]

        return IndexedArray.simplified(
            index, content, parameters=parameters
        )

    def _mergemany(self, others: Sequence[Content]) -> Content:
        if len(others) == 0:
            return self

        head, tail = self._merging_strategy(others)

        total_length = 0
        for array in head:
            total_length += array.length

        contents = []
        contentlength_so_far = 0
        length_so_far = 0
        nextindex = Index64.empty(total_length, nplike=self._backend.nplike)

        parameters = self._parameters
        for array in head:
            if isinstance(array, EmptyArray):
                continue

            if isinstance(
                array,
                (
                    ByteMaskedArray,
                    BitMaskedArray,
                    UnmaskedArray,
                ),
            ):
                array = array.to_IndexedOptionArray64()

            if isinstance(
                array, (IndexedOptionArray, IndexedArray)
            ):
                array = array._trim()  # see: #3185 and #3119
                parameters = parameters_intersect(parameters, array._parameters)

                contents.append(array.content)
                array_index = array.index
                assert (
                    nextindex._nplike is self._backend.nplike
                    and array_index.nplike is self._backend.nplike
                )
                self._backend.maybe_kernel_error(
                    kernels.awkward_IndexedArray_fill(
                        self._backend,
                        nextindex._data,
                        length_so_far,
                        array_index.data,
                        array.length,
                        contentlength_so_far,
                    )
                )
                contentlength_so_far += array.content.length
                length_so_far += array.length
            else:
                contents.append(array)
                assert nextindex._nplike is self._backend.nplike
                self._backend.maybe_kernel_error(
                    kernels.awkward_IndexedArray_fill_count(
                        self._backend,
                        nextindex._data,
                        length_so_far,
                        array.length,
                        contentlength_so_far,
                    )
                )
                contentlength_so_far += array.length
                length_so_far += array.length

                # Categoricals may only survive if all contents are categorical
                if (
                    parameters is not None
                    and parameters.get("__array__") == "categorical"
                ):
                    parameters = {**parameters}
                    del parameters["__array__"]

        tail_contents = contents[1:]
        nextcontent = contents[0]._mergemany(tail_contents)

        # FIXME: support categorical merging?
        if (
            len(contents) > 1
            and parameters is not None
            and parameters.get("__array__") == "categorical"
        ):
            raise NotImplementedError(
                "merging categorical arrays is currently not implemented. "
                "Use `ak.enforce_type` to drop the categorical type and use general merging."
            )

        # Options win out!
        if any(x.is_option for x in head):
            next = IndexedOptionArray(
                nextindex, nextcontent, parameters=parameters
            )
        else:
            next = IndexedArray(
                nextindex, nextcontent, parameters=parameters
            )

        if len(tail) == 0:
            return next

        reversed = tail[0]._reverse_merge(next)
        if len(tail) == 1:
            return reversed
        else:
            return reversed._mergemany(tail[1:])

    def _fill_none(self, value: Content) -> Content:
        if value.backend.nplike.known_data and value.length != 1:
            raise ValueError(
                f"fill_none value length ({value.length}) is not equal to 1"
            )
        return IndexedArray(
            self._index, self._content._fill_none(value), parameters=self._parameters
        )

    def _local_index(self, axis, depth):
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            return self._local_index_axis0()
        else:
            return self.project()._local_index(axis, depth)

    def _unique_index(self):
        return Index64(
            self._backend.nplike.unique_values(self._index._data),
            nplike=self._backend.nplike,
        )

    def _numbers_to_type(self, name, including_unknown):
        return IndexedArray(
            self._index,
            self._content._numbers_to_type(name, including_unknown),
            parameters=self._parameters,
        )

    def _is_unique(self, negaxis, starts, offsets, outlength):
        if self._index.length_() is not unknown_length and self._index.length_() == 0:
            return True

        nextindex = self._unique_index()

        if len(nextindex) != len(self._index):
            return False

        next = self._content._carry(nextindex, False)
        return next._is_unique(negaxis, starts, offsets, outlength)

    def _unique(self, negaxis, starts, offsets, outlength):
        if self._index.length_() is not unknown_length and self._index.length_() == 0:
            return self
        # IndexedArray (non-Option) has no -1 entries, so we don't need the
        # parents-filtering machinery the IndexedOptionArray version uses;
        # just project through the index and delegate. This matches the
        # delegation pattern used by _argsort_next, _sort_next, _reduce_next.
        next = self._content._carry(self._index, False)
        return next._unique(negaxis, starts, offsets, outlength)

    def _argsort_next(
        self, negaxis, starts, shifts, offsets, outlength, ascending, stable
    ):
        next = self._content._carry(self._index, False)
        return next._argsort_next(
            negaxis, starts, shifts, offsets, outlength, ascending, stable
        )

    def _sort_next(self, negaxis, starts, offsets, outlength, ascending, stable):
        next = self._content._carry(self._index, False)
        return next._sort_next(negaxis, starts, offsets, outlength, ascending, stable)

    def _combinations(self, n, replacement, recordlookup, parameters, axis, depth):
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            return self._combinations_axis0(n, replacement, recordlookup, parameters)
        else:
            return self.project()._combinations(
                n, replacement, recordlookup, parameters, axis, depth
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
        next = self._content._carry(self._index, False)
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

    def _validity_error(self, path):
        if (
            self.parameter("__array__") == "categorical"
            and self._backend.known_data
            and not are_unique(self._content)
        ):
            return f'at {path} ("{type(self)}"): __array__ = "categorical" requires contents to be unique'
        error = kernels.awkward_IndexedArray_validity(
            self._backend,
            self._index._data,
            self._index.length_(),
            self._content.length_(),
            False,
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
        return self.index._nbytes_part() + self.content._nbytes_part()

    def _pad_none(self, target, axis, depth, clip):
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            return self._pad_none_axis0(target, clip)
        elif posaxis is not None and posaxis + 1 == depth + 1:
            return self.project()._pad_none(target, axis, depth, clip)
        else:
            return IndexedArray(
                self._index,
                self._content._pad_none(target, axis, depth, clip),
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
        # Handle empty content FIRST, before categorical path
        # This prevents creating DictionaryArray with empty dictionary which causes
        # "Index 0 out of bounds" error and memory corruption during GC
        if self._content.length_() is not unknown_length and self._content.length_() == 0:
            if length != 0 and (
                validbytes is None
                or len(validbytes) < length
                or self._backend.nplike.any(validbytes[:length])
            ):
                raise ValueError(
                    "cannot convert an indexed array with non-null indices into empty content"
                )
            if (
                self.parameter("__array__") == "categorical"
                and options["categorical_as_dictionary"]
            ):
                dictionary = self._content._to_arrow(pyarrow, None, None, 0, options)
                dict_type = pyarrow.dictionary(
                    pyarrow.from_numpy_dtype(self._index.dtype), dictionary.type
                )
                out = pyarrow.nulls(length, type=dict_type)
                if options["extensionarray"]:
                    return ak._connect.pyarrow.AwkwardArrowArray.from_storage(
                        ak._connect.pyarrow.to_awkwardarrow_type(
                            out.type,
                            options["extensionarray"],
                            options["record_is_scalar"],
                            mask_node,
                            self,
                        ),
                        out,
                    )
                return out
            # IndexedOptionArray._to_arrow replaces -1 in the index with 0. So behind
            # every masked value is self._content[0], unless self._content.length == 0.
            # In that case, don't call self._content[index]; it's empty anyway.
            next = self._content
            if next.is_unknown:
                # EmptyArray cannot contain parameters.
                next2 = next
            else:
                next2 = next.copy(
                    parameters=parameters_union(
                        next._parameters,
                        self._parameters,
                        exclude=[("__array__", "categorical")],
                    )
                )
            if length == 0:
                return next2._to_arrow(pyarrow, mask_node, validbytes, 0, options)
            empty = next2._to_arrow(pyarrow, mask_node, None, 0, options)
            # The mask supplies the outer length; the empty content supplies
            # only the type, including any Awkward extension metadata.
            return pyarrow.nulls(length, type=empty.type)

        if (
            not options["categorical_as_dictionary"]
            and self.parameter("__array__") == "categorical"
        ):
            next_parameters = dict(self._parameters)
            del next_parameters["__array__"]
            next = IndexedArray(self._index, self._content, parameters=next_parameters)
            return next._to_arrow(pyarrow, mask_node, validbytes, length, options)

        (index,) = maybe_materialize(self._index.raw(numpy))

        if self.parameter("__array__") == "categorical":
            dictionary = self._content._to_arrow(
                pyarrow, None, None, self._content.length_(), options
            )
            out = pyarrow.DictionaryArray.from_arrays(
                index,
                dictionary,
                None if validbytes is None else ~validbytes,
            )
            if options["extensionarray"]:
                return ak._connect.pyarrow.AwkwardArrowArray.from_storage(
                    ak._connect.pyarrow.to_awkwardarrow_type(
                        out.type,
                        options["extensionarray"],
                        options["record_is_scalar"],
                        mask_node,
                        self,
                    ),
                    out,
                )
            else:
                return out

        else:
            # Original empty content check is now redundant (handled above)
            # but kept for clarity in non-categorical path
            next = self._content._carry(Index(index), False)

            next2 = next.copy(
                parameters=parameters_union(next._parameters, self._parameters)
            )
            return next2._to_arrow(pyarrow, mask_node, validbytes, length, options)

    def _to_backend_array(self, allow_missing, backend):
        return self.project()._to_backend_array(allow_missing, backend)

    def _remove_structure(
        self, backend: Backend, options: RemoveStructureOptions
    ) -> list[Content]:
        return self.project()._remove_structure(backend, options)

    def _recursively_apply(
        self,
        action: ImplementsApplyAction,
        depth: int,
        depth_context: Mapping[str, Any] | None,
        lateral_context: Mapping[str, Any] | None,
        options: ApplyActionOptions,
    ) -> Content | None:
        if self._backend.known_data and self._index.length_() != 0:
            npindex = self._index._data
            indexmin = self._backend.nplike.min(npindex)
            indexmax = self._backend.nplike.max(npindex)
            index = Index(npindex - indexmin, nplike=self._backend.nplike)
            content = self._content[indexmin : indexmax + 1]
        else:
            if not self._backend.known_data:
                self._touch_data(recursive=False)
            index, content = self._index, self._content

        if options["return_array"]:
            if options["return_simplified"]:
                make = IndexedArray.simplified
            else:
                make = IndexedArray

            def continuation():
                return make(
                    index,
                    content._recursively_apply(
                        action,
                        depth,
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
                    depth,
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
        if self.parameter("__array__") == "categorical":
            content = self._content.to_packed(True) if recursive else self._content
            return IndexedArray(self._index, content, parameters=self._parameters)
        else:
            projected = self.project()
            return projected.to_packed(True) if recursive else projected

    def _to_list(self, behavior, json_conversions):
        if not self._backend.known_data:
            raise TypeError("cannot convert typetracer arrays to Python lists")

        out = self._to_list_custom(behavior, json_conversions)
        if out is not None:
            return out

        (index,) = maybe_materialize(self._index.raw(numpy))
        nextcontent = self._content._carry(Index(index), False)
        return nextcontent._to_list(behavior, json_conversions)

    def _to_backend(self, backend: Backend) -> Self:
        content = self._content.to_backend(backend)
        index = self._index.to_nplike(backend.nplike)
        return IndexedArray(index, content, parameters=self._parameters)

    def _materialize(self, type_) -> Self:
        content = self._content.materialize(type_)
        index = self._index.materialize(type_)
        return IndexedArray(index, content, parameters=self._parameters)

    @property
    def _is_all_materialized(self) -> bool:
        return self._content.is_all_materialized and self._index.is_all_materialized

    @property
    def _is_any_materialized(self) -> bool:
        return self._content.is_any_materialized or self._index.is_any_materialized

    def _push_inside_record_or_project(self) -> Self | RecordArray:
        if self.content.is_record:
            return RecordArray(
                contents=[
                    IndexedArray.simplified(self._index, c)
                    for c in contents_to_visit(self._content)
                ],
                fields=self.content._fields,
                length=self.length_(),
                backend=self._backend,
                parameters=parameters_union(self.content._parameters, self._parameters),
            )
        else:
            return self.project()

    def _is_equal_to(
        self, other: Self, index_dtype: bool, numpyarray: bool, all_parameters: bool
    ) -> bool:
        return (
            self._is_equal_to_generic(other, all_parameters)
            and self._index.is_equal_to(other.index, index_dtype, numpyarray)
            and self._content._is_equal_to(
                other.content, index_dtype, numpyarray, all_parameters
            )
        )

    def _trim(self) -> Self:
        nplike = self._backend.nplike

        if not nplike.known_data or self._index.length_() == 0:
            return self

        idx_buf = nplike.asarray(self._index._data, copy=True)
        min_idx = nplike.min(idx_buf)
        max_idx = nplike.max(idx_buf)
        idx_buf -= min_idx
        index = Index(idx_buf)

        # left and right trim
        content = self._content._getitem_range(min_idx, max_idx + 1)
        return IndexedArray(index, content, parameters=self._parameters)
