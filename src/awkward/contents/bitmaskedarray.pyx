# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

from awkward._extension_types cimport allow_patching
cimport awkward._cpp.kernels as kernels
from awkward._meta.meta cimport IS_INDEXED, IS_OPTION, IS_UNION, Meta
from awkward._slicing cimport NO_HEAD
from awkward.contents.bytemaskedarray cimport ByteMaskedArray
from awkward.contents.content cimport Content, copy_context, LazyLengthContent
from awkward.contents.indexedoptionarray cimport IndexedOptionArray
from awkward.contents.listoffsetarray cimport ListOffsetArray
from awkward.index cimport INDEXU8, Index, Index64, Index8, IndexU8

import copy
import json
import math
from collections.abc import MutableMapping, Sequence

import awkward as ak
from awkward._backends.backend import Backend
from awkward._nplikes.array_like import ArrayLike
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.placeholder import PlaceholderArray
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import MaybeNone, TypeTracer
from awkward._nplikes.virtual import VirtualNDArray
from awkward._regularize import is_integer, is_integer_like
from awkward._typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Self,
    SupportsIndex,
)
from awkward._util import UNSET
from awkward.forms.bitmaskedform import BitMaskedForm
from awkward.forms.form import Form, FormKeyPathT

if TYPE_CHECKING:
    from awkward._slicing import SliceItem

np = NumpyMetadata.instance()
numpy = Numpy.instance()


cdef class BitMaskedArray(LazyLengthContent):
    """BitMaskedArray(mask, content, valid_when, length, lsb_order, length_generator=None, *, parameters=None)
--

    Like #ak.contents.ByteMaskedArray, BitMaskedArray implements an
    #ak.types.OptionType with two buffers, `mask` and `content`.
    However, the boolean `mask` values are packed into a bitmap.

    BitMaskedArray has an additional parameter, `lsb_order`; if True,
    the position of each bit is in
    [Least-Significant Bit order](https://en.wikipedia.org/wiki/Bit_numbering)
    (LSB)::

        is_valid[j] = bool(mask[j // 8] & (1 << (j % 8))) == valid_when

    If False, the position of each bit is in Most-Significant Bit order
    (MSB)::

        is_valid[j] = bool(mask[j // 8] & (128 >> (j % 8))) == valid_when

    If the logical size of the buffer is not a multiple of 8, the `mask`
    has to be padded. Thus, an explicit `length` is also part of the
    class's definition.

    This is equivalent to *all* of Apache Arrow's array types because they all
    [use bitmaps](https://arrow.apache.org/docs/format/Columnar.html#validity-bitmaps)
    to mask their data, with `valid_when=True` and `lsb_order=True`.

    To illustrate how the constructor arguments are interpreted, the following is a
    simplified implementation of `__init__`, `__len__`, and `__getitem__`::

        class BitMaskedArray(Content):
            def __init__(self, mask, content, valid_when, length, lsb_order):
                assert isinstance(mask, IndexU8)
                assert isinstance(content, Content)
                assert isinstance(valid_when, bool)
                assert isinstance(length, int) and length >= 0
                assert isinstance(lsb_order, bool)
                assert len(mask) <= len(content)
                self.mask = mask
                self.content = content
                self.valid_when = valid_when
                self.length = length
                self.lsb_order = lsb_order

            def __len__(self):
                return self.length

            def __getitem__(self, where):
                if isinstance(where, int):
                    if where < 0:
                        where += len(self)
                    assert 0 <= where < len(self)
                    if self.lsb_order:
                        bit = bool(self.mask[where // 8] & (1 << (where % 8)))
                    else:
                        bit = bool(self.mask[where // 8] & (128 >> (where % 8)))
                    if bit == self.valid_when:
                        return self.content[where]
                    else:
                        return None

                elif isinstance(where, slice) and where.step is None:
                    # In general, slices must convert BitMaskedArray to ByteMaskedArray.
                    bytemask = np.unpackbits(
                        self.mask, bitorder=("little" if self.lsb_order else "big")
                    ).view(bool)
                    return ByteMaskedArray(
                        bytemask[where.start : where.stop],
                        self.content[where.start : where.stop],
                        valid_when=self.valid_when,
                    )

                elif isinstance(where, str):
                    return BitMaskedArray(
                        self.mask,
                        self.content[where],
                        valid_when=self.valid_when,
                        length=self.length,
                        lsb_order=self.lsb_order,
                    )

                else:
                    raise AssertionError(where)
    """

    is_option = True
    form_cls = BitMaskedForm
    _state_names = (
        "_mask",
        "_content",
        "_valid_when",
        "_lsb_order",
        "_length",
        "_backend",
        "_parameters",
    )

    def __cinit__(self):
        self.flags = IS_OPTION

    cdef Meta child(self):
        return self._content

    cdef int set_state(self, dict state) except -1:
        self._mask = state["_mask"]
        self._content = state["_content"]
        self._valid_when = state["_valid_when"]
        self._lsb_order = state["_lsb_order"]
        return LazyLengthContent.set_state(self, state)

    def __init__(
        self,
        mask,
        content,
        valid_when,
        length,
        lsb_order,
        length_generator=None,
        *,
        parameters=None,
    ):
        if not (isinstance(mask, Index) and (<Index>mask).tag == INDEXU8):
            raise TypeError(
                f"{type(self).__name__} 'mask' must be an Index with dtype=uint8, not {mask!r}"
            )
        if not isinstance(content, Content):
            raise TypeError(
                f"{type(self).__name__} 'content' must be a Content subtype, not {content!r}"
            )
        if (<Content>content).flags & (IS_UNION | IS_INDEXED | IS_OPTION):
            raise TypeError(
                "{0} cannot contain a union-type, option-type, or indexed 'content' ({1}); try {0}.simplified instead".format(
                    type(self).__name__, type(content).__name__
                )
            )
        if not isinstance(valid_when, bool):
            raise TypeError(
                f"{type(self).__name__} 'valid_when' must be boolean, not {valid_when!r}"
            )
        if length is not unknown_length and not (is_integer(length) and length >= 0):
            raise TypeError(
                f"{type(self).__name__} 'length' must be a non-negative integer, not {length}"
            )
        if not isinstance(lsb_order, bool):
            raise TypeError(
                f"{type(self).__name__} 'lsb_order' must be boolean, not {lsb_order!r}"
            )
        if (
            (<Content>content)._backend.known_data
            and length is not unknown_length
            and (<Index>mask).maybe_length() is not unknown_length
            and length > mask.length * 8
        ):
            raise ValueError(
                f"{type(self).__name__} 'length' ({length}) must be <= len(mask) * 8 ({mask.length * 8})"
            )
        if (
            (<Content>content)._backend.known_data
            and length is not unknown_length
            and (<Content>content).maybe_length() is not unknown_length
            and length > content.length
        ):
            raise ValueError(
                f"{type(self).__name__} 'length' ({length}) must be <= len(content) ({content.length})"
            )

        assert (<Index>mask)._nplike is (<Content>content)._backend.nplike

        self._mask = mask
        self._content = content
        self._valid_when = valid_when
        self._lsb_order = lsb_order
        self.init_length(length, length_generator)
        self._init(parameters, (<Content>content)._backend)

    @property
    def mask(self):
        return self._mask

    @property
    def valid_when(self):
        return self._valid_when

    @property
    def lsb_order(self):
        return self._lsb_order

    @property
    def content(self) -> Content:
        return self._content

    def copy(
        self,
        mask=UNSET,
        content=UNSET,
        valid_when=UNSET,
        length=UNSET,
        lsb_order=UNSET,
        length_generator=UNSET,
        *,
        parameters=UNSET,
    ):
        # before the length, see LazyLengthContent
        generator = self._length_generator
        return BitMaskedArray(
            self._mask if mask is UNSET else mask,
            self._content if content is UNSET else content,
            self._valid_when if valid_when is UNSET else valid_when,
            self._length if length is UNSET else length,
            self._lsb_order if lsb_order is UNSET else lsb_order,
            generator if length_generator is UNSET else length_generator,
            parameters=self._parameters if parameters is UNSET else parameters,
        )

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        return self.copy(
            mask=copy.deepcopy(self._mask, memo),
            content=copy.deepcopy(self._content, memo),
            parameters=copy.deepcopy(self._parameters, memo),
        )

    @classmethod
    def simplified(
        cls,
        mask,
        content,
        valid_when,
        length,
        lsb_order,
        length_generator=None,
        *,
        parameters=None,
    ):
        cdef Index index
        if content.is_union or content.is_indexed or content.is_option:
            backend = content.backend
            index = Index64.empty(mask.length * 8, backend.nplike)
            backend.maybe_kernel_error(
                kernels.awkward_BitMaskedArray_to_IndexedOptionArray(
                    backend,
                    index.raw(backend.nplike),
                    mask.data,
                    mask.length,
                    valid_when,
                    lsb_order,
                ),
            )
            if content.is_union:
                return content._union_of_optionarrays(index[0:length], parameters)
            else:
                return IndexedOptionArray.simplified(
                    index[0:length], content, parameters=parameters
                )
        else:
            return cls(
                mask,
                content,
                valid_when,
                length,
                lsb_order,
                length_generator=length_generator,
                parameters=parameters,
            )

    def _form_with_key(self, getkey: Callable[[Content], str | None]) -> BitMaskedForm:
        form_key = getkey(self)
        return self.form_cls(
            self._mask.form,
            self._content._form_with_key(getkey),
            self._valid_when,
            self._lsb_order,
            parameters=self._parameters,
            form_key=form_key,
        )

    def _form_with_key_path(self, path: FormKeyPathT) -> BitMaskedForm:
        return self.form_cls(
            self._mask.form,
            self._content._form_with_key_path((*path, None)),
            self._valid_when,
            self._lsb_order,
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
        key = getkey(self, form, "mask")
        container[key] = ak._util.native_to_byteorder(
            self._mask.raw(backend.nplike), byteorder
        )
        self._content._to_buffers(form.content, getkey, container, backend, byteorder)

    def _to_typetracer(self, forget_length: bool) -> Self:
        tt = TypeTracer.instance()
        return BitMaskedArray(
            self._mask.to_nplike(tt),
            self._content._to_typetracer(forget_length),
            self._valid_when,
            unknown_length if forget_length else self._length,
            self._lsb_order,
            parameters=self._parameters,
        )

    def _touch_data(self, recursive: bool):
        self._mask._touch_data()
        if recursive:
            self._content._touch_data(recursive)

    def _touch_shape(self, recursive: bool):
        self._mask._touch_shape()
        if recursive:
            self._content._touch_shape(recursive)

    cdef object compute_length(self, object generator):
        length = self._length if generator is None else generator()
        assert is_integer(length), (
            f"BitMaskedArray length must be an integer for an array with concrete data, not {type(length)}"
        )
        return length

    def __repr__(self):
        return self._repr("", "", "")

    def _repr(self, indent, pre, post):
        out = [indent, pre, "<BitMaskedArray valid_when="]
        out.append(repr(json.dumps(self._valid_when)))
        out.append(" lsb_order=")
        out.append(repr(json.dumps(self._lsb_order)))
        out.append(" len=")
        out.append(repr(str(ak._util.maybe_length_of(self))))
        out.append(">")
        out.extend(self._repr_extra(indent + "    "))
        out.append("\n")
        out.append(self._mask._repr(indent + "    ", "<mask>", "</mask>\n"))
        out.append(self._content._repr(indent + "    ", "<content>", "</content>\n"))
        out.append(indent + "</BitMaskedArray>")
        out.append(post)
        return "".join(out)

    def to_IndexedOptionArray64(self) -> IndexedOptionArray:
        cdef Index index
        index = Index64.empty(self._mask.length_() * 8, self._backend.nplike)
        assert (
            index._nplike is self._backend.nplike
            and self._mask._nplike is self._backend.nplike
        )
        self._backend.maybe_kernel_error(
            kernels.awkward_BitMaskedArray_to_IndexedOptionArray(
                self._backend,
                index.raw(self._backend.nplike),
                self._mask._data,
                self._mask.length_(),
                self._valid_when,
                self._lsb_order,
            ),
        )
        return IndexedOptionArray(
            index[0 : self.length_()], self._content, parameters=self._parameters
        )

    def to_ByteMaskedArray(self):
        cdef Index bytemask
        bytemask = Index8.empty(self._mask.length_() * 8, self._backend.nplike)
        assert (
            bytemask._nplike is self._backend.nplike
            and self._mask._nplike is self._backend.nplike
        )
        self._backend.maybe_kernel_error(
            kernels.awkward_BitMaskedArray_to_ByteMaskedArray(
                self._backend,
                bytemask._data,
                self._mask._data,
                self._mask.length_(),
                False,  # this differs from the kernel call in 'bytemask'
                self._lsb_order,
            )
        )
        return ByteMaskedArray(
            bytemask[: self.length_()],
            self._content,
            self._valid_when,
            parameters=self._parameters,
        )

    def to_BitMaskedArray(self, valid_when, lsb_order):
        if lsb_order == self._lsb_order:
            if valid_when == self._valid_when:
                return self
            else:
                return BitMaskedArray(
                    IndexU8(~self._mask._data),
                    self._content,
                    valid_when,
                    self.length_(),
                    lsb_order,
                    parameters=self._parameters,
                )

        else:
            bit_order = "little" if lsb_order else "big"
            bytemask = self.backend.nplike.unpackbits(
                self._mask._data, bitorder=bit_order
            )
            bitmask = self.backend.nplike.packbits(bytemask, bitorder=bit_order)

            if valid_when != self._valid_when:
                bitmask = ~bitmask

            return BitMaskedArray(
                IndexU8(bitmask),
                self._content,
                valid_when,
                self.length_(),
                lsb_order,
                parameters=self._parameters,
            )

    def mask_as_bool(self, valid_when=None):
        cdef Index bytemask
        if valid_when is None:
            valid_when = self._valid_when

        bytemask = Index8.empty(self._mask.length_() * 8, self._backend.nplike)
        assert (
            bytemask._nplike is self._backend.nplike
            and self._mask._nplike is self._backend.nplike
        )
        self._backend.maybe_kernel_error(
            kernels.awkward_BitMaskedArray_to_ByteMaskedArray(
                self._backend,
                bytemask._data,
                self._mask._data,
                self._mask.length_(),
                0 if valid_when == self._valid_when else 1,
                self._lsb_order,
            )
        )
        return bytemask._data[
            : self._backend.nplike.shape_item_as_index(self.length_())
        ].view(np.bool_)

    cpdef Content _getitem_nothing(self):
        return self._content._getitem_range(0, 0)

    def _is_getitem_at_placeholder(self) -> bool:
        if isinstance(self._mask._data, PlaceholderArray):
            return True
        return self._content._is_getitem_at_placeholder()

    def _is_getitem_at_virtual(self) -> bool:
        is_virtual = (
            isinstance(self._mask._data, VirtualNDArray)
            and not self._mask._data.is_materialized
        )
        if is_virtual:
            return True
        return self._content._is_getitem_at_virtual()

    cpdef object _getitem_at(self, object where):
        if not self._backend.known_data:
            self._touch_data(recursive=False)
            return MaybeNone(self._content._getitem_at(where))

        if where < 0:
            where += self.length_()
        if not (0 <= where < self.length_()) and self._backend.known_data:
            raise ak._errors.index_error(self, where)
        if self._lsb_order:
            bit = bool(self._mask[where // 8] & (1 << (where % 8)))
        else:
            bit = bool(self._mask[where // 8] & (128 >> (where % 8)))
        if bit == self._valid_when:
            return self._content._getitem_at(where)
        else:
            return None

    cpdef Content _getitem_range(self, object start, object stop):
        return self.to_ByteMaskedArray()._getitem_range(start, stop)

    def _getitem_field(
        self, where: str | SupportsIndex, only_fields: tuple[str, ...] = ()
    ) -> Content:
        return BitMaskedArray.simplified(
            self._mask,
            self._content._getitem_field(where, only_fields),
            self._valid_when,
            self.length_(),
            self._lsb_order,
            parameters=None,
        )

    def _getitem_fields(
        self, where: list[str | SupportsIndex], only_fields: tuple[str, ...] = ()
    ) -> Content:
        return BitMaskedArray.simplified(
            self._mask,
            self._content._getitem_fields(where, only_fields),
            self._valid_when,
            self.length_(),
            self._lsb_order,
            parameters=None,
        )

    def _carry(self, Index carry, allow_lazy: bool) -> Content:
        assert isinstance(carry, Index)
        return self.to_ByteMaskedArray()._carry(carry, allow_lazy)

    def _getitem_next_jagged(
        self, Index slicestarts, Index slicestops, slicecontent: Content, tail
    ) -> Content:
        return self.to_ByteMaskedArray()._getitem_next_jagged(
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
            return self.to_ByteMaskedArray()._getitem_next(head, tail, advanced)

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
        return self.to_ByteMaskedArray().project(mask)

    def _offsets_and_flattened(self, axis: int, depth: int) -> tuple[Index, Content]:
        return self.to_ByteMaskedArray()._offsets_and_flattened(axis, depth)

    def _reverse_merge(self, other):
        return self.to_IndexedOptionArray64()._reverse_merge(other)

    def _mergemany(self, others: Sequence[Content]) -> Content:
        if len(others) == 0:
            return self

        out = self.to_IndexedOptionArray64()._mergemany(others)

        if all(
            isinstance(x, BitMaskedArray)
            and x._valid_when == self._valid_when
            and x._lsb_order == self._lsb_order
            for x in others
        ):
            return out.to_BitMaskedArray(self._valid_when, self._lsb_order)
        else:
            return out

    def _fill_none(self, value: Content) -> Content:
        return self.to_IndexedOptionArray64()._fill_none(value)

    def _local_index(self, axis, depth):
        return self.to_ByteMaskedArray()._local_index(axis, depth)

    def _numbers_to_type(self, name, including_unknown):
        return self.to_ByteMaskedArray()._numbers_to_type(name, including_unknown)

    def _is_unique(self, negaxis, starts, offsets, outlength):
        if self._mask.length_() is not unknown_length and self._mask.length_() == 0:
            return True
        return self.to_IndexedOptionArray64()._is_unique(
            negaxis, starts, offsets, outlength
        )

    def _unique(self, negaxis, starts, offsets, outlength):
        if self._mask.length_() is not unknown_length and self._mask.length_() == 0:
            return self
        out = self.to_IndexedOptionArray64()._unique(
            negaxis, starts, offsets, outlength
        )
        if negaxis is None:
            return out
        else:
            return out._content

    def _argsort_next(
        self, negaxis, starts, shifts, offsets, outlength, ascending, stable
    ):
        return self.to_IndexedOptionArray64()._argsort_next(
            negaxis, starts, shifts, offsets, outlength, ascending, stable
        )

    def _sort_next(self, negaxis, starts, offsets, outlength, ascending, stable):
        return self.to_IndexedOptionArray64()._sort_next(
            negaxis, starts, offsets, outlength, ascending, stable
        )

    def _combinations(self, n, replacement, recordlookup, parameters, axis, depth):
        return self.to_ByteMaskedArray()._combinations(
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
        return self.to_ByteMaskedArray()._reduce_next(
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
        if self._backend.known_data and self.mask.length * 8 < self.length_():
            return f"at {path} ({type(self)!r}): len(mask) * 8 < length"
        elif self._backend.known_data and self._content.length_() < self.length_():
            return f"at {path} ({type(self)!r}): len(content) < length"
        else:
            return self._content._validity_error(path + ".content")

    def _nbytes_part(self):
        return self.mask._nbytes_part() + self.content._nbytes_part()

    def _pad_none(self, target, axis, depth, clip):
        return self.to_ByteMaskedArray()._pad_none(target, axis, depth, clip)

    def _to_arrow(
        self,
        pyarrow: Any,
        mask_node: Content | None,
        validbytes: Content | None,
        length: int,
        options: ToArrowOptions,
    ):
        return self.to_ByteMaskedArray()._to_arrow(
            pyarrow, mask_node, validbytes, length, options
        )

    def _to_backend_array(self, allow_missing, backend):
        return self.to_ByteMaskedArray()._to_backend_array(allow_missing, backend)

    def _remove_structure(
        self, backend: Backend, options: RemoveStructureOptions
    ) -> list[Content]:
        branch, depth = self.branch_depth
        if branch or options["drop_nones"] or depth > 1:
            return self.project()._remove_structure(backend, options)
        else:
            return [self]

    def _drop_none(self) -> Content:
        return self.to_ByteMaskedArray()._drop_none()

    def _recursively_apply(
        self,
        action: ImplementsApplyAction,
        int depth,
        depth_context: Mapping[str, Any] | None,
        lateral_context: Mapping[str, Any] | None,
        options: ApplyActionOptions,
    ) -> Content | None:
        if self._backend.known_data:
            content = self._content[0 : self.length_()]
        else:
            content = self._content

        if options["return_array"]:
            if options["return_simplified"]:
                make = BitMaskedArray.simplified
            else:
                make = BitMaskedArray

            def continuation():
                return make(
                    self._mask,
                    content._recursively_apply(
                        action,
                        depth,
                        copy_context(depth_context),
                        lateral_context,
                        options,
                    ),
                    self._valid_when,
                    self.length_(),
                    self._lsb_order,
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
        if self._content.is_record:
            next = self.to_IndexedOptionArray64()

            content = (
                next._content[: self.length_()].to_packed(True)
                if recursive
                else next._content[: self.length_()]
            )

            return IndexedOptionArray(
                next._index, content, parameters=next._parameters
            )

        else:
            if self.length_() is not unknown_length:
                excess_length = math.ceil(self.length_() / 8.0)
            else:
                excess_length = unknown_length
            if (
                self._mask.length_() is not unknown_length
                and excess_length is not unknown_length
                and self._mask.length_() == excess_length
            ):
                mask = self._mask
            else:
                mask = self._mask[:excess_length]

            content = (
                self._content[: self.length_()].to_packed(True)
                if recursive
                else self._content[: self.length_()]
            )

            return BitMaskedArray(
                mask,
                content,
                self._valid_when,
                self.length_(),
                self._lsb_order,
                parameters=self._parameters,
            )

    def _to_list(self, behavior, json_conversions):
        if not self._backend.known_data:
            raise TypeError("cannot convert typetracer arrays to Python lists")

        out = self._to_list_custom(behavior, json_conversions)
        if out is not None:
            return out

        mask = self.mask_as_bool(valid_when=True)[: self.length_()]
        out = self._content._getitem_range(0, self.length_())._to_list(
            behavior, json_conversions
        )

        for i, isvalid in enumerate(mask):
            if not isvalid:
                out[i] = None

        return out

    def _to_backend(self, backend: Backend) -> Self:
        content = self._content.to_backend(backend)
        mask = self._mask.to_nplike(backend.nplike)
        # before the length, see LazyLengthContent
        generator = self._length_generator
        return BitMaskedArray(
            mask,
            content,
            valid_when=self._valid_when,
            length=self._length,
            lsb_order=self._lsb_order,
            length_generator=generator,
            parameters=self._parameters,
        )

    def _materialize(self, type_) -> Self:
        content = self._content.materialize(type_)
        mask = self._mask.materialize(type_)
        return BitMaskedArray(
            mask,
            content,
            valid_when=self._valid_when,
            length=self.length_(),
            lsb_order=self._lsb_order,
            parameters=self._parameters,
        )

    @property
    def _is_all_materialized(self) -> bool:
        return self._content.is_all_materialized and self._mask.is_all_materialized

    @property
    def _is_any_materialized(self) -> bool:
        return self._content.is_any_materialized or self._mask.is_any_materialized

    def _is_equal_to(
        self, other: Self, index_dtype: bool, numpyarray: bool, all_parameters: bool
    ) -> bool:
        return (
            self._is_equal_to_generic(other, all_parameters)
            and self._valid_when == other.valid_when
            and self._lsb_order == other.lsb_order
            and self._mask.is_equal_to(other.mask, index_dtype, numpyarray)
            and self._content._is_equal_to(
                other.content, index_dtype, numpyarray, all_parameters
            )
        )


allow_patching(BitMaskedArray)
