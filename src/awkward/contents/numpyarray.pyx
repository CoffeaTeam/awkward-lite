# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

cimport numpy as cnp

from awkward._extension_types cimport allow_patching
from awkward._backends.backend cimport Backend
cimport awkward._cpp.kernels as kernels
from awkward._meta.meta cimport IS_NUMPY, Meta
from awkward._slicing cimport NO_HEAD
from awkward.contents.bytemaskedarray cimport ByteMaskedArray
from awkward.contents.content cimport Content, copy_context
from awkward.contents.emptyarray cimport EmptyArray
from awkward.contents.indexedoptionarray cimport IndexedOptionArray
from awkward.contents.listarray cimport ListArray
from awkward.contents.listoffsetarray cimport ListOffsetArray
from awkward.contents.recordarray cimport RecordArray
from awkward.contents.regulararray cimport RegularArray
from awkward.index cimport Index, Index64, Index8, first_dimension

import copy
from collections.abc import Mapping, MutableMapping, Sequence

import awkward as ak
from awkward._backends.backend import Backend
from awkward._backends.dispatch import backend_of_obj
from awkward._backends.numpy import NumpyBackend
from awkward._backends.typetracer import TypeTracerBackend
from awkward._layout import maybe_posaxis
from awkward._nplikes import to_nplike
from awkward._nplikes.array_like import ArrayLike, maybe_materialize
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import IndexType, NumpyMetadata
from awkward._nplikes.placeholder import PlaceholderArray
from awkward._nplikes.shape import ShapeItem, unknown_length
from awkward._nplikes.typetracer import TypeTracerArray
from awkward._nplikes.virtual import VirtualNDArray
from awkward._parameters import (
    parameters_intersect,
)
from awkward._regularize import is_integer_like
from awkward._typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Final,
    Self,
    SupportsIndex,
    final,
)
from awkward._util import UNSET
from awkward.errors import AxisError
from awkward.forms.form import Form, FormKeyPathT
from awkward.forms.numpyform import NumpyForm
from awkward.types.numpytype import dtype_to_primitive, primitive_to_dtype

if TYPE_CHECKING:
    from awkward._slicing import SliceItem

np = NumpyMetadata.instance()
numpy = Numpy.instance()
cdef Backend numpy_backend = NumpyBackend.instance()


def _argsort_rearrange_shifted(backend, nextcarry, shifts, offsets, outlength, starts):
    """Turn the local positions in ``nextcarry``, which an argsort kernel
    computed without the missing values that an option node above removed,
    into positions that count those missing values, in place."""
    cdef Index parents
    # awkward_NumpyArray_rearrange_shifted's phase-2 loop walks
    # `shifts.length` (independent of the bin count), and for each
    # shift index it reads parents[i] to find the outer bin. We
    # derive parents from offsets here.
    nplike = backend.nplike
    # Cast `counts` to np.intp because np.repeat enforces the
    # 'safe' casting rule on its `repeats` parameter, and on
    # platforms where np.intp is int32 (32-bit platforms) an int64
    # counts array would raise
    # "Cannot cast array data from dtype('int64') to dtype('int32')
    # according to the rule 'safe'".
    counts = offsets.data[1:] - offsets.data[:-1]
    parents_data = nplike.repeat(
        nplike.arange(nplike.shape_item_as_index(outlength), dtype=np.int64),
        nplike.astype(counts, np.intp),
    )
    parents = Index64(parents_data, nplike=nplike)
    assert (
        nextcarry.nplike is nplike
        and shifts.nplike is nplike
        and offsets.nplike is nplike
        and parents._nplike is nplike
        and starts.nplike is nplike
    )
    backend.maybe_kernel_error(
        kernels.awkward_NumpyArray_rearrange_shifted(
            backend,
            nextcarry.data,
            shifts.data,
            shifts.length,
            offsets.data,
            outlength,
            parents._data,
            starts.data,
        )
    )


cdef object _sort(
    backend, bint is_complex, out, data, length, offsets, offsets_length, ascending, stable
):
    if is_complex:
        return kernels.awkward_sort_complex(
            backend, out, data, length, offsets, offsets_length, ascending, stable
        )
    else:
        return kernels.awkward_sort(
            backend, out, data, length, offsets, offsets_length, ascending, stable
        )


cdef object _argsort(
    backend, bint is_complex, carry, data, length, offsets, offsets_length, ascending, stable
):
    if is_complex:
        return kernels.awkward_argsort_complex(
            backend, carry, data, length, offsets, offsets_length, ascending, stable
        )
    else:
        return kernels.awkward_argsort(
            backend, carry, data, length, offsets, offsets_length, ascending, stable
        )


cdef NumpyArray new_numpyarray(object data, object parameters, Backend backend):
    """NumpyArray(data, parameters=parameters, backend=backend)"""
    cdef int num
    if (
        type(data) is cnp.ndarray
        and backend is numpy_backend
        and cnp.PyArray_NDIM(<cnp.ndarray>data) != 0
        and (parameters is None or parameters.get("__array__") is None)
    ):
        num = cnp.PyArray_TYPE(<cnp.ndarray>data)
        # numbers and booleans; other dtypes have to be checked
        if num <= cnp.NPY_CDOUBLE and num != cnp.NPY_LONGDOUBLE:
            return trusted_numpyarray(data, parameters, backend)
    return NumpyArray(data, parameters=parameters, backend=backend)


cdef NumpyArray trusted_numpyarray(object data, object parameters, Backend backend):
    """The same for a buffer that has been the data of a NumpyArray."""
    cdef NumpyArray out = NumpyArray.__new__(NumpyArray)
    out._data = data
    out.real = type(data) is cnp.ndarray
    out._parameters = parameters
    out._backend = backend
    return out


cdef class NumpyArray(Content):
    """NumpyArray(data, *, parameters=None, backend=None)
--

    A NumpyArray describes 1-dimensional or rectilinear data using a NumPy
    `np.ndarray` (or the array type of the backend, if not NumPy).

    This class is aware of the rectilinear array's `shape` and `strides`, and
    allows for arbitrary `strides`, such as Fortran-ordered data. However, many
    operations require C-contiguous data, so derivatives of Fortran-ordered
    arrays may not be Fortran-ordered.

    Only a subset of `dtype` values are allowed, and only for your system's
    native endianness:

    * `bool`: boolean, like NumPy's `np.bool_` (considered distinct from integers)
    * `int8`: signed 8-bit
    * `uint8`: unsigned 8-bit
    * `int16`: signed 16-bit
    * `uint16`: unsigned 16-bit
    * `int32`: signed 32-bit
    * `uint32`: unsigned 32-bit
    * `int64`: signed 64-bit
    * `uint64`: unsigned 64-bit
    * `float16`: floating point 16-bit, if your system's NumPy supports it
    * `float32`: floating point 32-bit
    * `float64`: floating point 64-bit
    * `float128`: floating point 128-bit, if your system's NumPy supports it
    * `complex64`: floating complex numbers composed of 32-bit real/imag parts
    * `complex128`: floating complex numbers composed of 64-bit real/imag parts
    * `complex256`: floating complex numbers composed of 128-bit real/imag parts, if your system's NumPy supports it
    * `datetime64`: date/time, origin is midnight on January 1, 1970, in any units NumPy supports
    * `timedelta64`: time difference, in any units NumPy supports

    If the `shape` is one-dimensional, a NumpyArray corresponds to an Apache
    Arrow [Primitive array](https://arrow.apache.org/docs/format/Columnar.html#fixed-size-primitive-layout).

    To illustrate how the constructor arguments are interpreted, the following is a
    simplified implementation of `__init__`, `__len__`, and `__getitem__`::

        class NumpyArray(Content):
            def __init__(self, data):
                assert isinstance(data, numpy_like_array)
                assert data.dtype in allowed_dtypes
                self.data = data

            def __len__(self):
                return len(self.data)

            def __getitem__(self, where):
                result = self.data[where]
                if isinstance(result, numpy_like_array):
                    return NumpyArray(result)
                else:
                    return result
    """

    is_numpy = True
    is_leaf = True
    form_cls = NumpyForm
    _state_names = ("_data", "_backend", "_parameters")

    def __cinit__(self):
        self.flags = IS_NUMPY

    cdef Py_ssize_t leaf_ndim(self) except -1:
        # ndim is known even when a virtual buffer's shape needs materialization.
        if self.real:
            return cnp.PyArray_NDIM(<cnp.ndarray>self._data)
        else:
            return self._data.ndim

    cdef object leaf_dtype(self):
        return self._data.dtype

    cdef int set_state(self, dict state) except -1:
        self._data = state["_data"]
        self.real = type(self._data) is cnp.ndarray
        return Content.set_state(self, state)

    def __init__(self, data: ArrayLike, *, parameters=None, backend=None):
        if backend is None:
            backend = backend_of_obj(data, default=NumpyBackend.instance())

        self._data = backend.nplike.asarray(data)
        self.real = type(self._data) is cnp.ndarray

        # booleans and common numbers are allowed
        if not (
            self.real
            and cnp.PyArray_TYPE(<cnp.ndarray>self._data) <= cnp.NPY_DOUBLE
            and cnp.PyArray_ISNOTSWAPPED(<cnp.ndarray>self._data)
        ):
            dtype_to_primitive(self._data.dtype)

        # `ndim` rather than the shape: a virtual array's shape may be unknown
        if self.leaf_ndim() == 0:
            raise TypeError(
                f"{type(self).__name__} 'data' must be an array, not a scalar: {data!r}"
            )

        if parameters is not None and parameters.get("__array__") in ("char", "byte"):
            if (
                data.dtype != np.dtype(np.uint8)
                or len(ak._util.maybe_shape_of(data)) != 1
            ):
                raise ValueError(
                    "{} is a {}, so its 'data' must be 1-dimensional and uint8, not {}".format(
                        type(self).__name__, parameters["__array__"], repr(data)
                    )
                )

        self._init(parameters, backend)

    @property
    def data(self) -> ArrayLike:
        return self._data

    def copy(
        self,
        data=UNSET,
        *,
        parameters=UNSET,
        backend=UNSET,
    ):
        return NumpyArray(
            self._data if data is UNSET else data,
            parameters=self._parameters if parameters is UNSET else parameters,
            backend=self._backend if backend is UNSET else backend,
        )

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        return self.copy(
            data=copy.deepcopy(self._data, memo),
            parameters=copy.deepcopy(self._parameters, memo),
        )

    @classmethod
    def simplified(cls, data, *, parameters=None, backend=None):
        return cls(data, parameters=parameters, backend=backend)

    @property
    def shape(self) -> tuple[ShapeItem, ...]:
        return self._data.shape

    @property
    def inner_shape(self) -> tuple[ShapeItem, ...]:
        if hasattr(self._data, "inner_shape"):
            inner_shape = self._data.inner_shape
        else:
            inner_shape = self._data.shape[1:]
        return inner_shape

    @property
    def strides(self) -> tuple[ShapeItem, ...]:
        return self._backend.nplike.strides(self._data)

    @property
    def dtype(self) -> np.dtype:
        return self._data.dtype

    def _raw(self, nplike=None):
        return to_nplike(self.data, nplike, from_nplike=self._backend.nplike)

    def _form_with_key(self, getkey: Callable[[Content], str | None]) -> NumpyForm:
        return self.form_cls(
            ak.types.numpytype.dtype_to_primitive(self._data.dtype),
            self.inner_shape,
            parameters=self._parameters,
            form_key=getkey(self),
        )

    def _form_with_key_path(self, path: FormKeyPathT) -> NumpyForm:
        return self.form_cls(
            ak.types.numpytype.dtype_to_primitive(self._data.dtype),
            self.inner_shape,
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
        key = getkey(self, form, "data")
        container[key] = ak._util.native_to_byteorder(
            self._raw(backend.nplike), byteorder
        )

    def _to_typetracer(self, forget_length: bool) -> Self:
        backend = TypeTracerBackend.instance()
        data = self._raw(backend.nplike)
        return NumpyArray(
            data.forget_length() if forget_length else data,
            parameters=self._parameters,
            backend=backend,
        )

    def _touch_data(self, recursive: bool):
        if not self._backend.known_data:
            self._data.touch_data()

    def _touch_shape(self, recursive: bool):
        if not self._backend.known_data:
            self._data.touch_shape()

    cdef object length_(self):
        if self.real:
            return first_dimension(<cnp.ndarray>self._data)
        else:
            return self._data.shape[0]

    cdef object maybe_length(self):
        return self.length_() if self.real else ak._util.maybe_shape_of(self._data)[0]

    def __repr__(self):
        return self._repr("", "", "")

    def _repr(self, indent, pre, post):
        out = [indent, pre, "<NumpyArray dtype="]
        out.append(repr(str(self.dtype)))
        shape = ak._util.maybe_shape_of(self._data)
        if len(shape) == 1:
            out.append(" len=" + repr(str(shape[0])))
        else:
            out.append(" shape='({})'".format(", ".join(str(x) for x in shape)))

        extra = self._repr_extra(indent + "    ")

        arraystr_lines = self._backend.nplike.array_str(
            self._data, max_line_width=30
        ).split("\n")

        if len(extra) != 0 or len(arraystr_lines) > 1:
            arraystr_lines = self._backend.nplike.array_str(
                self._data, max_line_width=max(80 - len(indent) - 4, 40)
            ).split("\n")
            if len(arraystr_lines) > 5:
                arraystr_lines = [*arraystr_lines[:2], " ...", *arraystr_lines[-2:]]
            out.append(">")
            out.extend(extra)
            out.append("\n" + indent + "    ")
            out.append(("\n" + indent + "    ").join(arraystr_lines))
            out.append("\n" + indent + "</NumpyArray>")
        else:
            out.append(">")
            out.append(arraystr_lines[0])
            out.append("</NumpyArray>")

        out.append(post)
        return "".join(out)

    def to_RegularArray(self):
        shape = self._data.shape
        zeroslen = [1]
        for x in shape:
            zeroslen.append(zeroslen[-1] * x)

        cdef Content out = NumpyArray(
            self._backend.nplike.reshape(self._data, (-1,)),
            parameters=None,
            backend=self._backend,
        )
        for i in range(len(shape) - 1, 0, -1):
            out = RegularArray(out, shape[i], zeroslen[i], parameters=None)
        out._parameters = self._parameters
        return out

    def maybe_to_NumpyArray(self) -> Self:
        return self

    def __iter__(self):
        return iter(self._data)

    cpdef Content _getitem_nothing(self):
        tmp = self._data[0:0]
        return NumpyArray(
            self._backend.nplike.reshape(tmp, (0, *tmp.shape[2:])),
            parameters=None,
            backend=self._backend,
        )

    def _is_getitem_at_placeholder(self) -> bool:
        return isinstance(self._data, PlaceholderArray)

    def _is_getitem_at_virtual(self) -> bool:
        is_virtual = (
            isinstance(self._data, VirtualNDArray) and not self._data.is_materialized
        )
        return is_virtual

    cpdef object _getitem_at(self, object where):
        if not self._backend.known_data and len(self._data.shape) == 1:
            self._touch_data(recursive=False)
            return TypeTracerArray._new(self._data.dtype, shape=())

        try:
            out = self._data[where]
        except IndexError as err:
            raise ak._errors.index_error(self, where, str(err)) from err

        if type(out) is cnp.ndarray or (
            hasattr(out, "shape") and len(out.shape) != 0
        ):
            return NumpyArray(out, parameters=None, backend=self._backend)
        else:
            return out

    cpdef Content _getitem_range(self, object start, object stop):
        # if all lengths are known, we can check if the slice is a no-op (i.e. slicing the full array)
        if self._backend.known_data and (start == 0 and stop == self.length_()):
            return self

        try:
            out = self._data[start:stop]
        except IndexError as err:
            raise ak._errors.index_error(self, slice(start, stop), str(err)) from err

        return trusted_numpyarray(out, self._parameters, self._backend)

    def _getitem_field(
        self, where: str | SupportsIndex, only_fields: tuple[str, ...] = ()
    ) -> Content:
        raise ak._errors.index_error(self, where, "not an array of records")

    def _getitem_fields(
        self, where: list[str | SupportsIndex], only_fields: tuple[str, ...] = ()
    ) -> Content:
        if len(where) == 0:
            return self._getitem_range(0, 0)
        raise ak._errors.index_error(self, where, "not an array of records")

    def _carry(self, Index carry, allow_lazy: bool) -> Content:
        assert isinstance(carry, Index)
        try:
            nextdata = self._data[carry._data]
        except IndexError as err:
            raise ak._errors.index_error(self, carry._data, str(err)) from err
        return trusted_numpyarray(nextdata, self._parameters, self._backend)

    def _getitem_next_jagged(
        self, Index slicestarts, Index slicestops, slicecontent: Content, tail
    ) -> Content:
        if self._data.ndim == 1:
            raise ak._errors.index_error(
                self,
                ListArray(
                    slicestarts, slicestops, slicecontent, parameters=None
                ),
                "too many jagged slice dimensions for array",
            )
        else:
            next = self.to_RegularArray()
            return next._getitem_next_jagged(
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

        # Pass the raw buffers of any Index in the tail, not the Index itself:
        # indexing with an Index goes through __array_interface__ (see #2749).
        rawtail = tuple(x.data if isinstance(x, Index) else x for x in tail)

        if is_integer_like(head):
            where = (slice(None), head, *rawtail)

            try:
                out = self._data[where]
            except IndexError as err:
                raise ak._errors.index_error(self, (head, *tail), str(err)) from err

            if hasattr(out, "shape") and len(out.shape) != 0:
                return NumpyArray(out, parameters=None, backend=self._backend)
            else:
                return out

        elif isinstance(head, slice) or head is np.newaxis or head is Ellipsis:
            where = (slice(None), head, *rawtail)
            try:
                out = self._data[where]
            except IndexError as err:
                raise ak._errors.index_error(self, (head, *tail), str(err)) from err

            return NumpyArray(out, parameters=self._parameters, backend=self._backend)

        elif isinstance(head, str):
            return self._getitem_next_field(head, tail, advanced)

        elif isinstance(head, list):
            return self._getitem_next_fields(head, tail, advanced)

        elif isinstance(head, Index64):
            if advanced is None:
                where = (slice(None), head.data, *rawtail)
            else:
                where = (
                    self._backend.nplike.asarray(advanced._data),
                    head.data,
                    *rawtail,
                )

            try:
                out = self._data[where]
            except IndexError as err:
                raise ak._errors.index_error(self, (head, *tail), str(err)) from err

            return NumpyArray(out, parameters=self._parameters, backend=self._backend)

        elif isinstance(head, ListOffsetArray):
            where = (slice(None), head, *rawtail)
            try:
                out = self._data[where]
            except IndexError as err:
                raise ak._errors.index_error(self, (head, *tail), str(err)) from err

            return NumpyArray(out, parameters=self._parameters, backend=self._backend)

        elif isinstance(head, IndexedOptionArray):
            next = self.to_RegularArray()
            return next._getitem_next_missing(head, tail, advanced)

        else:
            raise AssertionError(repr(head))

    def _offsets_and_flattened(self, axis: int, depth: int) -> tuple[Index, Content]:
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            raise AxisError("axis=0 not allowed for flatten")

        elif len(self.shape) != 1:
            return self.to_RegularArray()._offsets_and_flattened(axis, depth)

        else:
            raise AxisError(f"axis={axis} exceeds the depth of this array ({depth})")

    def _mergemany(self, others: Sequence[Content]) -> Content:
        if len(others) == 0:
            return self

        if len(self.shape) > 1:
            return self.to_RegularArray()._mergemany(others)

        head, tail = self._merging_strategy(others)

        contiguous_arrays = []

        parameters = self._parameters
        for array in head:
            if isinstance(array, EmptyArray):
                continue

            parameters = parameters_intersect(parameters, array._parameters)
            if isinstance(array, NumpyArray):
                contiguous_arrays.append(array.data)
            else:
                raise AssertionError(
                    "cannot merge "
                    + type(self).__name__
                    + " with "
                    + type(array).__name__
                )

        contiguous_arrays = self._backend.nplike.concat(contiguous_arrays)

        next = NumpyArray(
            contiguous_arrays, parameters=parameters, backend=self._backend
        )

        if len(tail) == 0:
            return next

        reversed = tail[0]._reverse_merge(next)
        if len(tail) == 1:
            return reversed
        else:
            return reversed._mergemany(tail[1:])

    def _fill_none(self, value: Content) -> Content:
        return self

    def _local_index(self, axis, depth):
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            return self._local_index_axis0()
        elif len(self.shape) <= 1:
            raise AxisError(f"axis={axis} exceeds the depth of this array ({depth})")
        else:
            return self.to_RegularArray()._local_index(axis, depth)

    def to_contiguous(self) -> Self:
        if self.is_contiguous:
            return self
        else:
            return NumpyArray(
                self._backend.nplike.ascontiguousarray(self._data),
                parameters=self._parameters,
                backend=self._backend,
            )

    @property
    def is_contiguous(self) -> bool:
        return self._backend.nplike.is_c_contiguous(self._data)

    def _float16_as_float32(self):
        # The kernels have no half-precision versions. float32 holds every
        # float16 value, so they are given float32 data.
        return self._numbers_to_type("float32", False)

    def _sorting_kernel_dtype(self):
        # The sorting and unique kernels are given date-times and time
        # differences as int64 and complex numbers as pairs of real numbers.
        if self.dtype.kind == "c":
            return np.finfo(self.dtype).dtype
        elif self.dtype.kind.upper() == "M":
            return np.dtype(np.int64)
        else:
            return self.dtype

    def _subranges_equal(self, starts, stops, length, sorted=True):
        if not self.is_contiguous:
            return self.to_contiguous()._subranges_equal(starts, stops, length, sorted)
        elif self.dtype == np.float16:
            return self._float16_as_float32()._subranges_equal(
                starts, stops, length, sorted
            )

        is_equal = self._backend.nplike.zeros(1, dtype=np.bool_)

        assert (
            starts.nplike is self._backend.nplike
            and stops.nplike is self._backend.nplike
        )
        if self.dtype == np.bool_:
            self._backend.maybe_kernel_error(
                kernels.awkward_NumpyArray_subrange_equal_bool(
                    self._backend,
                    self._data,
                    starts.data,
                    stops.data,
                    starts.length,
                    is_equal,
                )
            )
        else:
            self._backend.maybe_kernel_error(
                kernels.awkward_NumpyArray_subrange_equal(
                    self._backend,
                    self._data,
                    starts.data,
                    stops.data,
                    starts.length,
                    is_equal,
                )
            )

        return True if is_equal[0] == 1 else False

    def _as_unique_strings(self, offsets):
        cdef Index outoffsets
        cdef Index outlength
        cdef Index nextoffsets
        offsets = Index64(offsets.data, nplike=offsets.nplike)
        outoffsets = Index64.empty(offsets.length, nplike=self._backend.nplike)
        out = self._backend.nplike.empty(self.shape[0], dtype=self.dtype)

        assert (
            offsets.nplike is self._backend.nplike
            and outoffsets._nplike is self._backend.nplike
        )
        self._backend.maybe_kernel_error(
            kernels.awkward_NumpyArray_sort_asstrings_uint8(
                self._backend,
                out,
                self._data,
                offsets.data,
                offsets.length,
                outoffsets._data,
                True,
                False,
            )
        )

        outlength = Index64.empty(1, self._backend.nplike)
        nextoffsets = Index64.empty(offsets.length, self._backend.nplike)
        assert (
            outoffsets._nplike is self._backend.nplike
            and nextoffsets._nplike is self._backend.nplike
            and outlength._nplike is self._backend.nplike
        )
        self._backend.maybe_kernel_error(
            kernels.awkward_NumpyArray_unique_strings(
                self._backend,
                out,
                outoffsets._data,
                offsets.length,
                nextoffsets._data,
                outlength._data,
            )
        )
        out2 = NumpyArray(out, parameters=self._parameters, backend=self._backend)

        return out2, nextoffsets[: outlength[0]]

    def _numbers_to_type(self, name, including_unknown):
        if (
            self.parameter("__array__") == "char"
            or self.parameter("__array__") == "byte"
        ):
            return self
        else:
            dtype = primitive_to_dtype(name)
            return NumpyArray(
                self._backend.nplike.asarray(self._data, dtype=dtype),
                parameters=self._parameters,
                backend=self._backend,
            )

    def _is_unique(self, negaxis, starts, offsets, outlength):
        if self.length_() is not unknown_length and self.length_() == 0:
            return True
        elif len(self.shape) != 1:
            return self.to_RegularArray()._is_unique(
                negaxis,
                starts,
                offsets,
                outlength,
            )
        elif not self.is_contiguous:
            return self.to_contiguous()._is_unique(
                negaxis,
                starts,
                offsets,
                outlength,
            )
        else:
            out = self._unique(negaxis, starts, offsets, outlength)
            if isinstance(out, ListOffsetArray):
                # Without known data (typetracer), uniqueness cannot be determined.
                if not self._backend.known_data:
                    return False
                # The content buffer retains its original allocation after
                # compaction; only the final offset counts the kept values.
                return bool(out.offsets[-1] == offsets[-1] - offsets[0])
            else:
                return out.length is not unknown_length and out.length == self.length_()

    def _unique(self, negaxis, starts, offsets, outlength):
        cdef Index offsets_local
        cdef Index nextlength
        cdef Index compact_offsets
        cdef Index nextoffsets
        cdef Index outoffsets
        if self.shape[0] is not unknown_length and self.shape[0] == 0:
            return self

        elif len(self.shape) == 0:
            return self

        elif self.dtype == np.float16:
            out = self._float16_as_float32()._unique(
                negaxis, starts, offsets, outlength
            )
            return out._numbers_to_type("float16", False)

        elif self.dtype.kind == "c" and negaxis is None:
            # unique_values sorts them, so they need no sorting kernel first
            return NumpyArray(
                self._backend.nplike.unique_values(self.to_contiguous()._data),
                parameters=None,
                backend=self._backend,
            )

        elif negaxis is None:
            contiguous_self = self.to_contiguous()

            offsets_local = Index64.zeros(2, self._backend.nplike)
            offsets_local[1] = self._data.size
            dtype = self._sorting_kernel_dtype()
            out = self._backend.nplike.empty(self._data.size, dtype=dtype)
            assert offsets_local._nplike is self._backend.nplike
            self._backend.maybe_kernel_error(
                kernels.awkward_sort(
                    self._backend,
                    out,
                    contiguous_self._data,
                    offsets_local[1],
                    offsets_local._data,
                    2,
                    True,
                    False,
                )
            )
            nextlength = Index64.empty(1, self._backend.nplike)
            assert nextlength._nplike is self._backend.nplike
            out = self._backend.nplike.unique_values(out)
            nextlength[0] = out.size

            return NumpyArray(
                self._backend.nplike.asarray(out[: nextlength[0]], dtype=self.dtype),
                parameters=None,
                backend=self._backend,
            )

        # axis is not None
        elif len(self.shape) != 1:
            return self.to_RegularArray()._unique(
                negaxis,
                starts,
                offsets,
                outlength,
            )
        elif not self.is_contiguous:
            return self.to_contiguous()._unique(
                negaxis,
                starts,
                offsets,
                outlength,
            )
        else:
            # The incoming `offsets` is the per-bin offsets-rep of length
            # outlength + 1, possibly with empty bins represented as
            # consecutive equal values (e.g. [0, 3, 3, 5, 6, 10, 10]).
            # `awkward_unique_ranges` and `awkward_unique_offsets` are still
            # parents-era kernels that expect a *compact* offsets array (one
            # entry per non-empty bin). Compact the offsets here, run the
            # unchanged kernels on the compact form, then let
            # `awkward_unique_offsets` re-expand to
            # the full outlength+1 outoffsets using `starts`.
            nplike = self._backend.nplike
            keep = nplike.empty(offsets.length, dtype=np.bool_)
            keep[0] = True
            keep[1:] = offsets.data[1:] != offsets.data[:-1]
            compact_data = offsets.data[keep]
            compact_offsets = Index64(compact_data, nplike=nplike)
            compact_offsets_length = compact_offsets.length_()

            out = nplike.empty(self.length_(), dtype=self.dtype)
            dtype = self._sorting_kernel_dtype()
            is_complex = self.dtype.kind == "c"
            assert compact_offsets._nplike is self._backend.nplike
            self._backend.maybe_kernel_error(
                _sort(
                    self._backend,
                    is_complex,
                    out.view(dtype),
                    self._data.view(dtype),
                    self.shape[0],
                    compact_offsets._data,
                    compact_offsets_length,
                    True,
                    False,
                )
            )

            nextoffsets = Index64.empty(
                compact_offsets_length, self._backend.nplike
            )
            assert (
                compact_offsets._nplike is self._backend.nplike
                and nextoffsets._nplike is self._backend.nplike
            )
            ranges = out.view(dtype)
            if out.dtype == np.bool_:
                error = kernels.awkward_unique_ranges_bool(
                    self._backend,
                    ranges,
                    compact_offsets._data,
                    compact_offsets_length,
                    nextoffsets._data,
                )
            elif is_complex:
                error = kernels.awkward_unique_ranges_complex(
                    self._backend,
                    ranges,
                    compact_offsets._data,
                    compact_offsets_length,
                    nextoffsets._data,
                )
            else:
                error = kernels.awkward_unique_ranges(
                    self._backend,
                    ranges,
                    compact_offsets._data,
                    compact_offsets_length,
                    nextoffsets._data,
                )
            self._backend.maybe_kernel_error(error)

            outoffsets = Index64.empty(starts.length + 1, self._backend.nplike)
            assert (
                outoffsets._nplike is self._backend.nplike
                and nextoffsets._nplike is self._backend.nplike
                and starts.nplike is self._backend.nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_unique_offsets(
                    self._backend,
                    outoffsets._data,
                    nextoffsets.length_(),
                    nextoffsets._data,
                    starts.data,
                    starts.length,
                )
            )

            return ListOffsetArray(
                outoffsets, NumpyArray(out), parameters=self._parameters
            )

    def _argsort_next(
        self, negaxis, starts, shifts, offsets, outlength, ascending, stable
    ):
        cdef Index nextcarry
        if len(self.shape) != 1:
            return self.to_RegularArray()._argsort_next(
                negaxis, starts, shifts, offsets, outlength, ascending, stable
            )
        elif not self.is_contiguous:
            return self.to_contiguous()._argsort_next(
                negaxis, starts, shifts, offsets, outlength, ascending, stable
            )
        elif self.dtype == np.float16:
            return self._float16_as_float32()._argsort_next(
                negaxis, starts, shifts, offsets, outlength, ascending, stable
            )
        else:
            offsets_length = offsets.length

            dtype = self._sorting_kernel_dtype()
            nextcarry = Index64.empty(self.length_(), self._backend.nplike)
            assert (
                nextcarry._nplike is self._backend.nplike
                and offsets.nplike is self._backend.nplike
            )
            self._backend.maybe_kernel_error(
                _argsort(
                    self._backend,
                    self.dtype.kind == "c",
                    nextcarry._data,
                    self._data.view(dtype),
                    self.length_(),
                    offsets.data,
                    offsets_length,
                    ascending,
                    stable,
                )
            )

            if shifts is not None:
                _argsort_rearrange_shifted(
                    self._backend, nextcarry, shifts, offsets, outlength, starts
                )
            out = NumpyArray(nextcarry._data, parameters=None, backend=self._backend)
            return out

    def _sort_next(self, negaxis, starts, offsets, outlength, ascending, stable):
        if len(self.shape) != 1:
            return self.to_RegularArray()._sort_next(
                negaxis, starts, offsets, outlength, ascending, stable
            )
        elif not self.is_contiguous:
            return self.to_contiguous()._sort_next(
                negaxis, starts, offsets, outlength, ascending, stable
            )
        elif self.dtype == np.float16:
            out = self._float16_as_float32()._sort_next(
                negaxis, starts, offsets, outlength, ascending, stable
            )
            return out._numbers_to_type("float16", False)

        else:
            offsets_length = offsets.length

            dtype = self._sorting_kernel_dtype()
            out = self._backend.nplike.empty(self.length_(), dtype=self.dtype)
            assert offsets.nplike is self._backend.nplike
            self._backend.maybe_kernel_error(
                _sort(
                    self._backend,
                    self.dtype.kind == "c",
                    out.view(dtype),
                    self._data.view(dtype),
                    self.shape[0],
                    offsets.data,
                    offsets_length,
                    ascending,
                    stable,
                )
            )
            return NumpyArray(
                out,
                parameters=None,
                backend=self._backend,
            )

    def _combinations(self, n, replacement, recordlookup, parameters, axis, depth):
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 == depth:
            return self._combinations_axis0(n, replacement, recordlookup, parameters)
        elif len(self.shape) <= 1:
            raise AxisError(f"axis={axis} exceeds the depth of this array ({depth})")
        else:
            return self.to_RegularArray()._combinations(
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
        cdef Index outmask
        if self._data.ndim > 1:
            return self.to_RegularArray()._reduce_next(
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
        elif not self.is_contiguous:
            return self.to_contiguous()._reduce_next(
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

        # Yes, we've just tested these, but we need to be explicit that they are invariants
        assert self.is_contiguous
        assert self._data.ndim == 1

        # No more `parents_to_offsets_aligned` round-trip — `offsets` is the
        # bin descriptor we receive directly.

        if self.dtype == np.float16:
            out = reducer.apply(
                self._float16_as_float32(), offsets, starts, shifts, outlength
            )
            # a reducer that returns the type of its input returns float16
            if out.dtype == np.float32:
                out = out._numbers_to_type("float16", False)
        else:
            out = reducer.apply(self, offsets, starts, shifts, outlength)

        if mask:
            outmask = Index8.empty(outlength, self._backend.nplike)
            assert (
                outmask._nplike is self._backend.nplike
                and offsets.nplike is self._backend.nplike
            )
            self._backend.maybe_kernel_error(
                kernels.awkward_NumpyArray_reduce_mask_ByteMaskedArray_64(
                    self._backend,
                    outmask._data,
                    offsets.data,
                    outlength,
                )
            )
            out = ByteMaskedArray(outmask, out, False, parameters=None)
        if keepdims:
            out = RegularArray(out, 1, self.length_(), parameters=None)

        return out

    def _validity_error(self, path):
        if len(self.shape) == 0:
            return f"at {path} ({type(self)!r}): shape is zero-dimensional"
        for i, dim in enumerate(self.shape):
            if dim is not unknown_length and dim < 0:
                return f"at {path} ({type(self)!r}): shape[{i}] < 0"
        for i, stride in enumerate(self.strides):
            if stride is not unknown_length and stride % self.dtype.itemsize != 0:
                return f"at {path} ({type(self)!r}): strides[{i}] % itemsize != 0"
        return ""

    def _pad_none(self, target, axis, depth, clip):
        if len(self.shape) == 0:
            raise ValueError("cannot apply ak.pad_none to a scalar")
        elif len(self.shape) > 1:
            return self.to_RegularArray()._pad_none(target, axis, depth, clip)
        elif not self.is_contiguous:
            return self.to_contiguous()._pad_none(target, axis, depth, clip)
        posaxis = maybe_posaxis(self, axis, depth)
        if posaxis is not None and posaxis + 1 != depth:
            raise AxisError(f"axis={axis} exceeds the depth of this array ({depth})")
        if not clip:
            if self.length_() is unknown_length or target < self.length_():
                return self
            else:
                return self._pad_none(target, axis, depth, clip=True)
        else:
            return self._pad_none_axis0(target, clip=True)

    def _nbytes_part(self):
        return self.data.nbytes

    def _to_arrow(
        self,
        pyarrow: Any,
        mask_node: Content | None,
        validbytes: Content | None,
        length: int,
        options: ToArrowOptions,
    ):
        if self._data.ndim != 1:
            return self.to_RegularArray()._to_arrow(
                pyarrow, mask_node, validbytes, length, options
            )
        (nparray,) = maybe_materialize(self._raw(numpy))

        if nparray.dtype.kind in "mM":
            unit, count = np.datetime_data(nparray.dtype)
            if count != 1:
                # Arrow units have no multiplier (e.g. "2us"): convert to
                # the base unit, which keeps the values. NumPy < 2.5 wraps
                # values that overflow in the conversion, so check them here.
                base = np.dtype(f"{nparray.dtype.kind}8[{unit}]")
                ints = nparray.view(np.int64)
                limit = np.iinfo(np.int64).max // count
                nat = np.iinfo(np.int64).min
                if ((ints > limit) | ((ints < -limit) & (ints != nat))).any():
                    raise OverflowError(
                        f"cannot convert {nparray.dtype} to {base} for Arrow: "
                        "values do not fit in int64"
                    )
                nparray = nparray.astype(base)

        if nparray.dtype.type is np.longdouble and nparray.dtype == np.float64:
            # long double is the same as double on this platform
            nparray = nparray.view(np.float64)

        if (
            np.issubdtype(nparray.dtype, np.datetime64)
            and nparray.dtype.name == "datetime64[D]"
        ):
            nparray = nparray.astype("timedelta64[D]").astype(np.int32)
            storage_type = pyarrow.date32()
        else:
            try:
                storage_type = pyarrow.from_numpy_dtype(nparray.dtype)
            except pyarrow.ArrowNotImplementedError:
                raise TypeError(
                    f"Arrow has no type for {nparray.dtype.name} values. Convert "
                    "them with ak.values_astype before converting the array to "
                    "Arrow"
                ) from None

        if issubclass(nparray.dtype.type, (bool, np.bool_)):
            nparray = numpy.packbits(nparray, bitorder="little")

        return pyarrow.Array.from_buffers(
            ak._connect.pyarrow.to_awkwardarrow_type(
                storage_type,
                options["extensionarray"],
                options["record_is_scalar"],
                mask_node,
                self,
            ),
            length,
            [
                ak._connect.pyarrow.to_validbits(validbytes),
                ak._connect.pyarrow.to_length(nparray, length),
            ],
            null_count=ak._connect.pyarrow.to_null_count(
                validbytes, options["count_nulls"]
            ),
        )

    def _to_backend_array(self, allow_missing, backend):
        return to_nplike(
            *maybe_materialize(self.data),
            backend.nplike,
            from_nplike=self._backend.nplike,
        )

    def _remove_structure(
        self, Backend backend, options: RemoveStructureOptions
    ) -> list[Content]:
        if options["keepdims"]:
            shape = (1,) * (self._data.ndim - 1) + (-1,)
        else:
            shape = (-1,)
        return [
            NumpyArray(
                backend.nplike.reshape(self._raw(backend.nplike), shape),
                backend=backend,
            )
        ]

    def _recursively_apply(
        self,
        action: ImplementsApplyAction,
        int depth,
        depth_context: Mapping[str, Any] | None,
        lateral_context: Mapping[str, Any] | None,
        options: ApplyActionOptions,
    ) -> Content | None:
        if self.leaf_ndim() != 1 and options["numpy_to_regular"]:
            return self.to_RegularArray()._recursively_apply(
                action, depth, depth_context, lateral_context, options
            )

        if options["return_array"]:

            def continuation():
                if options["keep_parameters"]:
                    return self
                else:
                    return trusted_numpyarray(self._data, None, self._backend)

        else:

            def continuation():
                pass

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
        return self.to_contiguous().to_RegularArray()

    def _to_list(self, behavior, json_conversions):
        if not self._backend.known_data:
            raise TypeError("cannot convert typetracer arrays to Python lists")

        if self.parameter("__array__") == "byte":
            convert_bytes = (
                None if json_conversions is None else json_conversions["convert_bytes"]
            )
            if convert_bytes is None:
                return ak._util.tobytes(self._data)
            else:
                return convert_bytes(ak._util.tobytes(self._data))

        elif self.parameter("__array__") == "char":
            return ak._util.tobytes(self._data).decode(errors="surrogateescape")

        out = self._to_list_custom(behavior, json_conversions)
        if out is not None:
            return out

        if json_conversions is not None:
            complex_real_string = json_conversions["complex_real_string"]
            complex_imag_string = json_conversions["complex_imag_string"]
            if complex_real_string is not None:
                if issubclass(self.dtype.type, np.complexfloating):
                    return RecordArray(
                        [
                            NumpyArray(
                                self._data.real, backend=self._backend
                            ),
                            NumpyArray(
                                self._data.imag, backend=self._backend
                            ),
                        ],
                        [complex_real_string, complex_imag_string],
                        self.length_(),
                        parameters=self._parameters,
                        backend=self._backend,
                    )._to_list(behavior, json_conversions)

        data = self._data
        if json_conversions is not None and data.dtype.type is np.longdouble:
            # The json module writes Python floats, which are doubles, so a long
            # double is written as the nearest double. A finite long double
            # beyond the range of double would become infinite: raise instead.
            (data,) = maybe_materialize(data)
            with np.errstate(over="ignore"):
                converted = data.astype(np.float64)
            overflow = (abs(converted) == np.inf) & (abs(data) != np.inf)
            if numpy.any(overflow):
                raise ValueError(
                    f"cannot convert {data[overflow][0]} to JSON: Python writes "
                    "JSON numbers as doubles, and this long double is beyond "
                    "their range"
                )
            data = converted
        out = data.tolist()

        if json_conversions is not None:
            nan_string = json_conversions["nan_string"]
            if nan_string is not None:
                is_nan = self._backend.nplike.isnan(data)
                for i in self._backend.nplike.nonzero(is_nan)[0]:
                    out[i] = nan_string

            posinf_string = json_conversions["posinf_string"]
            if posinf_string is not None:
                for i in self._backend.nplike.nonzero(data == np.inf)[0]:
                    out[i] = posinf_string

            neginf_string = json_conversions["neginf_string"]
            if neginf_string is not None:
                for i in self._backend.nplike.nonzero(data == -np.inf)[0]:
                    out[i] = neginf_string

        return out

    def _to_backend(self, Backend backend) -> Self:
        return NumpyArray(
            self._raw(backend.nplike),
            parameters=self._parameters,
            backend=backend,
        )

    def _materialize(self, type_) -> Self:
        (out,) = maybe_materialize(self._data, type_=type_)
        return NumpyArray(out, parameters=self._parameters, backend=self._backend)

    @property
    def _is_all_materialized(self) -> bool:
        buffer = self._data
        if isinstance(buffer, VirtualNDArray):
            return buffer.is_materialized
        return True

    @property
    def _is_any_materialized(self) -> bool:
        buffer = self._data
        if isinstance(buffer, VirtualNDArray):
            return buffer.is_materialized
        return True

    def _is_equal_to(
        self, other: Self, index_dtype: bool, numpyarray: bool, all_parameters: bool
    ) -> bool:
        return self._is_equal_to_generic(other, all_parameters) and (
            not numpyarray
            # dtypes agree
            or (
                self.dtype == other.dtype
                # Contents agree
                and (
                    not self._backend.known_data
                    or self._backend.nplike.array_equal(self.data, other.data)
                )
                # Shapes agree
                and all(
                    x is unknown_length or y is unknown_length or x == y
                    for x, y in zip(self.shape, other.shape, strict=True)
                )
            )
        )


allow_patching(NumpyArray)
