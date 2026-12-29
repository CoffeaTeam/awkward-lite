# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

from awkward._cpp cimport kernels
from awkward._extension_types cimport allow_patching
from awkward.contents.numpyarray cimport NumpyArray, new_numpyarray
from awkward.index cimport Index

import copyreg

import awkward as ak
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.shape import ShapeItem
from awkward._typing import Any as AnyType

np = NumpyMetadata.instance()
numpy = Numpy.instance()

DTypeLike = AnyType


cdef class Reducer:
    name = None

    @property
    def needs_position(self) -> bool:
        """Does the output correspond to array positions?"""
        raise NotImplementedError(f"{type(self).__name__} has no 'needs_position'")

    @property
    def preferred_dtype(self) -> DTypeLike:
        raise NotImplementedError(f"{type(self).__name__} has no 'preferred_dtype'")

    @classmethod
    def highlevel_function(cls):
        return getattr(ak.operations, cls.name)

    def __reduce__(self):
        return copyreg.__newobj__, (type(self),), getattr(self, "__dict__", None) or None

    def axis_none_reducer(self) -> Reducer | None:
        """A specialized version for axis=None reductions, or None if there is none."""
        return None

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        raise NotImplementedError


cdef bint use32 = np.intp is np.int32


cdef class KernelReducer(Reducer):
    cdef object length_for_kernel(self, object dtype, object length):
        # Complex types are implemented as double-wide arrays
        return 2 * length if dtype.kind == "c" else length

    cdef object dtype_for_kernel(self, object dtype):
        kind = dtype.kind
        if kind == "M" or kind == "m":
            return np.dtype(np.int64)
        elif kind != "c":
            return dtype
        elif dtype == np.complex128:
            return np.dtype(np.float64)
        elif dtype == np.complex64:
            return np.dtype(np.float32)
        else:
            # long double complex numbers are pairs of long doubles
            return np.dtype(np.longdouble)

    cdef object promote_integer_rank(self, object dtype):
        if dtype.itemsize <= 4 and dtype.isnative:
            if dtype.kind == "b" or dtype.kind == "i":
                return np.int32 if use32 else np.int64
            elif dtype.kind == "u":
                return np.uint32 if use32 else np.uint64
        return dtype


def apply_positional_corrections(
    NumpyArray reduced,
    Index offsets,
    Index starts,
    Index shifts,
):
    if shifts is None:
        assert (
            offsets._nplike is reduced._backend.nplike
            and starts._nplike is reduced._backend.nplike
        )
        reduced._backend.maybe_kernel_error(
            kernels.awkward_NumpyArray_reduce_adjust_starts_64(
                reduced._backend,
                reduced._data,
                reduced.length,
                offsets._data,
                starts._data,
            )
        )
    else:
        assert (
            offsets._nplike is reduced._backend.nplike
            and starts._nplike is reduced._backend.nplike
            and shifts._nplike is reduced._backend.nplike
        )
        reduced._backend.maybe_kernel_error(
            kernels.awkward_NumpyArray_reduce_adjust_starts_shifts_64(
                reduced._backend,
                reduced._data,
                reduced.length,
                offsets._data,
                starts._data,
                shifts._data,
            )
        )


cdef class ArgMin(KernelReducer):
    name = "argmin"
    preferred_dtype = np.int64
    needs_position = True

    cdef object dtype_for_kernel(self, object dtype):
        if dtype == np.bool_:
            return np.dtype(np.int8)
        else:
            return KernelReducer.dtype_for_kernel(self, dtype)

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        kernel_array_data = array._data.view(self.dtype_for_kernel(array.dtype))
        result = array._backend.nplike.empty(outlength, dtype=np.int64)
        if array.dtype.kind == "c":
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_argmin_complex(
                    array._backend,
                    result,
                    kernel_array_data,
                    offsets._data,
                    outlength,
                )
            )
        else:
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_argmin(
                    array._backend,
                    result,
                    kernel_array_data,
                    offsets._data,
                    starts._data,
                    outlength,
                )
            )
        result_array = new_numpyarray(result, None, array._backend)
        apply_positional_corrections(result_array, offsets, starts, shifts)
        return result_array


cdef class ArgMax(KernelReducer):
    name = "argmax"
    preferred_dtype = np.int64
    needs_position = True

    cdef object dtype_for_kernel(self, object dtype):
        if dtype == np.bool_:
            return np.dtype(np.int8)
        else:
            return KernelReducer.dtype_for_kernel(self, dtype)

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        kernel_array_data = array._data.view(self.dtype_for_kernel(array.dtype))
        result = array._backend.nplike.empty(outlength, dtype=np.int64)
        if array.dtype.kind == "c":
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_argmax_complex(
                    array._backend,
                    result,
                    kernel_array_data,
                    offsets._data,
                    outlength,
                )
            )
        else:
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_argmax(
                    array._backend,
                    result,
                    kernel_array_data,
                    offsets._data,
                    starts._data,
                    outlength,
                )
            )
        result_array = new_numpyarray(result, None, array._backend)
        apply_positional_corrections(result_array, offsets, starts, shifts)
        return result_array


cdef class Count(KernelReducer):
    name = "count"
    preferred_dtype = np.int64
    needs_position = False

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        result = array._backend.nplike.empty(outlength, dtype=np.int64)
        assert offsets._nplike is array._backend.nplike
        array._backend.maybe_kernel_error(
            kernels.awkward_reduce_count_64(
                array._backend,
                result,
                offsets._data,
                outlength,
            )
        )
        return new_numpyarray(result, None, array._backend)


cdef class CountNonzero(KernelReducer):
    name = "count_nonzero"
    preferred_dtype = np.int64
    needs_position = False

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        kernel_array_data = array._data.view(self.dtype_for_kernel(array.dtype))

        result = array._backend.nplike.empty(outlength, dtype=np.int64)
        if np.issubdtype(array.dtype, np.complexfloating):
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_countnonzero_complex(
                    array._backend,
                    result,
                    kernel_array_data,
                    offsets._data,
                    outlength,
                )
            )
        else:
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_countnonzero(
                    array._backend,
                    result,
                    kernel_array_data,
                    offsets._data,
                    outlength,
                )
            )
        return new_numpyarray(result, None, array._backend)


cdef class Sum(KernelReducer):
    name = "sum"
    preferred_dtype = np.float64
    needs_position = False

    def axis_none_reducer(self) -> AxisNoneSum:
        return AxisNoneSum()

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        if array.dtype.kind == "M":
            raise ValueError(f"cannot compute the sum (ak.sum) of {array.dtype!r}")

        if array.dtype == np.bool_:
            result = array._backend.nplike.empty(
                self.length_for_kernel(array.dtype, outlength),
                dtype=self.promote_integer_rank(np.dtype(np.bool_)),
            )
            if result.dtype in (np.int64, np.uint64):
                assert offsets._nplike is array._backend.nplike
                array._backend.maybe_kernel_error(
                    kernels.awkward_reduce_sum_int64_bool_64(
                        array._backend,
                        result,
                        array._data,
                        offsets._data,
                        outlength,
                    )
                )
            elif result.dtype in (np.int32, np.uint32):
                assert offsets._nplike is array._backend.nplike
                array._backend.maybe_kernel_error(
                    kernels.awkward_reduce_sum_int32_bool_64(
                        array._backend,
                        result,
                        array._data,
                        offsets._data,
                        outlength,
                    )
                )
            else:
                raise NotImplementedError
            return new_numpyarray(result, None, array._backend)
        else:
            kernel_array_data = array._data.view(self.dtype_for_kernel(array.dtype))
            result = array._backend.nplike.empty(
                self.length_for_kernel(array.dtype, outlength),
                dtype=self.promote_integer_rank(kernel_array_data.dtype),
            )
            if array.dtype.kind == "c":
                assert offsets._nplike is array._backend.nplike
                array._backend.maybe_kernel_error(
                    kernels.awkward_reduce_sum_complex(
                        array._backend,
                        result,
                        kernel_array_data,
                        offsets._data,
                        outlength,
                    )
                )
            else:
                assert offsets._nplike is array._backend.nplike
                array._backend.maybe_kernel_error(
                    kernels.awkward_reduce_sum(
                        array._backend,
                        result,
                        kernel_array_data,
                        offsets._data,
                        outlength,
                    )
                )

            return NumpyArray(
                result.view(self.promote_integer_rank(array.dtype)),
                backend=array._backend,
            )


cdef class AxisNoneSum(Sum):
    def apply(
        self,
        NumpyArray array,
        Index _offsets,
        Index _starts,
        Index _shifts,
        _outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        if array.dtype.kind == "M":
            raise ValueError(f"cannot compute the sum (ak.sum) of {array.dtype!r}")

        nplike = array._backend.nplike
        reduce_fn = getattr(nplike, self.name)
        result_scalar = reduce_fn(array._data, axis=None)
        result_array = nplike.reshape(nplike.asarray(result_scalar), (1,))

        return new_numpyarray(result_array, None, array._backend)


cdef class Prod(KernelReducer):
    name = "prod"
    preferred_dtype = np.float64
    needs_position = False

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        if array.dtype.kind.upper() == "M":
            raise ValueError(f"cannot compute the product (ak.prod) of {array.dtype!r}")

        if array.dtype == np.bool_:
            result = array._backend.nplike.empty(
                outlength,
                dtype=np.bool_,
            )
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_prod_bool(
                    array._backend,
                    result,
                    array._data,
                    offsets._data,
                    outlength,
                )
            )
            return NumpyArray(
                array._backend.nplike.astype(
                    result, dtype=self.promote_integer_rank(array.dtype)
                ),
                backend=array._backend,
            )
        else:
            kernel_array_data = array._data.view(self.dtype_for_kernel(array.dtype))
            result = array._backend.nplike.empty(
                self.length_for_kernel(array.dtype, outlength),
                dtype=self.promote_integer_rank(kernel_array_data.dtype),
            )
            if array.dtype.kind == "c":
                assert offsets._nplike is array._backend.nplike
                array._backend.maybe_kernel_error(
                    kernels.awkward_reduce_prod_complex(
                        array._backend,
                        result,
                        kernel_array_data,
                        offsets._data,
                        outlength,
                    )
                )
            else:
                assert offsets._nplike is array._backend.nplike
                array._backend.maybe_kernel_error(
                    kernels.awkward_reduce_prod(
                        array._backend,
                        result,
                        kernel_array_data,
                        offsets._data,
                        outlength,
                    )
                )

            return NumpyArray(
                result.view(self.promote_integer_rank(array.dtype)),
                backend=array._backend,
            )


cdef class Any(KernelReducer):
    name = "any"
    preferred_dtype = np.bool_
    needs_position = False

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        kernel_array_data = array._data.view(self.dtype_for_kernel(array.dtype))
        result = array._backend.nplike.empty(outlength, dtype=np.bool_)

        if array.dtype.kind == "c":
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_sum_bool_complex(
                    array._backend,
                    result,
                    kernel_array_data,
                    offsets._data,
                    outlength,
                )
            )
        else:
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_sum_bool(
                    array._backend,
                    result,
                    kernel_array_data,
                    offsets._data,
                    outlength,
                )
            )
        return new_numpyarray(result, None, array._backend)


cdef class All(KernelReducer):
    name = "all"
    preferred_dtype = np.bool_
    needs_position = False

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        kernel_array_data = array._data.view(self.dtype_for_kernel(array.dtype))
        result = array._backend.nplike.empty(outlength, dtype=np.bool_)

        if array.dtype.kind == "c":
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_prod_bool_complex(
                    array._backend,
                    result,
                    kernel_array_data,
                    offsets._data,
                    outlength,
                )
            )
        else:
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_prod_bool(
                    array._backend,
                    result,
                    kernel_array_data,
                    offsets._data,
                    outlength,
                )
            )
        return new_numpyarray(result, None, array._backend)


cdef class Min(KernelReducer):
    name = "min"
    preferred_dtype = np.float64
    needs_position = False

    cdef readonly object _initial

    def __init__(self, initial: float | None):
        self._initial = initial

    def __reduce__(self):
        return type(self), (self._initial,), getattr(self, "__dict__", None) or None

    @property
    def initial(self) -> float | None:
        return self._initial

    def axis_none_reducer(self) -> AxisNoneMin:
        return AxisNoneMin(self._initial)

    def _identity_for(self, dtype: DTypeLike | None):
        dtype = np.dtype(dtype)

        assert dtype.kind.upper() != "M", (
            "datetime64/timedelta64 should be converted to int64 before reduction"
        )
        if self._initial is None:
            if dtype == np.bool_:
                return True
            elif dtype in (
                np.int8,
                np.int16,
                np.int32,
                np.int64,
                np.uint8,
                np.uint16,
                np.uint32,
                np.uint64,
            ):
                return np.iinfo(dtype).max
            else:
                return np.inf

        return self._initial

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        if array.dtype == np.bool_:
            result = array._backend.nplike.empty(outlength, dtype=np.bool_)
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_prod_bool(
                    array._backend,
                    result,
                    array._data,
                    offsets._data,
                    outlength,
                )
            )
            return new_numpyarray(result, None, array._backend)
        else:
            kernel_array_data = array._data.view(self.dtype_for_kernel(array.dtype))
            result = array._backend.nplike.empty(
                self.length_for_kernel(array.dtype, outlength),
                dtype=kernel_array_data.dtype,
            )
            if array.dtype.kind == "c":
                assert offsets._nplike is array._backend.nplike
                array._backend.maybe_kernel_error(
                    kernels.awkward_reduce_min_complex(
                        array._backend,
                        result,
                        kernel_array_data,
                        offsets._data,
                        outlength,
                        self._identity_for(result.dtype),
                    )
                )
            else:
                assert offsets._nplike is array._backend.nplike
                array._backend.maybe_kernel_error(
                    kernels.awkward_reduce_min(
                        array._backend,
                        result,
                        kernel_array_data,
                        offsets._data,
                        outlength,
                        self._identity_for(result.dtype),
                    )
                )
            return NumpyArray(
                result.view(array.dtype), backend=array._backend
            )


cdef class AxisNoneMin(Min):
    def apply(
        self,
        NumpyArray array,
        Index _offsets,
        Index _starts,
        Index _shifts,
        _outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        nplike = array._backend.nplike
        data = array._data

        if data.size == 0:
            val = (
                self.initial
                if self.initial is not None
                else self._identity_for(self.dtype_for_kernel(data.dtype))
            )
            result_scalar = nplike.asarray(val, dtype=data.dtype)
        else:
            result_scalar = nplike.min(data, axis=None)
            if data.dtype.kind in "fc" and nplike.isnan(result_scalar):
                # the kernels skip NaN, which is the same as replacing each
                # NaN by the identity
                data = nplike.where(
                    nplike.isnan(data), self._identity_for(data.dtype), data
                )
                result_scalar = nplike.min(data, axis=None)
            if self.initial is not None:
                initial_val = nplike.asarray(self.initial, dtype=data.dtype)
                result_scalar = nplike.minimum(result_scalar, initial_val)

        result_array = nplike.reshape(nplike.asarray(result_scalar), (1,))

        return new_numpyarray(result_array, None, array._backend)


cdef class Max(KernelReducer):
    name = "max"
    preferred_dtype = np.float64
    needs_position = False

    cdef readonly object _initial

    def __init__(self, initial):
        self._initial = initial

    def __reduce__(self):
        return type(self), (self._initial,), getattr(self, "__dict__", None) or None

    @property
    def initial(self):
        return self._initial

    def axis_none_reducer(self) -> AxisNoneMax:
        return AxisNoneMax(self._initial)

    def _identity_for(self, dtype: DTypeLike | None):
        dtype = np.dtype(dtype)

        assert dtype.kind.upper() != "M", (
            "datetime64/timedelta64 should be converted to int64 before reduction"
        )
        if self._initial is None:
            if dtype == np.bool_:
                return False
            elif dtype in (
                np.int8,
                np.int16,
                np.int32,
                np.int64,
                np.uint8,
                np.uint16,
                np.uint32,
                np.uint64,
            ):
                return np.iinfo(dtype).min
            else:
                return -np.inf

        return self._initial

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        if array.dtype == np.bool_:
            result = array._backend.nplike.empty(outlength, dtype=np.bool_)
            assert offsets._nplike is array._backend.nplike
            array._backend.maybe_kernel_error(
                kernels.awkward_reduce_sum_bool(
                    array._backend,
                    result,
                    array._data,
                    offsets._data,
                    outlength,
                )
            )
            return new_numpyarray(result, None, array._backend)
        else:
            kernel_array_data = array._data.view(self.dtype_for_kernel(array.dtype))
            result = array._backend.nplike.empty(
                self.length_for_kernel(array.dtype, outlength),
                dtype=kernel_array_data.dtype,
            )
            if array.dtype.kind == "c":
                assert offsets._nplike is array._backend.nplike
                array._backend.maybe_kernel_error(
                    kernels.awkward_reduce_max_complex(
                        array._backend,
                        result,
                        kernel_array_data,
                        offsets._data,
                        outlength,
                        self._identity_for(result.dtype),
                    )
                )
            else:
                assert offsets._nplike is array._backend.nplike
                array._backend.maybe_kernel_error(
                    kernels.awkward_reduce_max(
                        array._backend,
                        result,
                        kernel_array_data,
                        offsets._data,
                        outlength,
                        self._identity_for(result.dtype),
                    )
                )
            return NumpyArray(
                result.view(array.dtype), backend=array._backend
            )


cdef class AxisNoneMax(Max):
    def apply(
        self,
        NumpyArray array,
        Index _offsets,
        Index _starts,
        Index _shifts,
        _outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        nplike = array._backend.nplike
        data = array._data

        if data.size == 0:
            val = (
                self.initial
                if self.initial is not None
                else self._identity_for(self.dtype_for_kernel(data.dtype))
            )
            result_scalar = nplike.asarray(val, dtype=data.dtype)
        else:
            result_scalar = nplike.max(data, axis=None)
            if data.dtype.kind in "fc" and nplike.isnan(result_scalar):
                # the kernels skip NaN, which is the same as replacing each
                # NaN by the identity
                data = nplike.where(
                    nplike.isnan(data), self._identity_for(data.dtype), data
                )
                result_scalar = nplike.max(data, axis=None)
            if self.initial is not None:
                initial_val = nplike.asarray(self.initial, dtype=data.dtype)
                result_scalar = nplike.maximum(result_scalar, initial_val)

        result_array = nplike.reshape(nplike.asarray(result_scalar), (1,))

        return new_numpyarray(result_array, None, array._backend)


for _cls in (
    Reducer,
    KernelReducer,
    ArgMin,
    ArgMax,
    Count,
    CountNonzero,
    Sum,
    AxisNoneSum,
    Prod,
    Any,
    All,
    Min,
    AxisNoneMin,
    Max,
    AxisNoneMax,
):
    allow_patching(_cls)
