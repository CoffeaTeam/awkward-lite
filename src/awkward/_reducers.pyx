# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

cimport awkward._cpp.kernels as kernels
from awkward.contents.numpyarray cimport NumpyArray
from awkward.index cimport Index

from abc import abstractmethod

import awkward as ak
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.shape import ShapeItem
from awkward._typing import Any as AnyType
from awkward._typing import Final, Protocol

np = NumpyMetadata.instance()
numpy = Numpy.instance()

DTypeLike = AnyType


class Reducer(Protocol):
    name: str

    # Does the output correspond to array positions?
    @property
    @abstractmethod
    def needs_position(self) -> bool: ...

    @property
    @abstractmethod
    def preferred_dtype(self) -> DTypeLike: ...

    @classmethod
    def highlevel_function(cls):
        return getattr(ak.operations, cls.name)

    def axis_none_reducer(self) -> Reducer | None:
        """A specialized version for axis=None reductions, or None if there is none."""
        return None

    @abstractmethod
    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray: ...


class KernelReducer(Reducer):
    @classmethod
    def _length_for_kernel(cls, dtype: DTypeLike, length: ShapeItem) -> ShapeItem:
        # Complex types are implemented as double-wide arrays
        return 2 * length if dtype.kind == "c" else length

    @classmethod
    def _dtype_for_kernel(cls, dtype: DTypeLike) -> DTypeLike:
        if dtype.kind in "Mm":
            return np.dtype(np.int64)
        elif dtype.kind != "c":
            return dtype
        elif dtype == np.complex128:
            return np.dtype(np.float64)
        elif dtype == np.complex64:
            return np.dtype(np.float32)
        else:
            # long double complex numbers are pairs of long doubles
            return np.dtype(np.longdouble)

    _use32 = np.intp is np.int32

    @classmethod
    def _promote_integer_rank(cls, given_dtype: DTypeLike) -> DTypeLike:
        if given_dtype.kind in "bi" and given_dtype.itemsize <= 4:
            return np.int32 if cls._use32 else np.int64

        elif given_dtype.kind == "u" and given_dtype.itemsize <= 4:
            return np.uint32 if cls._use32 else np.uint64

        else:
            return given_dtype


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


cdef object _nat_as_largest(NumpyArray array):
    # NaT is the smallest integer, but it is not smaller than any other time. The
    # subtraction makes it the largest one, and keeps the order of all others
    return array._data.view(np.dtype(np.int64)) - 1


class ArgMin(KernelReducer):
    name: Final = "argmin"
    preferred_dtype: Final = np.int64
    needs_position: Final = True

    @classmethod
    def _dtype_for_kernel(cls, dtype: DTypeLike) -> DTypeLike:
        dtype = np.dtype(dtype)
        if dtype == np.bool_:
            return np.dtype(np.int8)
        else:
            return super()._dtype_for_kernel(dtype)

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        kernel_array_data = array._data.view(self._dtype_for_kernel(array.dtype))
        if array.dtype.kind in "mM":
            kernel_array_data = _nat_as_largest(array)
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
        result_array = NumpyArray(result, parameters=None, backend=array._backend)
        apply_positional_corrections(result_array, offsets, starts, shifts)
        return result_array


class ArgMax(KernelReducer):
    name: Final = "argmax"
    preferred_dtype: Final = np.int64
    needs_position: Final = True

    @classmethod
    def _dtype_for_kernel(cls, dtype: DTypeLike) -> DTypeLike:
        dtype = np.dtype(dtype)
        if dtype == np.bool_:
            return np.dtype(np.int8)
        else:
            return super()._dtype_for_kernel(dtype)

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        kernel_array_data = array._data.view(self._dtype_for_kernel(array.dtype))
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
        result_array = NumpyArray(result, parameters=None, backend=array._backend)
        apply_positional_corrections(result_array, offsets, starts, shifts)
        return result_array


class Count(KernelReducer):
    name: Final = "count"
    preferred_dtype: Final = np.int64
    needs_position: Final = False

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
        return NumpyArray(result, parameters=None, backend=array._backend)


class CountNonzero(KernelReducer):
    name: Final = "count_nonzero"
    preferred_dtype: Final = np.int64
    needs_position: Final = False

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        kernel_array_data = array._data.view(self._dtype_for_kernel(array.dtype))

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
        return NumpyArray(result, parameters=None, backend=array._backend)


class Sum(KernelReducer):
    name: Final = "sum"
    preferred_dtype: Final = np.float64
    needs_position: Final = False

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
                self._length_for_kernel(array.dtype, outlength),
                dtype=self._promote_integer_rank(array.dtype),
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
            return NumpyArray(result, parameters=None, backend=array._backend)
        else:
            kernel_array_data = array._data.view(self._dtype_for_kernel(array.dtype))
            result = array._backend.nplike.empty(
                self._length_for_kernel(array.dtype, outlength),
                dtype=self._promote_integer_rank(kernel_array_data.dtype),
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
                result.view(self._promote_integer_rank(array.dtype)),
                parameters=None,
                backend=array._backend,
            )


class AxisNoneSum(Sum):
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

        return NumpyArray(result_array, parameters=None, backend=array._backend)


class Prod(KernelReducer):
    name: Final = "prod"
    preferred_dtype: Final = np.float64
    needs_position: Final = False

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
                    result, dtype=self._promote_integer_rank(array.dtype)
                ),
                parameters=None,
                backend=array._backend,
            )
        else:
            kernel_array_data = array._data.view(self._dtype_for_kernel(array.dtype))
            result = array._backend.nplike.empty(
                self._length_for_kernel(array.dtype, outlength),
                dtype=self._promote_integer_rank(kernel_array_data.dtype),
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
                result.view(self._promote_integer_rank(array.dtype)),
                parameters=None,
                backend=array._backend,
            )


class Any(KernelReducer):
    name: Final = "any"
    preferred_dtype: Final = np.bool_
    needs_position: Final = False

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        kernel_array_data = array._data.view(self._dtype_for_kernel(array.dtype))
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
        return NumpyArray(result, parameters=None, backend=array._backend)


class All(KernelReducer):
    name: Final = "all"
    preferred_dtype: Final = np.bool_
    needs_position: Final = False

    def apply(
        self,
        NumpyArray array,
        Index offsets,
        Index starts,
        Index shifts,
        outlength: ShapeItem,
    ) -> NumpyArray:
        assert isinstance(array, NumpyArray)
        kernel_array_data = array._data.view(self._dtype_for_kernel(array.dtype))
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
        return NumpyArray(result, parameters=None, backend=array._backend)


class Min(KernelReducer):
    name: Final = "min"
    preferred_dtype: Final = np.float64
    needs_position: Final = False

    def __init__(self, initial: float | None):
        self._initial = initial

    @property
    def initial(self) -> float | None:
        return self._initial

    def axis_none_reducer(self) -> AxisNoneMin:
        return AxisNoneMin(self._initial)

    def _identity_for(self, dtype: DTypeLike | None):
        dtype = np.dtype(dtype)

        if dtype.kind in "mM":
            # the kernels reduce the integers of the date-times
            if self._initial is not None:
                initial = numpy.asarray(self._initial, dtype=dtype)
                return int(initial.view(np.dtype(np.int64)))
            dtype = np.dtype(np.int64)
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
            return NumpyArray(result, parameters=None, backend=array._backend)
        else:
            kernel_array_data = array._data.view(self._dtype_for_kernel(array.dtype))
            is_time = array.dtype.kind in "mM"
            identity = self._identity_for(array.dtype)
            if is_time:
                kernel_array_data = _nat_as_largest(array)
                if self._initial is not None:
                    # NaT, the smallest integer, becomes the largest one here, too
                    limits = np.iinfo(np.int64)
                    identity = limits.max if identity == limits.min else identity - 1
            result = array._backend.nplike.empty(
                self._length_for_kernel(array.dtype, outlength),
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
                        identity,
                    )
                )
            if is_time:
                result = result + 1
                if self._initial is None:
                    # lists that have only NaT are different from empty lists
                    is_empty = offsets._data[1:] == offsets._data[:-1]
                    result[is_empty] = identity
            return NumpyArray(
                result.view(array.dtype),
                parameters=None,
                backend=array._backend,
            )


class AxisNoneMin(Min):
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
                else self._identity_for(self._dtype_for_kernel(data.dtype))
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
            elif data.dtype.kind in "mM" and nplike.isnan(result_scalar):
                data = data[nplike.logical_not(nplike.isnan(data))]
                if data.size != 0:
                    result_scalar = nplike.min(data, axis=None)
            if self.initial is not None:
                initial_val = nplike.asarray(self.initial, dtype=data.dtype)
                result_scalar = nplike.minimum(result_scalar, initial_val)

        result_array = nplike.reshape(nplike.asarray(result_scalar), (1,))

        return NumpyArray(result_array, parameters=None, backend=array._backend)


class Max(KernelReducer):
    name: Final = "max"
    preferred_dtype: Final = np.float64
    needs_position: Final = False

    def __init__(self, initial):
        self._initial = initial

    @property
    def initial(self):
        return self._initial

    def axis_none_reducer(self) -> AxisNoneMax:
        return AxisNoneMax(self._initial)

    def _identity_for(self, dtype: DTypeLike | None):
        dtype = np.dtype(dtype)

        if dtype.kind in "mM":
            # the kernels reduce the integers of the date-times
            if self._initial is not None:
                initial = numpy.asarray(self._initial, dtype=dtype)
                return int(initial.view(np.dtype(np.int64)))
            dtype = np.dtype(np.int64)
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
            return NumpyArray(result, parameters=None, backend=array._backend)
        else:
            kernel_array_data = array._data.view(self._dtype_for_kernel(array.dtype))
            result = array._backend.nplike.empty(
                self._length_for_kernel(array.dtype, outlength),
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
                        self._identity_for(array.dtype),
                    )
                )
            return NumpyArray(
                result.view(array.dtype),
                parameters=None,
                backend=array._backend,
            )


class AxisNoneMax(Max):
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
                else self._identity_for(self._dtype_for_kernel(data.dtype))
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
            elif data.dtype.kind in "mM" and nplike.isnan(result_scalar):
                data = data[nplike.logical_not(nplike.isnan(data))]
                if data.size != 0:
                    result_scalar = nplike.max(data, axis=None)
            if self.initial is not None:
                initial_val = nplike.asarray(self.initial, dtype=data.dtype)
                result_scalar = nplike.maximum(result_scalar, initial_val)

        result_array = nplike.reshape(nplike.asarray(result_scalar), (1,))

        return NumpyArray(result_array, parameters=None, backend=array._backend)
