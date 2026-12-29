# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

cimport cython
cimport numpy as cnp

from abc import abstractmethod

import numpy

from awkward._nplikes.shape import ShapeItem
from awkward._typing import (
    TYPE_CHECKING,
    Any,
    DType,
    EllipsisType,
    Protocol,
    Self,
    SupportsIndex,
    overload,
)

if TYPE_CHECKING:
    from numpy.typing import DTypeLike


class ArrayLike(Protocol):
    @property
    @abstractmethod
    def dtype(self) -> DType: ...

    @property
    @abstractmethod
    def ndim(self) -> int: ...

    @property
    @abstractmethod
    def shape(self) -> tuple[ShapeItem, ...]: ...

    @property
    @abstractmethod
    def strides(self) -> tuple[ShapeItem, ...]: ...

    @property
    @abstractmethod
    def size(self) -> ShapeItem: ...

    @property
    @abstractmethod
    def nbytes(self) -> ShapeItem: ...

    @property
    @abstractmethod
    def T(self) -> Self: ...

    @abstractmethod
    def __getitem__(
        self,
        key: SupportsIndex
        | slice
        | EllipsisType
        | tuple[SupportsIndex | slice | EllipsisType | Self, ...]
        | Self,
    ) -> Self: ...

    @overload
    def __setitem__(
        self,
        key: slice
        | EllipsisType
        | tuple[SupportsIndex | slice | EllipsisType, ...]
        | Self,
        value: int | float | bool | complex,
    ): ...

    @overload
    def __setitem__(
        self,
        key: SupportsIndex
        | slice
        | EllipsisType
        | tuple[SupportsIndex | slice | EllipsisType | Self, ...]
        | Self,
        value: int | float | bool | complex | Self,
    ): ...

    @abstractmethod
    def __setitem__(self, key, value): ...

    @abstractmethod
    def __bool__(self) -> bool: ...

    @abstractmethod
    def __int__(self) -> int: ...

    @abstractmethod
    def __index__(self) -> int: ...

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def view(self, dtype: DTypeLike) -> Self: ...

    # Scalar UFUNCS
    @abstractmethod
    def __add__(self, other: int | complex | float | Self) -> Self: ...

    @abstractmethod
    def __sub__(self, other: int | complex | float | Self) -> Self: ...

    @abstractmethod
    def __mul__(self, other: int | complex | float | Self) -> Self: ...

    @abstractmethod
    def __truediv__(self, other: int | complex | float | Self) -> Self: ...

    @abstractmethod
    def __floordiv__(self, other: int | complex | float | Self) -> Self: ...

    @abstractmethod
    def __gt__(self, other: int | complex | float | Self) -> Self: ...

    @abstractmethod
    def __lt__(self, other: int | complex | float | Self) -> Self: ...

    @abstractmethod
    def __ge__(self, other: int | complex | float | Self) -> Self: ...

    @abstractmethod
    def __le__(self, other: int | complex | float | Self) -> Self: ...

    @abstractmethod
    def __eq__(self, other: int | complex | float | bool | Self) -> Self:  # type: ignore[override]
        ...

    @abstractmethod
    def __and__(self, other: int | bool | Self) -> Self: ...

    @abstractmethod
    def __or__(self, other: int | bool | Self) -> Self: ...

    @abstractmethod
    def __invert__(self) -> Self: ...


cdef object unary(object ufunc, object self):
    return ufunc(self)


cdef object binary(object ufunc, ArrayOperators self, object one, object two, object other):
    if getattr(other, "__array_ufunc__", self) is None:
        return NotImplemented
    return self.call_ufunc(ufunc, one, two)


# the subclasses pickle themselves; the generated `__setstate__` crashes if it does not
# get a tuple
@cython.auto_pickle(False)
cdef class ArrayOperators:
    cdef object call_ufunc(self, object ufunc, object one, object two):
        return ufunc(one, two)

    def __lt__(self, other):
        return binary(numpy.less, self, self, other, other)

    def __le__(self, other):
        return binary(numpy.less_equal, self, self, other, other)

    def __eq__(self, other):
        return binary(numpy.equal, self, self, other, other)

    def __ne__(self, other):
        return binary(numpy.not_equal, self, self, other, other)

    def __gt__(self, other):
        return binary(numpy.greater, self, self, other, other)

    def __ge__(self, other):
        return binary(numpy.greater_equal, self, self, other, other)

    def __add__(self, other):
        return binary(numpy.add, self, self, other, other)

    def __radd__(self, other):
        return binary(numpy.add, self, other, self, other)

    def __iadd__(self, other):
        return numpy.add(self, other, out=(self,))

    def __sub__(self, other):
        return binary(numpy.subtract, self, self, other, other)

    def __rsub__(self, other):
        return binary(numpy.subtract, self, other, self, other)

    def __isub__(self, other):
        return numpy.subtract(self, other, out=(self,))

    def __mul__(self, other):
        return binary(numpy.multiply, self, self, other, other)

    def __rmul__(self, other):
        return binary(numpy.multiply, self, other, self, other)

    def __imul__(self, other):
        return numpy.multiply(self, other, out=(self,))

    def __matmul__(self, other):
        return binary(numpy.matmul, self, self, other, other)

    def __rmatmul__(self, other):
        return binary(numpy.matmul, self, other, self, other)

    def __imatmul__(self, other):
        return numpy.matmul(self, other, out=(self,))

    def __truediv__(self, other):
        return binary(numpy.true_divide, self, self, other, other)

    def __rtruediv__(self, other):
        return binary(numpy.true_divide, self, other, self, other)

    def __itruediv__(self, other):
        return numpy.true_divide(self, other, out=(self,))

    def __floordiv__(self, other):
        return binary(numpy.floor_divide, self, self, other, other)

    def __rfloordiv__(self, other):
        return binary(numpy.floor_divide, self, other, self, other)

    def __ifloordiv__(self, other):
        return numpy.floor_divide(self, other, out=(self,))

    def __mod__(self, other):
        return binary(numpy.remainder, self, self, other, other)

    def __rmod__(self, other):
        return binary(numpy.remainder, self, other, self, other)

    def __imod__(self, other):
        return numpy.remainder(self, other, out=(self,))

    def __pow__(self, other):
        return binary(numpy.power, self, self, other, other)

    def __rpow__(self, other):
        return binary(numpy.power, self, other, self, other)

    def __ipow__(self, other):
        return numpy.power(self, other, out=(self,))

    def __lshift__(self, other):
        return binary(numpy.left_shift, self, self, other, other)

    def __rlshift__(self, other):
        return binary(numpy.left_shift, self, other, self, other)

    def __ilshift__(self, other):
        return numpy.left_shift(self, other, out=(self,))

    def __rshift__(self, other):
        return binary(numpy.right_shift, self, self, other, other)

    def __rrshift__(self, other):
        return binary(numpy.right_shift, self, other, self, other)

    def __irshift__(self, other):
        return numpy.right_shift(self, other, out=(self,))

    def __and__(self, other):
        return binary(numpy.bitwise_and, self, self, other, other)

    def __rand__(self, other):
        return binary(numpy.bitwise_and, self, other, self, other)

    def __iand__(self, other):
        return numpy.bitwise_and(self, other, out=(self,))

    def __xor__(self, other):
        return binary(numpy.bitwise_xor, self, self, other, other)

    def __rxor__(self, other):
        return binary(numpy.bitwise_xor, self, other, self, other)

    def __ixor__(self, other):
        return numpy.bitwise_xor(self, other, out=(self,))

    def __or__(self, other):
        return binary(numpy.bitwise_or, self, self, other, other)

    def __ror__(self, other):
        return binary(numpy.bitwise_or, self, other, self, other)

    def __ior__(self, other):
        return numpy.bitwise_or(self, other, out=(self,))

    def __divmod__(self, other):
        return binary(numpy.divmod, self, self, other, other)

    def __rdivmod__(self, other):
        return binary(numpy.divmod, self, other, self, other)

    def __neg__(self):
        return unary(numpy.negative, self)

    def __pos__(self):
        return unary(numpy.positive, self)

    def __abs__(self):
        return unary(numpy.absolute, self)

    def __invert__(self):
        return unary(numpy.invert, self)


@cython.auto_pickle(False)
cdef class MaterializableArray(ArrayOperators):
    """An array whose data can be loaded, or created, when it is needed."""

    def materialize(self) -> ArrayLike:
        raise NotImplementedError


def maybe_materialize(
    *args: Any,
    type_: type[MaterializableArray]
    | tuple[type[MaterializableArray], ...] = MaterializableArray,
) -> tuple[Any, ...]:
    """
    Returns a tuple where all arguments that are instances of `type_` have been replaced
    by the result of calling their `.materialize()` method.

    Other `ArrayLike` or `Any` arguments are returned unchanged.

    Args:
        *args: Variable length argument list of MaterializableArray or ArrayLike or Any objects.
        type_: The class or tuple of classes to check for materialization. The default is `MaterializableArray`.

    Returns:
        tuple: A tuple where each instance of `type_` is replaced by its materialized form,
        and other ArrayLike or Any objects are returned unchanged.
    """
    for arg in args:
        if type(arg) is not cnp.ndarray and isinstance(arg, type_):
            break
    else:
        return args
    return tuple([arg.materialize() if isinstance(arg, type_) else arg for arg in args])
