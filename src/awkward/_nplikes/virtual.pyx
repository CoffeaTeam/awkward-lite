# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

cimport cython

from awkward._extension_types cimport MAX_NESTING, publish
from awkward._nplikes.array_like cimport MaterializableArray

import copy
from threading import get_ident

import awkward as ak
from awkward._nplikes.array_like import ArrayLike, maybe_materialize
from awkward._nplikes.numpy_like import NumpyLike, NumpyMetadata
from awkward._nplikes.shape import ShapeItem, unknown_length
from awkward._regularize import is_integer
from awkward._typing import TYPE_CHECKING, Any, Callable, DType, Self
from awkward._util import Sentinel

np = NumpyMetadata.instance()

if TYPE_CHECKING:
    from numpy.typing import DTypeLike


UNMATERIALIZED = Sentinel("UNMATERIALIZED", None)


def assert_never():
    msg = (
        "This generator should never have been encountered. "
        "Awkward Array tried to use a generator function, "
        "but this generator function should never be run. "
        "This is unexpected behavior — please open an issue at "
        "https://github.com/CoffeaTeam/awkward-lite/issues with a minimal example."
    )
    raise RuntimeError(msg)


def _lazy_asarray(
    nplike: NumpyLike, generator: Callable[[], ArrayLike]
) -> Callable[[], ArrayLike]:
    """
    Wraps a generator function to ensure it returns an array-like object.
    """

    def wrapped_generator() -> ArrayLike:
        return nplike.asarray(generator())

    return wrapped_generator


# slices of slices are a chain of objects
@cython.trashcan(True)
cdef class VirtualNDArray(MaterializableArray):
    """VirtualNDArray(nplike, shape, dtype, generator, shape_generator=None, buffer_key=None, *, __wrap_generator_asarray__=False, __enable_caching__=True)
--

    Implements a virtual array to be used as a buffer inside layouts.
    Virtual arrays are tied to specific nplikes.
    The arrays are generated via a generator function that is passed to the constructor.
    They optionally accept a shape generator function that is called when the shape of the array is unknown.
    If it doesn't exist, the shape is generated from the materialized array.
    All virtual arrays also required to have a known dtype and shape but can contain `unknown_length` dimensions.
    Some operations (such as trivial slicing) maintain virtualness and return a new virtual array.
    Others are required to access the underlying data of the array and therefore materialize it.
    The materialized arrays are cached on themselves in the `_array` property.
    Subsequent virtual arrays that originate from some virtual array will hit the cache of their parents if there is any.
    """

    cdef readonly object _nplike
    cdef readonly object _dtype
    cdef readonly object _buffer_key
    cdef readonly bint __enable_caching__
    # as given, with `unknown_length` for what is not known
    cdef tuple declared_shape

    # These two are None until they are known, and do not change after that
    cdef tuple known_shape
    cdef object array

    # They are replaced when they are not needed any more, so they are only used
    # with a lock
    cdef object generator
    cdef object shape_generator
    # how often each thread is in the generator, by its identifier; also with a lock
    cdef dict loading

    def __init__(
        self,
        nplike: NumpyLike,
        shape: tuple[ShapeItem, ...],
        dtype: DTypeLike,
        generator: Callable[[], ArrayLike],
        shape_generator: Callable[[], tuple[ShapeItem, ...]] | None = None,
        buffer_key: str | None = None,
        *,
        __wrap_generator_asarray__: bool = False,
        __enable_caching__: bool = True,
    ) -> None:
        if not nplike.supports_virtual_arrays:
            raise TypeError(
                f"The nplike {type(nplike)} does not support virtual arrays"
            )
        normalised: list[ShapeItem] = []
        shape_is_known = True
        for dim in shape:
            if dim is unknown_length:
                shape_is_known = False
                normalised.append(dim)
            elif is_integer(dim):
                normalised.append(int(dim))
            else:
                raise TypeError(
                    f"Only shapes of integer dimensions or unknown_length are supported for {type(self).__name__}. Received shape {shape}"
                )

        # array metadata
        self._nplike = nplike
        self.declared_shape = tuple(normalised)
        if shape_is_known:
            self.known_shape = self.declared_shape
        self._dtype = np.dtype(dtype)

        # this ensures that the generator returns an array-like object according to the nplike
        if __wrap_generator_asarray__:
            generator = _lazy_asarray(nplike, generator)

        self.generator = generator
        self.shape_generator = shape_generator

        # buffer key
        self._buffer_key = buffer_key

        self.__enable_caching__ = __enable_caching__

    @property
    def _shape(self) -> tuple[ShapeItem, ...]:
        """The shape as far as it is known."""
        shape = self.known_shape
        return self.declared_shape if shape is None else shape

    @property
    def _array(self) -> Sentinel | ArrayLike:
        array = self.array
        return UNMATERIALIZED if array is None else array

    @property
    def _generator(self):
        with cython.critical_section(self):
            return self.generator

    @property
    def _shape_generator(self):
        with cython.critical_section(self):
            return self.shape_generator

    @property
    def buffer_key(self) -> str | None:
        return self._buffer_key

    @property
    def dtype(self) -> DType:
        return self._dtype

    @property
    def shape(self) -> tuple[ShapeItem, ...]:
        if self.known_shape is None:
            self.get_shape()
        return self.known_shape

    @property
    def inner_shape(self) -> tuple[ShapeItem, ...]:
        if len(self._shape) > 1:
            return self.shape[1:]
        return self._shape[1:]

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> ShapeItem:
        size: ShapeItem = 1
        for item in self.shape:
            size *= item
        return size

    @property
    def nbytes(self) -> ShapeItem:
        size: ShapeItem = 1
        for item in self._shape:
            size *= item
        return size * self._dtype.itemsize

    @property
    def strides(self) -> tuple[ShapeItem, ...]:
        return self.materialize().strides  # type: ignore[attr-defined]

    def get_shape(self) -> None:
        if self.known_shape is None:
            with cython.critical_section(self):
                shape_generator = self.shape_generator
            # another thread may have been faster and taken the generator away
            if self.known_shape is not None:
                return
            if shape_generator is not None:
                shape = shape_generator()
            else:
                shape = self.materialize().shape
            self.check_shape(shape)
            if not all(is_integer(dim) for dim in shape):
                raise ValueError(
                    f"Only shapes of integer dimensions are supported for materialized shapes. Received shape {shape}"
                )
            shape = tuple(map(int, shape))
            with cython.critical_section(self):
                if self.known_shape is None:
                    publish()
                    self.known_shape = shape
                self.shape_generator = assert_never

    cdef int check_shape(self, shape) except -1:
        if len(self._shape) != len(shape):
            raise ValueError(
                f"{type(self).__name__} had shape {self._shape} before materialization while the materialized array has shape {shape}"
            )
        for expected_dim, actual_dim in zip(self._shape, shape, strict=True):
            if expected_dim is not unknown_length and expected_dim != actual_dim:
                raise ValueError(
                    f"{type(self).__name__} had shape {self._shape} before materialization while the materialized array has shape {shape}"
                )
        return 0

    def materialize(self) -> ArrayLike:
        if self.array is None:
            with cython.critical_section(self):
                generator = self.generator
            # another thread may have been faster and taken the generator away
            if self.array is not None:
                return self.array
            # The generator is any Python function, so do not hold a lock. If threads do
            # this at the same time, they all get the array of the first one.
            # The generator can be wrong and need this array itself. Compiled code raises
            # no RecursionError when it runs out of stack.
            thread = get_ident()
            with cython.critical_section(self):
                if self.loading is None:
                    self.loading = {}
                loading = self.loading.get(thread, 0) + 1
                self.loading[thread] = loading
            try:
                if loading > MAX_NESTING:
                    raise RecursionError(
                        "the generator of a virtual array needs the array itself"
                    )
                array = self._nplike.asarray(generator())
                if isinstance(array, VirtualNDArray):
                    array = array.materialize()
            finally:
                with cython.critical_section(self):
                    if loading == 1:
                        del self.loading[thread]
                    else:
                        self.loading[thread] = loading - 1
            self.check_shape(array.shape)
            if self._dtype != array.dtype:
                raise ValueError(
                    f"{type(self).__name__} had dtype {self._dtype} before materialization while the materialized array has dtype {array.dtype}"
                )
            shape = tuple(array.shape)
            with cython.critical_section(self):
                if self.known_shape is None:
                    publish()
                    self.known_shape = shape
                if self.__enable_caching__:
                    if self.array is None:
                        publish()
                        self.array = array
                    self.shape_generator = assert_never
                    self.generator = assert_never
            if self.array is None:
                return array
        return self.array

    @property
    def is_materialized(self) -> bool:
        return self.array is not None

    @property
    def T(self):
        if self.array is not None:
            return self.array.T

        # if the existing array is 0D or 1D, we can return self directly
        # this avoids unnecessary VirtualNDArray creation and method-chaining
        if self.ndim <= 1:
            return self

        return type(self)(
            self._nplike,
            self._shape[::-1],
            self._dtype,
            lambda: self.materialize().T,
            lambda: self.shape[::-1],
            self._buffer_key,
            __enable_caching__=self.__enable_caching__,
        )

    def view(self, dtype: DTypeLike) -> Self:
        dtype = np.dtype(dtype)

        if self.array is not None:
            return self.array.view(dtype)

        # if the dtype is _exactly_ the dtype of the existing array, we can return self directly
        # this avoids unnecessary VirtualNDArray creation and method-chaining
        if self._dtype == dtype:
            return self

        if len(self.shape) >= 1:
            last, remainder = divmod(
                self.shape[-1] * self._dtype.itemsize, dtype.itemsize
            )
            if remainder != 0:
                raise ValueError(
                    "new size of array with larger dtype must be a "
                    "divisor of the total size in bytes (of the last axis of the array)"
                )
            shape = (*self.shape[:-1], last)
        else:
            shape = self.shape

        return type(self)(
            self._nplike,
            shape,
            dtype,
            lambda: self.materialize().view(dtype),
            None,
            self._buffer_key,
            __enable_caching__=self.__enable_caching__,
        )

    @property
    def nplike(self) -> NumpyLike:
        if not self._nplike.supports_virtual_arrays:
            raise TypeError(
                f"The nplike {type(self._nplike)} does not support virtual arrays"
            )
        return self._nplike

    def copy(self) -> VirtualNDArray:
        return copy.deepcopy(self)

    def tolist(self) -> list:
        return self.materialize().tolist()  # type: ignore[attr-defined]

    def tobytes(self, order="C") -> bytes:
        return self.materialize().tobytes(order)  # type: ignore[attr-defined]

    cdef tuple get_state(self):
        # all at once: another thread may be materializing the array
        with cython.critical_section(self):
            shape = self.declared_shape if self.known_shape is None else self.known_shape
            return shape, self.array, self.generator, self.shape_generator

    def __copy__(self) -> VirtualNDArray:
        shape, array, generator, shape_generator = self.get_state()
        cdef VirtualNDArray new_virtual = type(self)(
            self._nplike,
            shape,
            self._dtype,
            generator,
            shape_generator,
            self._buffer_key,
            __enable_caching__=self.__enable_caching__,
        )
        new_virtual.array = array
        return new_virtual

    def __deepcopy__(self, memo) -> VirtualNDArray:
        shape, array, generator, shape_generator = self.get_state()
        cdef VirtualNDArray new_virtual = type(self)(
            self._nplike,
            shape,
            self._dtype,
            lambda: copy.deepcopy(generator(), memo),
            shape_generator,
            self._buffer_key,
            __enable_caching__=self.__enable_caching__,
        )
        if array is not None:
            new_virtual.array = copy.deepcopy(array, memo)
        return new_virtual

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return self._nplike.apply_ufunc(ufunc, method, inputs, kwargs)

    def __repr__(self):
        dtype = repr(self._dtype)
        shape = f", shape={self._shape!r}"
        return f"VirtualNDArray(array={self._array}, {dtype}{shape})"

    def __str__(self):
        return repr(self) if self._shape else "??"

    def __getitem__(self, index):
        # a slice is never materializable, so it can skip `maybe_materialize`
        if not isinstance(index, slice):
            (index,) = maybe_materialize(index)
            return self.materialize().__getitem__(index)

        if self.array is not None:
            return self.array[index]

        if (
            index.start is unknown_length
            or index.stop is unknown_length
            or index.step is unknown_length
        ):
            raise TypeError(
                f"{type(self).__name__} does not support slicing with unknown_length while slice {index} was provided"
            )

        shape = self.shape
        length = shape[0]
        start, stop, step = index.indices(length)
        # if the slice is _exactly_ slicing the whole array, we can return self directly
        # this avoids unnecessary VirtualNDArray creation and method-chaining
        if start == 0 and step == 1 and stop == length:
            return self
        new_length = max(0, (stop - start + (step - (1 if step > 0 else -1))) // step)

        return type(self)(
            self._nplike,
            (new_length, *shape[1:]),
            self._dtype,
            lambda: self.materialize()[index],
            None,
            self._buffer_key,
            __enable_caching__=self.__enable_caching__,
        )

    def __setitem__(self, key, value):
        array = self.materialize()
        (value,) = maybe_materialize(value)
        array.__setitem__(key, value)

    def __bool__(self) -> bool:
        array = self.materialize()
        return bool(array)

    def __int__(self) -> int:
        array = self.materialize()
        if len(array.shape) == 0:
            return int(array)
        raise TypeError("Only scalar arrays can be converted to an int")

    def __index__(self) -> int:
        array = self.materialize()
        if len(array.shape) == 0:
            return int(array)
        raise TypeError("Only scalar arrays can be used as an index")

    def __len__(self) -> int:
        if len(self._shape) == 0:
            raise TypeError("len() of unsized object")
        return int(self.shape[0])

    def __iter__(self):
        array = self.materialize()
        return iter(array)

    def __array__(
        self, dtype: DTypeLike | None = None, copy: bool | None = None
    ) -> ArrayLike:
        return ak._nplikes.numpy.Numpy.instance().asarray(
            self.materialize(), dtype=dtype, copy=copy
        )

    @property
    def __array_interface__(self) -> dict[str, Any]:
        array = self.materialize()
        if self.is_materialized:
            return array.__array_interface__  # type: ignore[attr-defined]
        # nothing else keeps the array alive, so pass it on instead of its pointer
        # (`ascontiguousarray` makes zero-dimensional arrays one-dimensional)
        contiguous = self._nplike.ascontiguousarray(array)
        return {
            **contiguous.__array_interface__,  # type: ignore[attr-defined]
            "shape": array.shape,
            "data": contiguous.view(np.uint8),
        }

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.materialize().__dlpack_device__()  # type: ignore[attr-defined]

    def __dlpack__(self, stream: Any = None) -> Any:
        return self.materialize().__dlpack__(stream=stream)  # type: ignore[attr-defined]

    def __reduce__(self):
        return self.materialize().__reduce__()
