# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

import awkward as ak
from awkward._kernels import KernelError, KernelKeyType
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._typing import Callable, TypeAlias

np = NumpyMetadata.instance()
numpy = Numpy.instance()


KernelType: TypeAlias = "Callable[..., KernelError | None]"


cdef class Backend:
    """
    The array library of a layout and its kernels. There is one instance of each
    subclass, `instance()`.
    """

    def __cinit__(self):
        self._kernels = {}

    def __init__(self):
        raise TypeError(
            f"internal_error: {type(self).__name__} class should never be directly instantiated."
        )

    # as `PublicSingleton`, which a `cdef class` cannot inherit from
    @classmethod
    def _new(cls) -> Backend:
        cls._instance = cls.__new__(cls)
        return cls._instance

    @classmethod
    def _ensure_instance(cls) -> Backend:
        try:
            return cls._instance
        except AttributeError:
            return cls._new()

    @classmethod
    def instance(cls) -> Backend:
        return cls._ensure_instance()

    def __reduce__(self):
        return type(self)._ensure_instance, ()

    def __getitem__(self, key: KernelKeyType) -> KernelType:
        # a kernel is immutable, and this lookup is on every operation's hot path
        kernels = self._kernels
        try:
            return kernels[key]
        except KeyError:
            kernel = kernels[key] = self._new_kernel(key)
            return kernel

    def _new_kernel(self, index: KernelKeyType) -> KernelType:
        raise NotImplementedError

    def prepare_reducer(self, reducer: ak._reducers.Reducer) -> ak._reducers.Reducer:
        return reducer

    def format_kernel_error(
        self,
        error: KernelError,
    ):
        if error.filename is None:
            filename = ""
        else:
            filename = " (in compiled code: " + error.filename.decode(
                errors="surrogateescape"
            ).lstrip("\n").lstrip("(")

        assert error.str is not None
        message = error.str.decode(errors="surrogateescape")

        if error.attempt != ak._util.kSliceNone:
            message += f" while attempting to get index {error.attempt}"

        message += filename
        return message

    cpdef object maybe_kernel_error(self, object error):
        if error is None or error.str is None:
            return
        else:
            raise ValueError(self.format_kernel_error(error))
