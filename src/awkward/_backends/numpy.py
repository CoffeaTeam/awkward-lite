# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE


import awkward._cpp
from awkward._backends.backend import Backend, KernelKeyType
from awkward._backends.dispatch import register_backend
from awkward._kernels import NumpyKernel
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._typing import Final

np = NumpyMetadata.instance()
numpy = Numpy.instance()


@register_backend(Numpy)  # type: ignore[type-abstract]
class NumpyBackend(Backend):
    name: Final[str] = "cpu"

    _numpy: Numpy

    @property
    def nplike(self) -> Numpy:
        return self._numpy

    def __init__(self):
        super().__init__()
        self._numpy = Numpy.instance()

    def _new_kernel(self, index: KernelKeyType) -> NumpyKernel:
        # NumPy has two types for some integers, such as np.int64 and np.longlong
        name, *dtypes = index
        index = (name, *(np.dtype(np.dtype(x).str).type for x in dtypes))
        return NumpyKernel(awkward._cpp.cpu_kernels.kernel[index], index)
