# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._backends.backend cimport Backend

import awkward._cpp
from awkward._backends.backend import KernelKeyType
from awkward._backends.dispatch import register_backend
from awkward._kernels import NumpyKernel
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata

np = NumpyMetadata.instance()


cdef class NumpyBackend(Backend):
    name = "cpu"

    def __cinit__(self):
        self.nplike = Numpy.instance()
        self.known_data = True

    def _new_kernel(self, index: KernelKeyType) -> NumpyKernel:
        # NumPy has two types for some integers, such as np.int64 and np.longlong
        name, *dtypes = index
        index = (name, *(np.dtype(np.dtype(x).str).type for x in dtypes))
        return NumpyKernel(awkward._cpp.cpu_kernels.kernel[index], index)
register_backend(Numpy)(NumpyBackend)
