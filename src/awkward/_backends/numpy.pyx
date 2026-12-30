# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._backends.backend cimport Backend
from awkward._extension_types cimport allow_patching

import awkward._cpp
from awkward._backends.backend import KernelKeyType
from awkward._backends.dispatch import register_backend
from awkward._kernels import NumpyKernel
from awkward._nplikes.numpy import Numpy


cdef class NumpyBackend(Backend):
    name = "cpu"

    def __cinit__(self):
        self.nplike = Numpy.instance()
        self.known_data = True

    def _new_kernel(self, index: KernelKeyType) -> NumpyKernel:
        return NumpyKernel(awkward._cpp.cpu_kernels.kernel[index], index)


# for `_instance`
allow_patching(NumpyBackend)
register_backend(Numpy)(NumpyBackend)
