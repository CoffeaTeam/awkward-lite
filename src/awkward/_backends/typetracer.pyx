# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._backends.backend cimport Backend
from awkward._extension_types cimport allow_patching

from awkward._backends.backend import KernelKeyType
from awkward._backends.dispatch import register_backend
from awkward._kernels import TypeTracerKernel
from awkward._nplikes.typetracer import TypeTracer


cdef class TypeTracerBackend(Backend):
    name = "typetracer"

    def __cinit__(self):
        self.nplike = TypeTracer.instance()
        self.known_data = False

    def _new_kernel(self, index: KernelKeyType) -> TypeTracerKernel:
        return TypeTracerKernel(index)


# for `_instance`
allow_patching(TypeTracerBackend)
register_backend(TypeTracer)(TypeTracerBackend)
