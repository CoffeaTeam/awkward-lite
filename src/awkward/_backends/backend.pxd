# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

cdef class Backend:
    cdef object __weakref__
    cdef readonly object nplike
    cdef readonly bint known_data
    cdef readonly dict _kernels

    cpdef object maybe_kernel_error(self, object error)
