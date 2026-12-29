# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._nplikes.array_like cimport MaterializableArray


cdef class VirtualNDArray(MaterializableArray):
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

    cdef tuple get_state(self)
    cdef tuple get_known_shape(self)
    cdef object get_array(self)
    cdef VirtualNDArray derived(
        self, tuple shape, object dtype, object generator, object shape_generator
    )
