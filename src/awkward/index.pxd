# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

cimport numpy as cnp

cdef inline object first_dimension(cnp.ndarray data):
    # users can change the shape of an array that they gave us
    if cnp.PyArray_NDIM(data) == 0:
        raise IndexError("tuple index out of range")
    return cnp.PyArray_DIM(data, 0)


cdef class Index:
    cdef readonly object _data
    cdef readonly object _nplike
    cdef readonly object _metadata
    cdef object __weakref__

    cdef object length_(self)
    # the same, but does not resolve the shape of virtual arrays
    cdef object maybe_length(self)


cdef class Index8(Index):
    pass


cdef class IndexU8(Index):
    pass


cdef class Index32(Index):
    pass


cdef class IndexU32(Index):
    pass


cdef class Index64(Index):
    @staticmethod
    cdef Index64 zeros(object length, object nplike, object dtype=*)
    @staticmethod
    cdef Index64 empty(object length, object nplike, object dtype=*)


cdef bint same_index(Index a, Index b) except -1
cdef object first_of(Index self)
cdef object last_of(Index self)
