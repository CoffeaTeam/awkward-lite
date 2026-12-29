# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

cimport numpy as cnp

cdef enum:
    INDEX8 = 1
    INDEXU8 = 2
    INDEX32 = 4
    INDEXU32 = 8
    INDEX64 = 16
    # what lists and indexed arrays accept
    INDEX_32_OR_64 = 4 | 8 | 16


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
    # the dtype, as one of the constants above, or 0 if the bytes are swapped
    cdef int tag
    # is the data a plain numpy.ndarray?
    cdef bint real

    cdef object length_(self)
    # the same, but does not resolve the shape of virtual arrays
    cdef object maybe_length(self)
    cdef Index range_(self, object start, object stop)


cdef class Index8(Index):
    pass


cdef class IndexU8(Index):
    pass


cdef class Index32(Index):
    pass


cdef class IndexU32(Index):
    pass


cdef class Index64(Index):
    pass


cdef Index new_index(object data, object nplike)
cdef Index64 empty_index64(object length, object nplike)
cdef bint same_index(Index a, Index b) except -1
cdef object first_of(Index self)
cdef object last_of(Index self)
