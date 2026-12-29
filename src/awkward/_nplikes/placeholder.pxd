# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._nplikes.array_like cimport MaterializableArray


cdef class PlaceholderArray(MaterializableArray):
    cdef readonly object _nplike
    cdef readonly tuple _shape
    cdef readonly object _dtype
    cdef readonly object _buffer_key
