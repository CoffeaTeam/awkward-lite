# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward.contents.recordarray cimport RecordArray


cdef class Record:
    cdef readonly RecordArray _array
    cdef readonly object _at
    # set by `ak.from_arrow` for a moment
    cdef public object _pyarrow_original
    cdef object __weakref__
