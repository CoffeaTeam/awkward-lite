# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

cdef class HighLevelContext:
    cdef readonly object _behavior
    cdef readonly object _attrs
    cdef readonly bint _is_finalized
    cdef readonly list _attrs_from_objects
    cdef readonly list _behavior_from_objects
