# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._meta.meta cimport Meta


cdef class Form(Meta):
    # it can be changed, so it is only used with a lock; see `form_key`
    cdef object key

    cdef int _init(self, object parameters, object form_key) except -1
