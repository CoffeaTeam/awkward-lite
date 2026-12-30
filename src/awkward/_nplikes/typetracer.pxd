# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._nplikes.array_like cimport ArrayOperators


cdef class TypeTracerArray(ArrayOperators):
    cdef readonly object _dtype
    # reading it from Python as `shape` reports it as touched
    cdef readonly tuple _shape
    # They can be changed, so they are only used with a lock
    cdef object _form_key
    cdef object _report

    cpdef object touch_shape(self)
    cpdef object touch_data(self)
    # the same dtype and buffer, with another shape
    cdef TypeTracerArray with_shape(self, tuple shape)
