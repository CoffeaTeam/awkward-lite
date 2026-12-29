# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._meta.meta cimport Meta


cdef class Form(Meta):
    # it can be changed, so it is only used with a lock; see `form_key`
    cdef object key

    cdef int init(self, object parameters, object form_key) except -1


cdef class BitMaskedForm(Form):
    cdef readonly object _mask
    cdef readonly Form _content
    cdef readonly object _valid_when
    cdef readonly object _lsb_order


cdef class ByteMaskedForm(Form):
    cdef readonly object _mask
    cdef readonly Form _content
    cdef readonly object _valid_when


cdef class EmptyForm(Form):
    pass


cdef class IndexedForm(Form):
    cdef readonly object _index
    cdef readonly Form _content


cdef class IndexedOptionForm(Form):
    cdef readonly object _index
    cdef readonly Form _content


cdef class ListForm(Form):
    cdef readonly object _starts
    cdef readonly object _stops
    cdef readonly Form _content


cdef class ListOffsetForm(Form):
    cdef readonly object _offsets
    cdef readonly Form _content


cdef class NumpyForm(Form):
    cdef readonly object _primitive
    cdef readonly tuple _inner_shape


cdef class RecordForm(Form):
    cdef readonly list _contents
    cdef readonly list _fields


cdef class RegularForm(Form):
    cdef readonly Form _content
    cdef readonly object _size


cdef class UnionForm(Form):
    cdef readonly object _tags
    cdef readonly object _index
    cdef readonly list _contents


cdef class UnmaskedForm(Form):
    cdef readonly Form _content
