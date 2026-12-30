# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._backends.backend cimport Backend
from awkward._meta.meta cimport Meta


cdef class Content(Meta):
    cdef readonly Backend _backend

    cdef int _init(self, object parameters, object backend) except -1
    # an int or unknown_length
    cdef object length_(self)
    # the same, but does not resolve the shape of virtual arrays
    cdef object maybe_length(self)

    # raise an IndexError for the error of a kernel, if there is one
    cdef int _maybe_index_error(self, object error, object slicer) except -1
    cdef int raise_index_error(self, object error, object slicer) except -1

    cpdef object _getitem_at(self, object where)
    cpdef Content _getitem_range(self, object start, object stop)
    cpdef Content _getitem_nothing(self)


cdef class LazyLengthContent(Content):
    """A content with a length of its own, which may have to be computed later."""

    cdef readonly object _length
    cdef object generator

    cdef int init_length(self, object length, object generator) except -1
    cdef object get_generator(self)
    cdef object compute_length(self, object generator)


cdef Content first(Content self, object stop)
cdef int check_string_content(Content self, object parameters, Content content) except -1
cdef object copy_context(object context)
