# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

cdef enum:
    IS_NUMPY = 1
    IS_UNKNOWN = 2
    IS_LIST = 4
    IS_REGULAR = 8
    IS_OPTION = 16
    IS_INDEXED = 32
    IS_RECORD = 64
    IS_UNION = 128
    IS_UNMASKED = 256


cdef class Meta:
    cdef readonly object _parameters
    # what `ak.from_arrow` replaced by this node, or None
    cdef public object _pyarrow_original
    # derived values of records and unions, see `cached`
    cdef dict _cache
    cdef int flags
    # number of levels below this node
    cdef int nesting
    cdef object __weakref__

    # What the subclasses have to provide, as far as it applies to them
    cdef Meta child(self)
    cdef list children(self)
    cdef list field_list(self)
    cdef Py_ssize_t leaf_ndim(self) except -1
    cdef object leaf_dtype(self)

    # Shared by layouts and forms
    cdef int count_nesting(self) except -1
    cdef object get_parameter(self, object key)
    cdef bint is_string_like(self) except -1
    cdef object outer_parameters(self, tuple keys)
    cdef bint identity_like(self) except -1
    cdef bint all_regular(self) except -1
    cdef Py_ssize_t depth(self) except? -2
    cdef tuple depth_range(self)
    cdef tuple depth_branch(self)
    cdef list field_names(self)
    cdef bint tuple_like(self) except -1
    cdef bint option_dimension(self) except -1


cdef bint mergeable_next(
    Meta self, Meta other, bint mergebool, object mergecastable
) except -1
cdef Py_ssize_t field_to_index(Meta self, object field) except -1
cdef object index_to_field(Meta self, object index)
cdef bint has_field(Meta self, object field) except -1
cdef object select_content(Meta self, object index_or_field)
