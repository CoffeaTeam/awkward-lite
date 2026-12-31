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
    # `is_numpy` and so on, for compiled code; every class sets them in `__cinit__`
    cdef int flags
    # number of levels below this node
    cdef int nesting
    cdef object __weakref__

    # What the subclasses have to provide, as far as it applies to them
    cdef Meta content_(self)  # `_content`
    cdef list contents_(self)  # `_contents`
    cdef list field_list(self)  # `_fields`, None for tuples
    cdef Py_ssize_t _mergeable_ndim(self) except -1
    cdef object _mergeable_dtype(self)

    # Shared by layouts and forms: `x_()` is the C version of the property `x`
    cdef int count_nesting(self) except -1
    # sets the fields from the state in a pickle
    cdef int set_state(self, dict state) except -1
    cpdef object parameter(self, object key)
    cdef bint is_string_like(self) except -1
    cdef object purelist_parameters_(self, tuple keys)
    cdef bint is_identity_like_(self) except -1
    cdef bint purelist_isregular_(self) except -1
    cdef Py_ssize_t purelist_depth_(self) except? -2
    cdef tuple minmax_depth_(self)
    cdef tuple branch_depth_(self)
    cdef list fields_(self)
    cdef bint is_tuple_(self) except -1
    cpdef bint _mergeable_next(
        self, Meta other, bint mergebool, object mergecastable
    ) except -1


cdef int check_nesting_again(Meta node, int depth) except -1
cdef list contents_to_visit(Meta self)
cdef Py_ssize_t field_to_index(Meta self, object field) except -1
cdef object index_to_field(Meta self, object index)
cdef bint has_field(Meta self, object field) except -1
cdef object select_content(Meta self, object index_or_field)
