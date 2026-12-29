# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._backends.backend cimport Backend


cdef class Options:
    cdef bint allow_records
    cdef bint left_broadcast
    cdef bint right_broadcast
    cdef bint numpy_to_regular
    cdef bint regular_to_jagged
    cdef object function_name
    # gives the parameters of the outputs, from those of the inputs
    cdef object parameters_factory
    # what Python actions get
    cdef object mapping

    cdef int read(self) except -1


cdef class Step:
    """
    One level of a broadcast: what the action is applied to and what is needed to
    go on below it. Calling it goes on, so it is the `continuation` that Python
    actions get.
    """

    cdef readonly Backend backend
    cdef readonly list inputs
    # those of the inputs that are layouts
    cdef list contents
    # their common length
    cdef object length
    cdef object action
    cdef readonly int depth
    cdef object depth_context
    cdef object lateral_context
    cdef Options options


cdef class Action:
    """An action written in Cython, which is called without Python arguments."""

    # returns None to go on with the contents of the inputs
    cdef tuple run(self, Step step)


cpdef bint is_string_like(object obj) except -1
cpdef tuple broadcast_and_apply(
    object inputs,
    object action,
    object depth_context=*,
    object lateral_context=*,
    bint allow_records=*,
    bint left_broadcast=*,
    bint right_broadcast=*,
    bint numpy_to_regular=*,
    bint regular_to_jagged=*,
    object function_name=*,
    object broadcast_parameters_rule=*,
)
