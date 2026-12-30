# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from cpython.object cimport Py_TPFLAGS_IMMUTABLETYPE, PyTypeObject
from cpython.type cimport PyType_Modified

cdef extern from "<atomic>" namespace "std" nogil:
    cdef enum memory_order "std::memory_order":
        memory_order_release "std::memory_order_release"
    void atomic_thread_fence(memory_order)


cdef inline void publish() noexcept:
    """
    Without the GIL, a field may be read while another thread sets it. That is safe
    if the field changes only once, from None, in a critical section, and this is
    called right before: the reader sees None or a complete object.
    """
    atomic_thread_fence(memory_order_release)


# Recursive C functions raise no RecursionError when they run out of stack. A level of
# nested layouts takes up to 2 kB (in slices), and the smallest stacks have 1 MB.
cdef enum:
    MAX_NESTING = 400


cdef extern from "Python.h":
    int PyErr_CheckSignals() except -1


cdef inline int check_signals(Py_ssize_t i) except -1:
    """For long loops: compiled code only stops at Ctrl-C if it asks for it."""
    return PyErr_CheckSignals() if i & 0xFFFF == 0 else 0


cdef inline void allow_patching(type cls) noexcept:
    """
    Let Python code set attributes of an extension type, as it can those of a Python
    class: vector's tests replace methods, and dask-awkward sets
    `TypeTracerArray.runtime_typechecks`. Only calls through Python lookup see a new
    method. Python has no official way to do this, so call it during the import, before
    the class is used.
    """
    (<PyTypeObject*>cls).tp_flags &= ~Py_TPFLAGS_IMMUTABLETYPE
    PyType_Modified(cls)
