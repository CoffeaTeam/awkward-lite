# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

cdef class ArrayOperators:
    """Python's operators as calls of NumPy's ufuncs, like `NDArrayOperatorsMixin`."""

    cdef object __weakref__

    cdef object call_ufunc(self, object ufunc, object one, object two)


cdef class MaterializableArray(ArrayOperators):
    pass
