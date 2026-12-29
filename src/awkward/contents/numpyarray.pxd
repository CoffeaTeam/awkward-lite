# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._backends.backend cimport Backend
from awkward.contents.content cimport Content


cdef class NumpyArray(Content):
    cdef readonly object _data
    # is the data a plain numpy.ndarray?
    cdef bint real


cdef NumpyArray new_numpyarray(object data, object parameters, Backend backend)
