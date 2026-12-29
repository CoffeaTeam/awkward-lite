# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward.contents.content cimport Content
from awkward.index cimport Index


cdef class ByteMaskedArray(Content):
    cdef readonly Index _mask
    cdef readonly Content _content
    cdef readonly bint _valid_when
