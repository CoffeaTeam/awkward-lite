# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward.contents.content cimport Content, LazyLengthContent
from awkward.index cimport Index


cdef class BitMaskedArray(LazyLengthContent):
    cdef readonly Index _mask
    cdef readonly Content _content
    cdef readonly bint _valid_when
    cdef readonly bint _lsb_order
