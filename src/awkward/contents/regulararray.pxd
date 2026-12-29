# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward.contents.content cimport Content, LazyLengthContent


cdef class RegularArray(LazyLengthContent):
    cdef readonly Content _content
    cdef readonly object _size
