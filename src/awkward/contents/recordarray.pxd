# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward.contents.content cimport Content, LazyLengthContent


cdef class RecordArray(LazyLengthContent):
    cdef readonly list _contents
    cdef readonly list _fields
