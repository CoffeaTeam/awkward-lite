# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward.contents.content cimport Content


cdef class UnmaskedArray(Content):
    cdef readonly Content _content
