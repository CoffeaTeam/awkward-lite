# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward.contents.content cimport Content
from awkward.index cimport Index


cdef class UnionArray(Content):
    cdef readonly Index _tags
    cdef readonly Index _index
    cdef readonly list _contents
