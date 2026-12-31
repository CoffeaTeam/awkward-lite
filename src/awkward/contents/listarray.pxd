# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward.contents.content cimport Content
from awkward.index cimport Index


cdef class ListArray(Content):
    cdef readonly Index _starts
    cdef readonly Index _stops
    cdef readonly Content _content

    cdef Index _getitem_jagged_descend(
        self, Index slicestarts, Index slicestops, Content slicecontent
    )
