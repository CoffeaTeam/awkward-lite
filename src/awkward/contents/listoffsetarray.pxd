# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward.contents.content cimport Content
from awkward.index cimport Index


cdef class ListOffsetArray(Content):
    cdef readonly Index _offsets
    cdef readonly Content _content

    cdef Index compact_offsets(self, bint start_at_zero)


cdef ListOffsetArray new_listoffsetarray(
    Index offsets, Content content, object parameters
)
