# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward.contents.content cimport Content
from awkward.index cimport Index


cdef class ListOffsetArray(Content):
    cdef readonly Index _offsets
    cdef readonly Content _content

    cdef Index compact_offsets(self, bint start_at_zero)
    @staticmethod
    cdef object list_combinations(
        Content self,
        object n,
        object replacement,
        object recordlookup,
        object parameters,
        object axis,
        object depth,
    )
    @staticmethod
    cdef object list_to_list(Content self, object behavior, object json_conversions)


cdef ListOffsetArray new_listoffsetarray(
    Index offsets, Content content, object parameters
)
