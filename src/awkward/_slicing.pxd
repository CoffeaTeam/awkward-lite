# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._backends.backend cimport Backend
from awkward.contents.content cimport Content
from awkward.index cimport Index

# what `head_tail` returns as the head of an empty slice
cdef object NO_HEAD

cpdef object normalize_slice(object slice_, object nplike)
cpdef tuple head_tail(object sequence)
cpdef tuple prepare_advanced_indexing(
    object items, Backend backend, bint broadcast_integers=*
)
cpdef object normalize_integer_like(object x)
cpdef list normalise_items(object where, Backend backend)
cpdef bint is_jagged_bool(Content slicecontent) except -1
cpdef Content normalise_jagged(Index starts, Index stops, Content content)
cpdef Content normalise_jagged_bool(Index starts, Index stops, Content content)
cpdef Content getitem_next_array_wrap(
    Content outcontent, object shape, object outer_length
)
