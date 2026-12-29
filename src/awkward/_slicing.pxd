# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._backends.backend cimport Backend
from awkward.contents.content cimport Content

# what `head_tail` returns as the head of an empty slice
cdef object NO_HEAD

cpdef object normalize_slice(object slice_, object nplike)
cpdef tuple head_tail(object sequence)
cpdef tuple prepare_advanced_indexing(object items, Backend backend)
cpdef object normalize_integer_like(object x)
cpdef object normalise_item(object item, Backend backend)
cpdef list normalise_items(object where, Backend backend)
cpdef Content _normalise_item_bool_to_int(Content item, Backend backend)
cpdef Content getitem_next_array_wrap(
    Content outcontent, object shape, object outer_length=*
)
