# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._backends.backend cimport Backend
from awkward.contents.content cimport Content, LazyLengthContent


cdef class RecordArray(LazyLengthContent):
    cdef readonly list _contents
    cdef readonly list _fields

    cdef Content trimmed(self, Content content)


cdef RecordArray new_recordarray(
    list contents, list fields, object length, object parameters, Backend backend
)
