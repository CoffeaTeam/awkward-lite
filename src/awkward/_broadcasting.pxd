# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from awkward._backends.backend cimport Backend


cdef class Action:
    """An action written in Cython, which `apply_step` calls without Python arguments."""

    cdef tuple run(self, list inputs, list contents, Backend backend)
