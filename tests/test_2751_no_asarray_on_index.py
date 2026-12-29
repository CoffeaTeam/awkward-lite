# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest
from awkward._nplikes.numpy import Numpy

import awkward as ak
from tests import conftest

numpy = Numpy.instance()


def virtual(array):
    form, length, container = ak.to_buffers(array)
    return ak.from_buffers(
        form, length, {k: (lambda v=v: v) for k, v in container.items()}
    )


def test_guard_rejects_internal_use():
    # tests/conftest.py makes Index.__array_interface__ fail when awkward's
    # own code reaches it; test code (user code) may still call np.asarray.
    index = ak.index.Index64(np.array([0, 1, 2], dtype=np.int64))
    assert np.asarray(index).tolist() == [0, 1, 2]
    # compiled functions have no frames, so this has to come from a Python file
    code = compile("numpy.asarray(index)", ak.__file__, "eval")
    with pytest.raises(AssertionError, match=r"use index\.data"):
        eval(code, {"numpy": numpy, "index": index})
    conftest._violations.clear()


WHERES = [
    (slice(None), [0, 1], [1, 2]),
    (slice(None), slice(1, None), [2, 3]),
    ([0, 1], [1, 2], [0, 3]),
]


@pytest.mark.parametrize("kind", ["cpu", "typetracer", "virtual"])
@pytest.mark.parametrize("regular", [False, True])
@pytest.mark.parametrize("where", WHERES)
def test_advanced_getitem_with_index_in_tail(kind, regular, where):
    data = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    expected = data[where]
    array = ak.Array(data)
    if regular:
        array = ak.to_regular(array, axis=None)
    if kind == "typetracer":
        array = ak.to_backend(array, "typetracer")
    elif kind == "virtual":
        array = virtual(array)

    out = array[where]
    if kind == "typetracer":
        assert out.ndim == expected.ndim
    else:
        assert out.to_list() == expected.tolist()


def test_guard_sees_through_numpy_python_functions():
    # np.unique is implemented in Python; the guard must look past its frames.
    index = ak.index.Index64(np.array([2, 1, 2], dtype=np.int64))
    assert np.unique(index).tolist() == [1, 2]
    code = compile("np.unique(index)", ak.__file__, "eval")
    with pytest.raises(AssertionError, match=r"use index\.data"):
        eval(code, {"np": np, "index": index})
    conftest._violations.clear()


def test_unflatten_checks_offsets():
    # ak.unflatten compares offsets with np.array_equal, which swallows errors
    array = ak.Array([[1, 2, 3], [4, 5], [6]])
    assert ak.unflatten(array, [2, 1, 1, 1, 1], axis=1).to_list() == [
        [[1, 2], [3]],
        [[4], [5]],
        [[6]],
    ]
    with pytest.raises(ValueError, match="does not fit"):
        ak.unflatten(array, [1, 3, 1, 1], axis=1)
