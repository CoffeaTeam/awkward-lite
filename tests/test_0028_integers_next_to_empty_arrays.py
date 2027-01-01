# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


def select(array, *where):
    try:
        return ak.to_list(array[where])
    except IndexError:
        return "IndexError"


@pytest.mark.parametrize("empty", [np.array([], int), np.zeros(3, bool)])
@pytest.mark.parametrize("before", [-3, -2, 0, 2])
@pytest.mark.parametrize("after", [-5, 0, 4])
def test_regular(before, empty, after):
    array = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    for where in ((before, empty), (before, empty, after), (empty[:2], after)):
        assert select(ak.Array(array), *where) == select(array, *where)


@pytest.mark.parametrize("integer", range(-5, 5))
def test_jagged(integer):
    lists = [[0, 1], [2, 3, 4], [], None]
    array = ak.Array(lists)
    exists = -4 <= integer < 4
    assert select(array, integer, np.array([], int)) == ([] if exists else "IndexError")
    for length in range(1, 5):
        fits = exists and (lists[integer] is None or len(lists[integer]) == length)
        mask = np.zeros(length, bool)
        assert select(array, integer, mask) == ([] if fits else "IndexError")


def test_jagged_after_slice():
    array = ak.Array([[[0, 1], [2]], [[3, 4], []]])
    assert select(array, slice(None), 0, np.zeros(2, bool)) == [[], []]
    assert select(array, slice(None), 1, np.zeros(1, bool)) == "IndexError"
    assert select(array, slice(None), 2, np.zeros(1, bool)) == "IndexError"
