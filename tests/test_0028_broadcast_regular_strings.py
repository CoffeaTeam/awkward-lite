# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

SHAPES = [(2,), (3,), (1,), (2, 2), (2, 3), (3, 1), (1, 2), (2, 2, 2), (2, 1, 3)]


def regular(array):
    """the same array with strings of Awkward Array, and lists of a fixed size"""
    out = ak.Array(array.tolist())
    for axis in range(1, array.ndim):
        out = ak.to_regular(out, axis=axis)
    return out


@pytest.mark.parametrize("left", SHAPES)
@pytest.mark.parametrize("right", SHAPES)
def test_like_numpy(left, right):
    letters = np.array(["a", "b", "c", "a", "a", "c", "b", "b"])
    x, y = np.resize(letters, left), np.resize(letters[::-1], right)
    try:
        expected = np.broadcast_arrays(x, y)
    except ValueError:
        with pytest.raises(ValueError, match="cannot broadcast"):
            ak.broadcast_arrays(regular(x), regular(y))
        return
    result = ak.broadcast_arrays(regular(x), regular(y))
    assert [r.to_list() for r in result] == [e.tolist() for e in expected]
    assert (regular(x) == regular(y)).to_list() == (x == y).tolist()

    # numbers and strings
    numbers = np.arange(x.size).reshape(left)
    result = ak.broadcast_arrays(ak.Array(numbers), regular(y))
    expected = np.broadcast_arrays(numbers, y)
    assert [r.to_list() for r in result] == [e.tolist() for e in expected]


def test_jagged_lists_of_the_same_length():
    strings = ak.Array(["a", "b"])
    for lists in ([["a", "b"], ["a", "b"]], [["a", "b"], ["a", "b", "c"]]):
        result = ak.broadcast_arrays(ak.Array(lists), strings)[1]
        assert result.to_list() == [["a"] * 2, ["b"] * len(lists[1])]
