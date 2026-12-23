# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize(
    "array",
    [
        ak.Array(["abc", None, "d"]),
        ak.Array([None, "b", None, "a"]),
        ak.Array([b"abc", None, b"d"]),
        ak.Array([["d", None, "a"], [], ["c"], [None, "b", None, "a"]]),
    ],
)
def test_argsort_strings_with_missing_values(array, ascending):
    positions = ak.argsort(array, ascending=ascending)
    assert array[positions].to_list() == ak.sort(array, ascending=ascending).to_list()


def test_argsort_strings_with_missing_values_positions():
    assert ak.argsort(ak.Array(["abc", None, "d"])).to_list() == [0, 2, 1]
    assert ak.argsort(ak.Array(["abc", None, "d"]), ascending=False).to_list() == [
        2,
        0,
        1,
    ]
    assert ak.argsort(ak.Array([3, None, 1])).to_list() == [2, 0, 1]


@pytest.mark.parametrize(
    "array,expected",
    [
        (ak.Array(["abc", "d"]), "abc"),
        (ak.Array([b"abc", b"d"]), b"abc"),
        (ak.Array([None, "d"]), None),
        (ak.Array(["abc"])[:0], None),
    ],
)
def test_firsts_axis0_strings(array, expected):
    assert ak.firsts(array, axis=0) == expected
    assert ak.firsts(array, axis=0, highlevel=False) == expected


def test_firsts_axis0_unchanged():
    assert ak.firsts(ak.Array([1, 2]), axis=0) == 1
    assert ak.firsts(ak.Array([["abc", "d"], []]), axis=1).to_list() == ["abc", None]


@pytest.mark.parametrize("where", [ak.where, np.where])
def test_where_string_scalar(where):
    condition = ak.Array([True, False, True])
    strings = ak.Array(["ab", "c", "de"])

    out = where(condition, strings, "z")
    assert out.to_list() == ["ab", "z", "de"]
    assert str(out.type) == "3 * string"

    out = where(condition, "z", strings)
    assert out.to_list() == ["z", "c", "z"]
    assert str(out.type) == "3 * string"

    out = where(condition, "x", "y")
    assert out.to_list() == ["x", "y", "x"]
    assert str(out.type) == "3 * string"


def test_where_string_scalar_other_layouts():
    condition = ak.Array([True, False, True])
    out = ak.where(condition, ak.Array([b"a", b"b", b"c"]), b"z")
    assert out.to_list() == [b"a", b"z", b"c"]
    assert str(out.type) == "3 * bytes"

    out = ak.where(condition, ak.Array(["a", None, "b"]), "z")
    assert out.to_list() == ["a", "z", "b"]
    assert str(out.type) == "3 * ?string"

    out = ak.where(
        ak.Array([[True, False], [False]]), ak.Array([["a", "b"], ["c"]]), "z"
    )
    assert out.to_list() == [["a", "z"], ["z"]]
    assert str(out.type) == "2 * var * string"

    out = ak.where(
        ak.to_backend(condition, "typetracer"),
        ak.to_backend(ak.Array(["ab", "c", "de"]), "typetracer"),
        "z",
    )
    assert str(out.type) == "3 * string"


def test_where_numbers_unchanged():
    condition = ak.Array([True, False, True])
    out = ak.where(condition, ak.Array([1.5, 2.5, 3.5]), 0)
    assert out.to_list() == [1.5, 0.0, 3.5]
    assert str(out.type) == "3 * float64"
    assert ak.where(condition, ak.Array(["ab", "c", "de"]), 1).to_list() == [
        "ab",
        1,
        "de",
    ]
