# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak


@pytest.mark.parametrize(
    "rows, expected",
    [
        ([[1, 1, None], [2]], [[1, None], [2]]),
        ([[None, 1], [2, 3]], [[1, None], [2, 3]]),
        ([[1, 2], [], [3, None, None]], [[1, 2], [], [3, None]]),
        ([[None], [None, None]], [[None], [None]]),
        ([[], [None]], [[], [None]]),
        ([[[1, 1, None], [2]], [[3, None]]], [[[1, None], [2]], [[3, None]]]),
        (["a", None, "a", "b"], ["a", "b", None]),
    ],
)
def test(rows, expected):
    # as integers also if there are only missing values
    layout = ak.values_astype(ak.Array(rows), "int64").layout
    assert ak._do.unique(layout, axis=-1).to_list() == expected


def test_typetracer():
    layout = ak.Array([[1, 1, None], [2]]).layout
    expected = ak._do.unique(layout, axis=-1).form
    assert ak._do.unique(layout.to_typetracer(True), axis=-1).form == expected
