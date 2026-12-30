# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

import awkward as ak


def test_subclass_with_overloads():
    class Overloads(ak.Array):
        def __awkward_function__(self, func, array_likes, args, kwargs):
            return func.__name__

    array = ak.Array([[1, 2], [3]])
    assert ak.num(array).to_list() == [2, 1]
    overloads = ak.Array(array.layout, behavior={"o": Overloads})
    assert ak.num(overloads).to_list() == [2, 1]
    assert ak.num(ak.with_parameter(overloads, "__list__", "o")) == "num"
