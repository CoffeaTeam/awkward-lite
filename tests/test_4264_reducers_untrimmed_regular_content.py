# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

lists = ak.contents.ListOffsetArray(
    ak.index.Index64([0, 2, 3, 6]), ak.contents.NumpyArray(np.arange(6))
)
option = ak.contents.IndexedOptionArray(ak.index.Index64([0, -1, 2]), lists)


@pytest.mark.parametrize("reducer", [ak.sum, ak.max, ak.argmin, ak.count])
@pytest.mark.parametrize(
    "layout",
    [
        ak.contents.RegularArray(lists, 2),
        ak.contents.RegularArray(option, 2),
        ak.contents.RegularArray(lists, 0, zeros_length=2),
    ],
)
def test(layout, reducer):
    array = ak.Array(layout)
    for axis in (0, 1, 2):
        result = reducer(array, axis=axis)
        expected = reducer(ak.to_packed(array), axis=axis)
        assert result.to_list() == expected.to_list()
        assert result.type == expected.type
