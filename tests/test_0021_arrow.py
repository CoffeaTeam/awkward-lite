# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

pa = pytest.importorskip("pyarrow")


def test_strided_arrays():
    data = np.arange(12).reshape(6, 2)
    assert ak.to_arrow(ak.Array(data[::2, 0])).to_pylist() == [0, 4, 8]
    assert ak.to_arrow(ak.Array(data[:, ::2])).to_pylist() == data[:, ::2].tolist()


@pytest.mark.parametrize(
    "array",
    [
        ak.Array(["a", None])[1:],
        ak.Array([[1], None])[1:],
        ak.Array([{"x": 1}, None])[1:],
        ak.Array([[1], None, [2]])[1:2],
    ],
)
def test_only_missing_values(array):
    array = ak.to_packed(array)
    result = ak.from_arrow(ak.to_arrow(array))
    assert result.to_list() == [None]
    assert result.type == array.type


def test_nulls():
    for type_ in (pa.int64(), pa.list_(pa.int64()), pa.large_list(pa.string())):
        assert ak.from_arrow(pa.nulls(3, type_)).to_list() == [None, None, None]


@pytest.mark.parametrize(
    "content",
    [
        ak.contents.RegularArray(ak.contents.EmptyArray(), 2),
        ak.contents.RegularArray(
            ak.contents.RegularArray(ak.contents.EmptyArray(), 2), 1
        ),
        ak.contents.RecordArray(
            [ak.contents.RegularArray(ak.contents.EmptyArray(), 2)], ["x"]
        ),
    ],
)
def test_only_missing_values_of_unknown_type(content):
    index = ak.index.Index64(np.array([-1, -1, -1]))
    array = ak.Array(ak.contents.IndexedOptionArray(index, content))
    arrow = ak.to_arrow(array)
    for x, length in ((arrow, 3), (arrow[1:], 2)):
        result = ak.from_arrow(x)
        assert result.to_list() == [None] * length
        assert result.type.content == array.type.content


def test_masked_regular_array():
    content = ak.contents.RegularArray(ak.contents.NumpyArray(np.arange(8)), 2)
    mask = ak.index.Index8(np.array([1, 0, 1]))
    array = ak.Array(ak.contents.ByteMaskedArray(mask, content, valid_when=True))
    assert ak.from_arrow(ak.to_arrow(array)).to_list() == [[0, 1], None, [4, 5]]


def test_lists_of_size_zero():
    assert ak.from_arrow(ak.to_arrow(ak.Array(np.zeros((3, 0))))).to_list() == [[]] * 3
    lists = pa.array([[]] * 4, pa.list_(pa.int64(), 0))
    assert ak.from_arrow(lists[1:]).to_list() == [[]] * 3


def test_table_without_type():
    table = ak.to_arrow_table(ak.Array([]), extensionarray=False)
    assert ak.from_arrow(table).to_list() == []


def test_join_missing_strings():
    strings = ak.Array([["a", "b"], ["c", None], None])
    assert ak.str.join(strings, "-").to_list() == ["a-b", None, None]
    separators = ak.Array(["-", None])
    assert ak.str.join(ak.Array([["a", "b"], ["c"]]), separators).to_list() == [
        "a-b",
        None,
    ]
