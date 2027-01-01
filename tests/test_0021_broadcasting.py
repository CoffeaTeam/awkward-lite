# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("size", [2, 3])
def test_ufunc_of_lists_of_numpy_arrays(size):
    # the same data as NumpyArray, RegularArray and ListOffsetArray
    offsets = ak.index.Index64(np.array([0, 2, 4]))
    numpy = ak.contents.NumpyArray(np.arange(4 * size).reshape(4, size))
    arrays = [
        ak.Array(ak.contents.ListOffsetArray(offsets, content))
        for content in (
            numpy,
            numpy.to_RegularArray(),
            numpy.to_RegularArray().to_ListOffsetArray64(),
        )
    ]
    for other in (ak.Array([10, 20]), ak.Array([[10, 20], [30, 40]])):
        expected = (arrays[2] + other).to_list()
        assert (arrays[0] + other).to_list() == expected
        assert (arrays[1] + other).to_list() == expected


def test_lists_with_32_bit_offsets():
    layout = ak.contents.ListOffsetArray(
        ak.index.Index32(np.array([0, 2, 3], dtype=np.int32)),
        ak.contents.NumpyArray(np.array([1, 2, 3])),
    )
    array, other = ak.Array(layout), ak.Array([[30], [10, 20]])[[1, 0]]
    assert (array + other).to_list() == [[11, 22], [33]]
    assert ak.zip([array, other]).to_list() == [[(1, 10), (2, 20)], [(3, 30)]]

    strings = ak.contents.ListOffsetArray(
        ak.index.Index32(np.array([0, 1, 2, 3], dtype=np.int32)),
        ak.contents.NumpyArray(
            np.frombuffer(b"bca", dtype=np.uint8), parameters={"__array__": "char"}
        ),
        parameters={"__array__": "string"},
    )
    assert ak.sort(ak.Array(strings)).to_list() == ["a", "b", "c"]
    assert ak.argsort(ak.Array(strings)).to_list() == [2, 0, 1]


def test_mask_of_unmasked_array():
    array = ak.Array(ak.contents.UnmaskedArray(ak.contents.NumpyArray(np.arange(3))))
    assert ak.mask(array, array > 0).to_list() == [None, 1, 2]


def test_where_with_missing_records():
    x, y = ak.Array([{"x": 1}, {"x": 2}]), ak.Array([{"x": 3}, {"x": 4}])
    assert ak.where(ak.Array([True, None]), x, y).to_list() == [{"x": 1}, None]
    assert ak.where(
        [True, False], ak.Array([{}, {}]), ak.Array([{}, None])
    ).to_list() == [
        {},
        None,
    ]


def test_where_with_longer_content():
    layout = ak.contents.ByteMaskedArray(
        ak.index.Index8(np.array([1, 0])),
        ak.contents.NumpyArray(np.array([1, 2, 3])),
        valid_when=True,
    )
    assert ak.where(ak.Array([True, True]), ak.Array(layout), 9).to_list() == [1, None]


def test_broadcast_strings_with_missing_values():
    strings, others = ak.broadcast_arrays(["a", "b"], ak.Array([None, "c"]))
    assert strings.to_list() == [None, "b"]
    assert others.to_list() == [None, "c"]


def test_categorical_with_missing_values():
    index = ak.index.Index64(np.array([0, -1, 1]))
    layout = ak.contents.IndexedOptionArray(
        index,
        ak.contents.NumpyArray(np.array([10, 20])),
        parameters={"__array__": "categorical"},
    )
    assert (ak.Array(layout) + 1).to_list() == [11, None, 21]
    assert (ak.Array(layout) + ak.Array([1, 2, 3])).to_list() == [11, None, 23]

    # a missing value is not equal to anything, also if both are missing
    for equal in (
        ak.Array(layout) == ak.Array(layout)[[2, 1, 0]],
        ak.Array(layout) == [10, 10, 10],
    ):
        assert equal.to_list() == [equal[0], None, False]
        assert str(equal.type) == "3 * ?bool"


def test_statistics_with_missing_values():
    x, y = ak.Array([2, 3, 4, None]), ak.Array([2, 1.5, 1.5, -1])
    assert ak.corr(x, y) == pytest.approx(np.corrcoef([2, 3, 4], [2, 1.5, 1.5])[0, 1])
    assert ak.covar(x, y) == pytest.approx(ak.covar(x[:3], y[:3]))
    assert ak.linear_fit(x, y).slope == pytest.approx(-0.25)
    weight = ak.Array([1, 1, None, 1])
    assert ak.covar(x, y, weight=weight) == pytest.approx(ak.covar(x[:2], y[:2]))

    # y has to count once for each x
    x, y = ak.Array([[1, 2], [3.5]]), ak.Array([10, 25])
    assert ak.corr(x, y) == pytest.approx(np.corrcoef([1, 2, 3.5], [10, 10, 25])[0, 1])


def test_strings_and_regular_lists():
    strings, numbers = ak.Array(["a", "b"]), np.arange(4).reshape(2, 2)
    regular, jagged = ak.Array(numbers), ak.from_regular(numbers)
    # `ak.zip` broadcasts from the left by default
    expected = [[(0, "a"), (1, "a")], [(2, "b"), (3, "b")]]
    assert ak.zip([regular, strings]).to_list() == expected
    assert ak.zip([jagged, strings]).to_list() == expected
    # everything else from the right, if all lists are regular
    assert ak.where(regular > 1, "z", strings).to_list() == [["a", "b"], ["z", "z"]]
    assert ak.where(jagged > 1, "z", strings).to_list() == [["a", "a"], ["z", "z"]]

    missing = ak.mask(ak.Array([[1.0, 2.5], [3.0, 0.5]]), [True, False])
    result = ak.where(np.array([[False, False], [True, True]]), missing, strings)
    assert result.to_list() == [["a", "a"], [None, None]]
