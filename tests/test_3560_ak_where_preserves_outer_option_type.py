# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak


def test_issue_example():
    condition = ak.Array([None, [True], None, [False]])
    y = ak.Array([None, [1], None, [2]])
    z = ak.Array([10, 11, 12, 13])

    result = ak.where(condition, y, z)
    assert result.tolist() == [None, [1], None, [13]]
    assert str(result.type) == "4 * option[var * ?int64]"


def test_numpy():
    # a missing list in x or y is like a list of missing values
    condition = np.array([[True, True], [False, False], [True, False], [False, True]])
    x = np.ma.array(np.arange(8).reshape(4, 2), mask=[[0, 0], [1, 1], [1, 1], [0, 0]])
    y = np.ma.array(10 + x.data, mask=[[0, 0], [0, 0], [0, 0], [1, 1]])
    expected = np.ma.where(condition, x, y).tolist()
    assert expected == [[0, 1], [12, 13], [None, 15], [None, 7]]

    ak_x = ak.Array([[0, 1], None, None, [6, 7]])
    ak_y = ak.Array([[10, 11], [12, 13], [14, 15], None])
    for regular in (False, True):
        if regular:
            ak_x, ak_y = ak.to_regular(ak_x), ak.to_regular(ak_y)
        for c in (ak.Array(condition), ak.Array(condition.tolist())):
            assert ak.where(c, ak_x, ak_y).tolist() == expected


@pytest.mark.parametrize(
    "columns", [(3, 3, 3), (1, 3, 3), (3, 1, 3), (1, 1, 3), (1, 3, 1)]
)
def test_numpy_broadcasting(columns):
    # a missing list of a fixed size has as many missing values
    def array(numbers, missing):
        mask = np.repeat(missing, numbers.shape[1]).reshape(numbers.shape)
        lists = ak.mask(ak.Array(numbers), np.logical_not(missing))
        return np.ma.array(numbers, mask=mask), (lists, lists[[2, 1, 0]][[2, 1, 0]])

    size_c, size_x, size_y = columns
    condition = np.arange(3 * size_c).reshape(3, size_c) % 2 == 0
    x, ak_xs = array(np.arange(3 * size_x).reshape(3, size_x), [False, True, False])
    y, ak_ys = array(10 + np.arange(3 * size_y).reshape(3, size_y), [True, True, False])
    expected = np.ma.where(condition, x, y)
    for ak_x in ak_xs:
        for ak_y in ak_ys:
            result = ak.where(ak.Array(condition), ak_x, ak_y)
            assert result.to_list() == expected.tolist()
            assert str(result.type) == f"3 * 3 * ?{x.dtype}"
            tracers = [
                ak.Array(z.layout.to_typetracer(forget_length=True))
                for z in (ak.Array(condition), ak_x, ak_y)
            ]
            assert ak.where(*tracers).layout.form == result.layout.form


def test_missing_list_in_alternative():
    condition = ak.Array([[True, False], [True], [False], []])
    x = ak.Array([[1, 2], None, [3], None])
    y = ak.Array([[10, 20], [30], None, None])

    result = ak.where(condition, x, y)
    assert result.tolist() == [[1, 20], [None], [None], []]
    assert str(result.type) == "4 * var * ?int64"

    # the condition is broadcast, too
    result = ak.where(
        ak.Array(np.array([[True], [False]])), ak.Array([None, [1, 2]]), 0
    )
    assert result.tolist() == [[None], [0, 0]]
    y = ak.Array([[1, 2, 3], [4, 5]])
    result = ak.where(ak.Array(np.array([[True], [False]])), ak.Array([None, None]), y)
    assert result.tolist() == [[None, None, None], [4, 5]]


def test_condition_for_each_event():
    # a missing list is as long as the lists of the other array
    x = ak.Array([[1, 2, 3], [4], [5, 6]])
    missing = ak.mask(x, [False, True, False])
    events = np.array([True, True, False])
    for c in (events[:, np.newaxis], ak.broadcast_arrays(events, x)[0]):
        assert ak.where(c, missing, x * 10).to_list() == [[None] * 3, [4], [50, 60]]
        assert ak.where(c, x, missing).to_list() == [[1, 2, 3], [4], [None, None]]


def test_deeper_lists():
    condition = ak.Array([[[True, False], [False]], [[True]], [[False, True]]])
    x = ak.Array([[[1, 2], None], None, [[3, 4]]])
    y = ak.Array([[[5, 6], [7]], [[8]], None])
    result = ak.where(condition, x, y)
    assert result.tolist() == [[[1, 6], [7]], [[None]], [[None, 4]]]


def test_missing_scalar():
    # it is broadcast to the elements, of which only the selected ones count
    condition = ak.Array([[True, False], [False], []])
    result = ak.where(condition, ak.Array([1, None, None]), 0)
    assert result.tolist() == [[1, 0], [0], []]
    assert str(result.type) == "3 * var * ?int64"


def test_flat_condition_with_option_type():
    x, y = ak.Array([[1], None, [3]]), ak.Array([[7], [8], [9]])
    assert ak.where(ak.Array([True, False, None]), x, y).tolist() == [[1], [8], None]


def test_innermost_selection_unchanged():
    # #3098: a missing value that is not selected does not mask the result.
    condition = ak.Array([[True, False, None], [False]])
    x = ak.Array([[1, None, 3], [None]])
    y = ak.Array([[None, 5, 6], [7]])
    result = ak.where(condition, x, y)
    assert result.tolist() == [[1, 5, None], [7]]
    assert str(result.type) == "2 * var * ?int64"


def test_typetracer():
    condition = ak.Array([None, [True], None, [False]])
    y = ak.Array([None, [1], None, [2]])
    z = ak.Array([10, 11, 12, 13])
    expected = ak.where(condition, y, z)
    result = ak.where(
        ak.to_backend(condition, "typetracer"),
        ak.to_backend(y, "typetracer"),
        ak.to_backend(z, "typetracer"),
    )
    assert result.layout.form == expected.layout.form
    assert str(result.type) == "4 * option[var * ?int64]"


def test_condition_depth():
    x = ak.Array([[1, 2], None])
    y = ak.Array([[10, 11], [12, 13]])
    for condition in ([True, False], [[True, True], [False, False]]):
        result = ak.where(ak.Array(condition), x, y)
        assert result.tolist() == [[1, 2], [12, 13]]


def test_one_value_for_each_list():
    x = ak.Array([[50, 20], [30], []])
    largest = ak.max(ak.mask(x, [True, False, True]), axis=1, keepdims=True)
    assert ak.where(x > 25, x, largest).to_list() == [[50, 50], [30], []]
    assert ak.where(x > 35, x, largest).to_list() == [[50, 50], [None], []]

    records = ak.with_field(ak.zip({"x": x}), largest, "y")
    assert records.x.to_list() == x.to_list()
    assert records.y.to_list() == [[50, 50], [None], []]


def test_missing_lists_with_and_without_a_fixed_size():
    x = ak.Array([None, [1, 2]])
    y = ak.mask(ak.Array(np.array([[7, 8], [3, 4]])), [False, True])
    condition = np.array([[True], [False]])
    assert ak.where(condition, x, y).to_list() == [[None, None], [3, 4]]
    assert ak.where(condition, y, x).to_list() == [[None, None], [1, 2]]


def test_missing_lists_of_categorical_strings():
    pytest.importorskip("pyarrow")
    strings = ak.str.to_categorical(ak.Array(["a", "b", "a"]))
    x = ak.mask(ak.unflatten(strings, [2, 1]), [True, False])
    condition = ak.Array([[True, False], [True]])
    assert ak.where(condition, x, x).to_list() == [["a", "b"], [None]]
    assert ak.where(condition, x, "c").to_list() == [["a", "c"], [None]]


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.bool_])
@pytest.mark.parametrize("kind", ["indexed", "byte", "bit", "empty", "unmasked"])
def test_numbers_with_missing_values(kind, dtype):
    x = ak.contents.NumpyArray(np.array([1, 0, 3, 4], dtype=dtype))
    y = ak.contents.NumpyArray(np.array([5, 6, 7, 8]))
    mask = ak.index.Index8([1, 0, 0, 1])
    valid = [True, False, False, True]
    if kind == "indexed":
        x = ak.contents.IndexedOptionArray(ak.index.Index64([0, -1, -3, 3]), x)
    elif kind == "byte":
        x = ak.contents.ByteMaskedArray(mask, x, valid_when=True)
    elif kind == "bit":
        x = ak.contents.ByteMaskedArray(mask, x, valid_when=True)
        x = x.to_BitMaskedArray(valid_when=False, lsb_order=True)
    elif kind == "empty":
        x = ak.contents.IndexedOptionArray(ak.index.Index64([-1] * 4), x[:0])
        valid = [False] * 4
    elif kind == "unmasked":
        x = ak.contents.UnmaskedArray(x)
        valid = [True] * 4

    condition = np.array([True, True, False, False])
    values = np.array([1, 0, 3, 4], dtype=dtype).tolist()
    x_list = [v if i else None for v, i in zip(values, valid, strict=True)]
    y_list = [5, 6, 7, 8]
    for one, two, expected in (
        (x, y, [*x_list[:2], *y_list[2:]]),
        (y, x, [*y_list[:2], *x_list[2:]]),
        (x, x, x_list),
        (x, 9, [*x_list[:2], 9, 9]),
    ):
        result = ak.where(condition, one, two)
        assert result.to_list() == expected
        typetracer = ak.where(
            ak.Array(ak.to_layout(condition).to_typetracer(forget_length=True)),
            *(
                z if z == 9 else ak.Array(z.to_typetracer(forget_length=True))
                for z in (one, two)
            ),
        )
        assert typetracer.layout.form == result.layout.form
