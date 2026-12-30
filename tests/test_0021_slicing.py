# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


def test_missing_values_at_two_levels():
    array = ak.Array([[[1, 2], [3]], [[4, 5], [6]]])
    assert array[ak.Array([None, [[0, 1], None]])].to_list() == [None, [[4, 5], None]]
    assert array[ak.Array([None, [[1], [0]]])].to_list() == [None, [[5], [6]]]
    assert array[ak.Array([None, [[True, False], None]])].to_list() == [
        None,
        [[4], None],
    ]
    # the lists of the slice have to match, also if some of them are missing
    with pytest.raises(IndexError):
        ak.Array([[[1], [2], [3]], [[4], [5]]])[ak.Array([[[0], None], [[0], [0]]])]


def test_three_arrays_after_a_slice():
    array = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
    where = (slice(None), [0, 2, 1, 0, 2], [3, 0, 1, 1, 2], [4, 0, 2, 1, 1])
    for x in (ak.Array(array), ak.to_regular(array), ak.from_regular(array, axis=None)):
        assert x[where].to_list() == array[where].tolist()


@pytest.mark.parametrize("items", [(1,), (1, 1), (1, slice(None)), ()])
def test_two_dimensional_array_after_a_slice(items):
    array = np.arange(4 * 3 * 2 * 5).reshape(4, 3, 2, 5)
    where = (slice(1, None), np.array([[0, 1], [2, 0], [1, 1]]), *items)
    for x in (ak.Array(array), ak.from_regular(array, axis=None)):
        assert x[where].to_list() == array[where].tolist()


@pytest.mark.parametrize("shape", [(2, 0), (0, 2), (2, 3, 0)])
def test_empty_multidimensional_array(shape):
    array, index = np.zeros((4, 3, 2)), np.zeros(shape, dtype=np.int64)
    for x in (ak.Array(array), ak.from_regular(array, axis=None)):
        for where in (index, (slice(None), index), (slice(None), index, 0)):
            assert x[where].to_list() == array[where].tolist()


def test_arrays_in_lists_of_numpy_arrays():
    data = np.arange(12).reshape(6, 2)
    offsets = ak.index.Index64(np.array([0, 3, 6]))
    layout = ak.contents.ListOffsetArray(offsets, ak.contents.NumpyArray(data))
    expected = data.reshape(2, 3, 2)
    for where in ((0, [1]), ([0, 2], [0, 1]), ([2, 1, 0], 1), (slice(1, None), [1, 0])):
        assert ak.Array(layout)[(slice(None), *where)].to_list() == (
            expected[(slice(None), *where)].tolist()
        )
    result = ak.Array(expected)[:, :, ak.Array([1, None])]
    assert result.to_list() == [[[x[1], None] for x in y] for y in expected.tolist()]


def test_empty_option_type_index():
    index = ak.Array([0, None])
    assert ak.Array([[1], [2]])[:, index[:0]].to_list() == [[], []]
    records = ak.Array([[{"x": 1}], [{"x": 2}]])
    assert records[:0, index].to_list() == []


def test_jagged_slice_after_a_slice():
    array = np.arange(4 * 3 * 2).reshape(4, 3, 2)
    where = [[0, 1], [], [1]]
    expected = [[row[i][where[i]].tolist() for i in range(3)] for row in array[1:]]
    for x in (ak.Array(array), ak.to_regular(array), ak.from_regular(array, axis=2)):
        assert x[1:, where].to_list() == expected


def test_masks_of_wrong_length():
    flat, regular = ak.Array([1, 2, 3]), np.arange(6).reshape(2, 3)
    jagged = ak.Array([[1, 2, 3], [], [4, 5]])
    for array, where in (
        (flat, np.array([True, False])),
        (flat, np.array([True, False, True, False])),
        (regular, (slice(None), np.array([True, False]))),
        (regular, np.array([[True, False], [True, False]])),
        (ak.to_regular(regular), (slice(None), np.array([True, False]))),
        (jagged, (slice(None), np.array([True, False]))),
        (jagged, ak.Array([[True, False], [], [True, True]])),
        (jagged, ak.Array([[True, False, True], [True], [True, True]])),
        (flat, ak.Array([True, None])),
        (regular, (slice(None), ak.Array([True, None]))),
        (jagged, ak.Array([[False, True, True], [None], [None, True]])),
        (jagged, ak.Array([[False, None], [], [None, True]])),
    ):
        with pytest.raises(IndexError):
            ak.Array(array)[where]

    # an empty array selects nothing, as in NumPy, and None is passed through
    assert flat[np.array([], dtype=np.bool_)].to_list() == []
    assert flat[ak.Array([True, None, False])].to_list() == [1, None]
    assert jagged[ak.Array([[False, True, None], [], None])].to_list() == [
        [2, None],
        [],
        None,
    ]


def test_sliced_option_type_slices():
    array = ak.Array([[1, None, 3], [4, 5], [6]])
    mask = array > 1
    index = ak.Array([[0, None], [1], [None, 0]])
    for where in (slice(1, None), slice(None, 2), slice(1, 2)):
        assert array[where][mask[where]].to_list() == array[mask][where].to_list()
        assert array[where][index[where]].to_list() == array[index][where].to_list()


def test_negative_index_with_longer_content():
    layout = ak.contents.ByteMaskedArray(
        ak.index.Index8(np.array([1, 0, 1])),
        ak.contents.NumpyArray(np.array([1, 2, 3, 100])),
        valid_when=True,
    )
    assert ak.Array(layout)[[-1, -2]].to_list() == [3, None]


def test_records():
    records = ak.Array([{}, {}])
    assert records[:, 0].to_list() == [{}, {}]

    records = ak.Array([{"x": 1}, {"x": 2}])
    for forget_length in (False, True):
        typetracer = ak.Array(records.layout.to_typetracer(forget_length))
        assert typetracer[-1].type == records[-1].type


def test_missing_list_with_named_axis():
    array = ak.with_named_axis(ak.Array([[1, 2], None]), ("a", "b"))
    assert array[1] is None


def test_typetracer_reports_the_mask():
    array = ak.Array({"x": [[1.0, 2.0], []], "mask": [[True, False], []]})
    form = array.layout.form_with_key("node{id}")
    layout, report = ak.typetracer.typetracer_with_report(form)
    array = ak.Array(layout)
    array.x[array["mask"]]
    assert form.content("mask").content.form_key in report.data_touched
