# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

record = ak.Array(
    [[{"x": 1.0, "y": 10.0}, {"x": 2.0, "y": 20.0}, {"x": 3.0, "y": 30.0}]]
)
new_field = ak.Array([[100.0, None, 300.0]])


def test_plain_record_keeps_the_option_on_the_new_field():
    array = record[:]
    array["r"] = new_field

    assert str(array.type) == "1 * var * {x: float64, y: float64, r: ?float64}"
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]
    assert ak.to_list(array.r) == [[100.0, None, 300.0]]


def test_masked_record_keeps_the_option_on_the_new_field():
    array = ak.mask(record, ak.Array([[True, True, True]]))
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]

    array["r"] = new_field

    assert str(array.type) == "1 * var * ?{x: float64, y: float64, r: ?float64}"
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]
    assert ak.to_list(array.r) == [[100.0, None, 300.0]]


def test_record_behind_a_nullable_index_keeps_its_own_fields():
    index = ak.pad_none(ak.Array([[0, 1, 2]]), 4, axis=1)
    index = index[ak.local_index(ak.Array([[0, 1, 2]]))]
    array = record[index]
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]

    array["r"] = new_field

    assert str(array.type) == "1 * var * ?{x: float64, y: float64, r: ?float64}"
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]
    assert ak.to_list(array.r) == [[100.0, None, 300.0]]


def test_record_behind_an_unmasked_array_keeps_its_own_fields():
    layout = record.layout
    array = ak.Array(
        ak.contents.ListOffsetArray(
            layout.offsets, ak.contents.UnmaskedArray(layout.content)
        )
    )
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]

    array["r"] = new_field

    assert str(array.type) == "1 * var * ?{x: float64, y: float64, r: ?float64}"
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]
    assert ak.to_list(array.r) == [[100.0, None, 300.0]]


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize(
    ("what", "z"),
    [
        ([None, 5], [[None, None], [5]]),
        ([None, [5]], [[None, None], [5]]),
        ([[1, None], None], [[1, None], [None]]),
        ([None, None], [[None, None], [None]]),
    ],
)
def test_missing_lists_of_the_new_field(option, what, z):
    array = ak.Array([[{"x": 1}, {"x": 2}], [{"x": 3}]])
    if option:
        array = ak.mask(array, [True, True])
    result = ak.with_field(array, what, "z")
    assert result.x.to_list() == [[1, 2], [3]]
    assert result.z.to_list() == z
    assert ak.is_valid(result)

    typetracer = ak.with_field(
        ak.Array(array.layout.to_typetracer(forget_length=True)),
        ak.Array(ak.Array(what).layout.to_typetracer(forget_length=True)),
        "z",
    )
    assert typetracer.layout.form.type == result.layout.form.type


def test_missing_regular_lists_of_the_new_field():
    array = ak.zip({"x": ak.Array(np.array([[1, 2], [3, 4]]))})
    what = ak.mask(ak.Array(np.array([[5, 6], [7, 8]])), [False, True])
    result = ak.with_field(array, what, "z")
    assert result.to_list() == [
        [{"x": 1, "z": None}, {"x": 2, "z": None}],
        [{"x": 3, "z": 7}, {"x": 4, "z": 8}],
    ]


def test_missing_regular_lists_can_have_another_size():
    array = ak.Array([[{"x": 1}], [{"x": 2}, {"x": 3}], []])
    what = ak.mask(ak.Array(np.array([[5, 6], [7, 8], [9, 0]])), [False, True, False])
    result = ak.with_field(array, what, "z")
    assert result.to_list() == [
        [{"x": 1, "z": None}],
        [{"x": 2, "z": 7}, {"x": 3, "z": 8}],
        [],
    ]


def test_missing_records_stay_missing():
    array = ak.Array([[{"x": 1}, None], None, []])
    result = ak.with_field(array, ak.Array([[None, 5], [6], None]), "z")
    assert result.to_list() == [[{"x": 1, "z": None}, None], None, []]
