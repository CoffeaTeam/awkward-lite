# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import itertools

import numpy as np
import pytest

import awkward as ak
from awkward.errors import AxisError


def test_enforce_type_keeps_all_lists():
    array = ak.Array([[], [], [], [1]])
    result = ak.enforce_type(array, "var * float64")
    assert result.to_list() == [[], [], [], [1.0]]


def test_enforce_option_type_after_a_slice():
    records = ak.Array([{"x": 1}, {"x": 2}])[[1, 0]]
    result = ak.enforce_type(records, "?{x: int64}")
    assert result.to_list() == [{"x": 2}, {"x": 1}]
    assert str(result.type) == "2 * ?{x: int64}"


def test_elements_that_are_not_visible():
    records = ak.Array(
        [{"s": "1.5", "x": [1, 2]}, {"s": "bad", "x": [3]}, {"s": "2", "x": [4, 5]}]
    )
    good = records.s != "bad"
    for array, expected in (
        (records[good], [0, 2]),
        (ak.mask(records, good), [0, None, 2]),
        (records[[2, 0]], [2, 0]),
    ):
        x = [None if i is None else records.x[i].to_list() for i in expected]
        s = [None if i is None else float(records.s[i]) for i in expected]
        for result in (
            ak.to_regular(array.x),
            ak.to_regular(array.x, axis=None),
            ak.enforce_type(array.x, "?2 * int64" if None in x else "2 * int64"),
        ):
            assert result.to_list() == x
            assert "2 * int64" in str(result.type)
        assert ak.strings_astype(array.s, np.float64).to_list() == s

    index = ak.index.Index64(np.array([0, -1, 1]))
    layout = ak.contents.IndexedOptionArray(
        index, ak.Array(["1", "bad"]).layout, parameters={"__array__": "categorical"}
    )
    assert ak.strings_astype(ak.Array(layout)[:2], np.int64).to_list() == [1, None]


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2])
def test_drop_none_is_the_same_as_a_mask(axis):
    data = [[[1, None], [None]], None, [], [None, [2]]]
    array = ak.Array(data)
    regular = ak.Array([[[1, None], [None, None]], [[2, 3], [None, 4]]])
    for x in (array, array[[3, 0, 1, 0]], array[1:], ak.to_regular(regular, axis=2)):
        expected = x[~ak.is_none(x, axis=axis)].to_list()
        assert ak.drop_none(x, axis=axis).to_list() == expected


def test_drop_none_of_records_and_unions():
    records = ak.Array([{"x": [1, None], "y": [[1, None]]}])
    assert ak.drop_none(records, axis=1).to_list() == [{"x": [1], "y": [[1, None]]}]

    union = ak.concatenate([ak.Array([None, 1]), ak.Array(["a", None])])
    for axis in (None, 0):
        assert ak.drop_none(union, axis=axis).to_list() == [1, "a"]
    for axis in (None, 1):
        lists = ak.unflatten(union, [1, 0, 3])
        assert ak.drop_none(lists, axis=axis).to_list() == [[], [], [1, "a"]]


def test_drop_none_at_different_levels():
    def drop_none(x, axis):
        # typetracers have the same type
        result = ak.drop_none(x, axis=axis)
        tracer = ak.Array(x.layout.to_typetracer(forget_length=True))
        assert ak.drop_none(tracer, axis=axis).type.content == result.type.content
        assert ak.is_valid(result)
        return result.to_list()

    # the innermost values are the numbers, also where they are next to lists
    numbers, lists = ak.Array([1, None]), ak.Array([[2, None], None, []])
    union = ak.concatenate([numbers, lists])
    assert drop_none(union, -1) == [1, [2], None, []]
    assert drop_none(union, -2) == [1, None, [2, None], []]
    assert drop_none(union, 0) == [1, [2, None], []]
    assert drop_none(union[[4, 1, 2, 0, 3]], -1) == [[], [2], 1, None]

    nested = ak.Array([[1, None, [2, None]], [None], [[None]]])
    assert drop_none(nested, -1) == [[1, [2]], [], [[]]]
    assert drop_none(ak.to_regular(nested[:, :1], axis=1), -1) == [[1], [], [[]]]

    # a record cannot lose the value of only one field
    records = ak.zip({"x": nested, "y": ak.Array([[1, None]] * 3)}, depth_limit=1)
    assert drop_none(records, -1)[0] == {"x": [1, [2]], "y": [1]}
    records = ak.zip({"x": nested, "y": ak.Array([1, None, 2])}, depth_limit=1)
    with pytest.raises(AxisError, match="different levels"):
        ak.drop_none(records, axis=-1)

    with pytest.raises(AxisError, match="exceeds the depth"):
        ak.drop_none(numbers, axis=-2)


@pytest.mark.parametrize("one", [[1, 2, 3], []])
@pytest.mark.parametrize("two", [["a", "b"], []])
def test_nested_cartesian_at_axis_0(one, two):
    arrays = [np.array(one, np.int64), ak.Array([*two, "x"])[:-1], np.array([1.1, 2.2])]
    lists = [ak.unflatten(x, [len(x)]) for x in arrays]
    for nested in ([], [0], [1], [0, 1]):
        expected = ak.cartesian(lists, axis=1, nested=nested)[0]
        assert (
            ak.cartesian(arrays, axis=0, nested=nested).to_list() == expected.to_list()
        )


def test_cartesian_with_missing_lists():
    one, two = ak.Array([[1, 2], [3]]), ak.Array([None, [4]])
    assert ak.cartesian([one, two]).to_list() == [None, [(3, 4)]]
    assert ak.cartesian([two, one]).to_list() == [None, [(4, 3)]]
    assert ak.cartesian([[one], [two]], axis=2).to_list() == [[None, [(3, 4)]]]


def test_nested_cartesian_with_missing_lists():
    # only the lists of the product that the missing list belongs to are missing
    x, y = ak.Array([[1, 2], [3]]), ak.Array([[4], None])
    z = ak.Array([["a", "b"], ["c"]])
    assert ak.cartesian([x, y], nested=True).to_list() == [[[(1, 4)], [(2, 4)]], [None]]
    assert ak.cartesian([y, x], nested=True).to_list() == [[[(4, 1), (4, 2)]], None]
    assert ak.cartesian([x, z, y], nested=True).to_list()[1] == [[None]]
    assert ak.cartesian([x, z, y], nested=[0]).to_list()[1] == [None]
    assert ak.cartesian([x, z, y], nested=[1]).to_list()[1] == [None]
    assert ak.cartesian([x, y, z], nested=[1]).to_list()[1] is None

    # so events without a list of muons keep their jets
    jet, muon = ak.unzip(ak.cartesian([x, y], nested=True))
    is_near = ak.any(abs(jet - muon) < 3, axis=2)
    assert x[~ak.fill_none(is_near, False)].to_list() == [[1], [3]]


def test_cartesian_with_missing_strings():
    numbers = ak.Array([[1, 2], [3], []])
    strings = ak.Array(["a", None, "b"])
    for x in (strings, ak.Array(strings.layout.to_ByteMaskedArray(valid_when=True))):
        assert ak.cartesian([numbers, x]).to_list() == [[(1, "a"), (2, "a")], None, []]
        assert ak.cartesian([x, numbers]).to_list() == [[("a", 1), ("a", 2)], None, []]


@pytest.mark.parametrize("axis", [1, 2])
def test_argcombinations_and_argcartesian_at_negative_axis(axis):
    array = ak.Array([[[1, 2], [3, 4]], [[5, 6, 7]], []])
    assert ak.argcombinations(array, 2, axis=axis - 3).to_list() == (
        ak.argcombinations(array, 2, axis=axis).to_list()
    )
    assert ak.argcartesian([array, array], axis=axis - 3).to_list() == (
        ak.argcartesian([array, array], axis=axis).to_list()
    )


def test_concatenate():
    numbers, unknown, strings = ak.Array([1]), ak.Array([]), ak.Array(["a"])
    assert ak.concatenate([numbers, unknown, strings]).to_list() == [1, "a"]
    lists = [ak.Array([[1]]), ak.Array([[]]), ak.Array([["a"]]), ak.Array([[2]])]
    assert ak.concatenate(lists).to_list() == [[1], [], ["a"], [2]]

    records = [ak.Array([{}, {}]), ak.Array([{}, None])]
    assert ak.concatenate(records).to_list() == [{}, {}, {}, None]

    empty = np.zeros((2, 0))
    assert ak.concatenate([empty, empty], axis=1).to_list() == [[], []]
    result = ak.concatenate([ak.Array([[1], None]), 2], axis=1)
    assert result.to_list() == [[1, 2], [2]]


def test_flatten_records_and_unions():
    records = ak.Array([[{"x": [[1, 2], [3]]}, {"x": [[4]]}], [], [{"x": [[5]]}]])
    assert ak.flatten(records, axis=-1).to_list() == [
        [{"x": [1, 2, 3]}, {"x": [4]}],
        [],
        [{"x": [5]}],
    ]
    union = ak.concatenate([ak.Array([[1, 2]]), ak.Array([{"x": [[1], [2, 3]]}])])
    with pytest.raises(ValueError, match="different levels"):
        ak.flatten(union, axis=-1)


@pytest.mark.parametrize("values", [[1, 2, None], ["a", "b", None]])
def test_run_lengths_with_missing_values(values):
    def run_lengths(x):
        return [len(list(group)) for _, group in itertools.groupby(x)]

    data = [[*x, *x[:1]] for x in itertools.product(values, repeat=3)] + [[]]
    array = ak.Array(data)
    result = ak.run_lengths(array)
    assert result.to_list() == [run_lengths(x) for x in data]
    assert ak.unflatten(array, ak.flatten(result), axis=1).to_list() == [
        [list(group) for _, group in itertools.groupby(x)] for x in data
    ]
    flat = [x for y in data for x in y]
    assert ak.run_lengths(ak.Array(flat)).to_list() == run_lengths(flat)
    assert ak.run_lengths(ak.Array([[1, 1], None])).to_list() == [[2], None]


def test_run_lengths_of_unions():
    numbers, strings = ak.Array([[[1, 1, 2]]]), ak.Array([[["a", "a"], []]])
    array = ak.concatenate([numbers, strings])
    assert ak.run_lengths(array).to_list() == [[[2, 1]], [[2], []]]
    # the numbers would get another length
    with pytest.raises(NotImplementedError):
        ak.run_lengths(ak.concatenate([ak.Array([1, 1]), numbers]))


def test_types_do_not_depend_on_the_data():
    array = ak.Array([[1, 2], [3, 4, 5]])
    for x in (array, array[[1, 0]]):
        assert str(ak.pad_none(x, 1).type) == "2 * var * ?int64"
    assert str(ak.pad_none(ak.Array([1, 2, 3]), 2, axis=0).type) == "3 * ?int64"
    assert str(ak.unflatten(np.zeros(0), 2).type) == "0 * 2 * float64"


def test_records_with_fields_at_different_levels():
    records = ak.Array([{"x": 1, "y": [1, 2]}, {"x": 2, "y": [3]}])
    with pytest.raises(AxisError, match="different levels"):
        ak.combinations(records, 2, axis=-1)
    with pytest.raises(AxisError, match="different levels"):
        ak.pad_none(records, 1, axis=-1, clip=True)
    with pytest.raises(AxisError, match="different levels"):
        ak.combinations(ak.Array([1, [2, 3], [4]]), 2, axis=-1)
    assert ak.pad_none(records, 3, axis=-1).to_list() == [
        {"x": 1, "y": [1, 2, None]},
        {"x": 2, "y": [3, None, None]},
    ]


@pytest.mark.parametrize("dtype", ["datetime64[D]", "timedelta64[s]"])
def test_min_and_max_skip_nat(dtype):
    data = np.array([3, 1, 2, 0, 5], dtype=dtype)
    data[[1, 3]] = "NaT"
    array = ak.unflatten(data, [3, 1, 1])
    assert ak.min(array, axis=None) == data[2]
    assert ak.max(array, axis=None) == data[4]
    for function, expected in ((ak.min, data[[2, 3, 4]]), (ak.max, data[[0, 3, 4]])):
        np.testing.assert_array_equal(ak.to_numpy(function(array, axis=1)), expected)
    assert ak.argmin(array, axis=1).to_list() == [2, 0, 0]
    zero = np.array(0, dtype=dtype)[()]
    result = ak.to_numpy(ak.min(array, axis=1, initial=zero, mask_identity=False))
    np.testing.assert_array_equal(result, np.zeros(3, dtype=dtype))

    # NaT as the initial value is the same as none
    result = ak.min(array, axis=1, initial=np.array("NaT", dtype)[()])
    np.testing.assert_array_equal(ak.to_numpy(result), data[[2, 3, 4]])


def test_largest_time_is_not_nat():
    largest = np.iinfo(np.int64).max
    data = np.array([largest, "NaT", largest, "NaT"], dtype="timedelta64[s]")
    array = ak.unflatten(data, [1, 2, 1, 0])
    result = ak.to_numpy(ak.min(array, axis=1, mask_identity=False))
    np.testing.assert_array_equal(result, data[[0, 0, 1, 0]])


def test_longlong():
    array = ak.unflatten(np.array([3, 1, 2], dtype=np.longlong), [2, 1])
    assert ak.sum(array, axis=1).to_list() == [4, 2]
    assert ak.sort(array, axis=1).to_list() == [[1, 3], [2]]


def test_masks_with_other_bytes():
    layout = ak.contents.ByteMaskedArray(
        ak.index.Index8(np.array([2, 0, 1])),
        ak.contents.NumpyArray(np.array([1, 2, 3])),
        valid_when=True,
    )
    array = ak.Array(layout)
    for x in (array, array + 0, array[[0, 1, 2]]):
        assert x.to_list() == [1, None, 3]
    assert array[0] == 1
    assert ak.is_none(array).to_list() == [False, True, False]


def test_lengths_of_layouts():
    lists = ak.contents.ListArray(
        ak.index.Index64(np.array([0, 2])),
        ak.index.Index64(np.array([2, 3, 5])),
        ak.contents.NumpyArray(np.arange(5)),
    )
    assert ak.num(ak.Array(lists)).to_list() == [2, 1]
    assert ak.firsts(ak.Array(lists)).to_list() == [0, 2]
    assert lists.is_equal_to(lists)

    records = ak.contents.RecordArray(
        [ak.contents.NumpyArray(np.arange(5)), ak.contents.NumpyArray(np.arange(3))],
        ["x", "y"],
    )
    assert ak.to_numpy(ak.Array(records)).tolist() == [(0, 0), (1, 1), (2, 2)]


def test_parameters_are_checked():
    with pytest.raises(TypeError, match="not allowed"):
        ak.with_parameter(ak.Array([1, 2]), "__array__", "categorical")


def test_unflatten_with_a_remainder():
    assert ak.unflatten(np.arange(4), 2).to_list() == [[0, 1], [2, 3]]
    assert ak.unflatten(np.arange(0), 0).to_list() == []
    for size in (2, 0, -1, 6):
        with pytest.raises(ValueError):
            ak.unflatten(np.arange(5), size)


def test_records_are_not_missing_if_their_fields_are():
    records = ak.Array([{"x": 1, "y": None}, {"x": 2, "y": 3}])
    for array, expected in (
        (records, [False, False]),
        (records[[1, 0]], [False, False]),
        (ak.mask(records, [True, False]), [False, True]),
        (ak.zip([records, records]), [False, False]),
        (ak.concatenate([records, ak.Array(["a"])]), [False, False, False]),
    ):
        assert ak.is_none(array).to_list() == expected
        assert ak.is_none(array[np.newaxis], axis=1).to_list() == [expected]
        assert array[~ak.is_none(array)].to_list() == (
            ak.drop_none(array, axis=0).to_list()
        )
        assert ak.singletons(array).to_list() == [
            [] if missing else [x]
            for x, missing in zip(array.to_list(), expected, strict=True)
        ]
    assert ak.is_none(records.y).to_list() == [True, False]


def test_bitmasked_arrays():
    def bitmasked(array, mask):
        mask = ak.index.Index8(np.array(mask, dtype=np.int8))
        layout = ak.contents.ByteMaskedArray(mask, array.layout, valid_when=True)
        return ak.Array(layout.to_BitMaskedArray(True, True))

    numbers = bitmasked(ak.Array([1.5, 2.5, 3.5]), [1, 0, 1])
    result = ak.enforce_type(numbers, "?float32")
    assert result.to_list() == [1.5, None, 3.5]
    assert str(result.type) == "3 * ?float32"

    lists = bitmasked(ak.Array([[1, 2], [3], [4, 5]]), [1, 0, 1])
    for result in (ak.to_regular(lists), ak.enforce_type(lists, "?2 * int64")):
        assert result.to_list() == [[1, 2], None, [4, 5]]
    strings = bitmasked(ak.Array(["1", "bad"]), [1, 0])
    assert ak.strings_astype(strings, np.int64).to_list() == [1, None]


def test_pack_union_of_categorical_array():
    index = ak.index.Index64(np.array([0, 1, 0]))
    layout = ak.contents.IndexedArray(
        index, ak.Array(["a", "b"]).layout, parameters={"__array__": "categorical"}
    )
    union = ak.concatenate([ak.Array(layout), ak.Array([1, 2])])
    packed = ak.to_packed(union[1:])
    assert packed.to_list() == ["b", "a", 1, 2]
    assert packed.type == union[1:].type
