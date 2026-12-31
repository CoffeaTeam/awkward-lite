# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import pytest

import awkward as ak


def typetracer(array):
    return ak.Array(array.layout.to_typetracer(forget_length=True))


@pytest.mark.parametrize("number", [127, 128, 129, 130, 300])
@pytest.mark.parametrize("axis", [0, 1])
def test_different_types(number, axis):
    # the tags of a union are int8, which is not enough for one tag for each array
    values = [i if i % 2 == 0 else str(i) for i in range(number)]
    arrays = [ak.Array([x] if axis == 0 else [[x], []]) for x in values]
    result = ak.concatenate(arrays, axis=axis)
    assert result.to_list() == (values if axis == 0 else [values, []])
    assert ak.is_valid(result)
    expected = ak.concatenate([typetracer(x) for x in arrays], axis=axis)
    assert result.layout.form == expected.layout.form


@pytest.mark.parametrize("number", [64, 65, 300])
def test_unions(number):
    data = [[i, str(i), None] for i in range(number)]
    arrays = [ak.Array(x[:2]) for x in data]
    result = ak.concatenate(arrays)
    assert result.to_list() == [y for x in data for y in x[:2]]
    assert str(result.type) == f"{2 * number} * union[int64, string]"
    assert ak.is_valid(result)
    expected = ak.concatenate([typetracer(x) for x in arrays])
    assert result.layout.form == expected.layout.form

    # with missing values, and with arrays that are not unions
    arrays = [ak.Array(x) for x in data] + [ak.Array([1.5]), ak.Array(["a"])]
    result = ak.concatenate(arrays)
    assert result.to_list() == [y for x in data for y in x] + [1.5, "a"]
    assert ak.is_valid(result)


def test_too_many_types():
    arrays = [ak.Array([{f"x{i}": i}]) for i in range(129)]
    assert ak.concatenate(arrays[:-1]).to_list() == [{f"x{i}": i} for i in range(128)]
    with pytest.raises(ValueError, match="more than 128 content types"):
        ak.concatenate(arrays)
