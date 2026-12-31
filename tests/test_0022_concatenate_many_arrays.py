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


@pytest.mark.parametrize("number", [1, 70])
def test_only_offsets_are_loaded(number):
    # such as muons and electrons: the fields are only loaded when they are used
    def lazy(array, name):
        form, length, buffers = ak.to_buffers(array, form_key=f"{name}{{id}}")
        return ak.from_buffers(
            form,
            length,
            {k: lambda k=k, v=v: loaded.append(k) or v for k, v in buffers.items()},
        )

    loaded = []
    muons = ak.Array([[{"pt": 1.1, "iso": 1}], []])
    electrons = ak.Array([[], [{"pt": 2.2, "id": 2}]])
    arrays = [lazy(muons, "muons"), lazy(electrons, "electrons")] * number

    result = ak.concatenate(arrays, axis=0)
    assert loaded == []
    pt = result.pt
    assert set(loaded) == {"muons0-offsets", "electrons0-offsets"}
    assert pt.to_list() == [[1.1], [], [], [2.2]] * number

    loaded.clear()
    arrays = [lazy(muons, "muons"), lazy(electrons, "electrons")] * number
    result = ak.concatenate(arrays, axis=1)
    assert set(loaded) == {"muons0-offsets", "electrons0-offsets"}
    assert result.pt.to_list() == [[1.1] * number, [2.2] * number]
