# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak


def test_field_keeps_behavior_attrs_and_doc():
    class Points(ak.Array):
        pass

    behavior = {("*", "point"): Points}
    points = ak.with_name([[{"x": 1}], []], "point")
    points = ak.with_parameter(points, "__doc__", "some points")
    array = ak.Array(
        ak.zip({"p": points, "n": [1, 2]}, depth_limit=1).layout,
        behavior=behavior,
        attrs={"a": 1},
    )
    for out in (array.p, array["p"]):
        assert type(out) is Points
        assert out.behavior is behavior
        assert out.attrs == {"a": 1}
        assert out.attrs is not array.attrs
        assert out.__doc__ == "some points"
        assert out.x.to_list() == [[1], []]
    assert type(array.n) is ak.Array


def test_field_keeps_named_axis():
    array = ak.with_named_axis(ak.Array([[{"x": 1}], []]), ("events", "points"))
    assert array.x.named_axis == {"events": 0, "points": 1}


def test_missing_field():
    array = ak.Array([{"x": 1}])
    with pytest.raises(ak.errors.FieldNotFoundError, match="no field 'y'") as err:
        array["y"]
    assert "attempting to slice" in "".join(err.value.__notes__)
    with pytest.raises(AttributeError, match="no field named 'y'"):
        array.y  # noqa: B018


def test_wrong_attrs():
    with pytest.raises(TypeError, match="attrs must be None or a mapping"):
        ak.num(ak.Array([[1]]), attrs=[1])


def test_subclass_with_overloads():
    class Overloads(ak.Array):
        def __awkward_function__(self, func, array_likes, args, kwargs):
            return func.__name__

    array = ak.Array([[1, 2], [3]])
    assert ak.num(array).to_list() == [2, 1]
    overloads = ak.Array(array.layout, behavior={"o": Overloads})
    assert ak.num(overloads).to_list() == [2, 1]
    assert ak.num(ak.with_parameter(overloads, "__list__", "o")) == "num"
