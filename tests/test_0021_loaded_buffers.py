# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE


import numpy as np
import pytest

import awkward as ak

EVENTS = ak.zip(
    {
        "jets": ak.Array(
            [
                [{"pt": 1.5, "n": [1], "s": "1"}, {"pt": 2.5, "n": [2], "s": "2"}],
                [{"pt": 3.5, "n": [3, 4], "s": "bad"}],
                [{"pt": 4.5, "n": [5], "s": "4"}, {"pt": 5.5, "n": [], "s": "5"}],
            ]
        ),
        "met": np.array([10.0, 20.0, 30.0]),
        "flags": ak.Array([[True, False], [True], [False, True]]),
    },
    depth_limit=1,
)


def loaded_by(function):
    """The names of the buffers that a function of virtual arrays loads"""
    form, length, container = ak.to_buffers(EVENTS)
    names = {}

    def name_nodes(form, name):
        names[form.form_key] = name
        if form.is_record:
            for field in form.fields:
                name_nodes(form.content(field), field)
        elif not form.is_numpy:
            name_nodes(form.content, name)

    name_nodes(form, "")
    loaded = set()

    def load(key):
        node, kind = key.rsplit("-", 1)
        loaded.add(f"{names[node]}-{kind}")
        return container[key]

    buffers = {key: lambda key=key: load(key) for key in container}
    result = function(ak.from_buffers(form, length, buffers))
    return result, loaded


def two_jets(events):
    return ak.num(events.jets) == 2


@pytest.mark.parametrize(
    "function",
    [
        lambda e: ak.to_regular(e.jets[two_jets(e)], axis=1),
        lambda e: ak.to_regular(ak.mask(e.jets, two_jets(e)), axis=1),
        lambda e: ak.drop_none(ak.mask(e.jets, two_jets(e)), axis=0),
        lambda e: ak.drop_none(e.jets, axis=1),
        lambda e: ak.singletons(ak.firsts(e.jets)),
        lambda e: ak.cartesian([ak.mask(e.jets, two_jets(e)), e.jets]),
        lambda e: ak.with_field(e.jets, [None, [1], [1, 2]], "x"),
        lambda e: ak.with_field(ak.firsts(e.jets), [None, 1, 2], "x"),
    ],
)
def test_only_offsets_of_records(function):
    _, loaded = loaded_by(function)
    assert loaded == {"jets-offsets"}


def test_only_the_fields_with_lists():
    _, loaded = loaded_by(lambda e: ak.to_regular(e[["met"]][[2, 0]], axis=None))
    assert loaded == set()
    _, loaded = loaded_by(lambda e: ak.strings_astype(e[["met", "flags"]][[2, 0]], int))
    assert loaded <= {"flags-offsets"}

    # "bad" is hidden, so only the visible strings are converted
    result, loaded = loaded_by(
        lambda e: ak.strings_astype(ak.mask(e.jets, two_jets(e)), int)
    )
    assert result.s.to_list() == [[1, 2], None, [4, 5]]
    assert "pt-data" not in loaded
    assert "n-data" not in loaded


@pytest.mark.parametrize("regular", [False, True])
def test_where_without_missing_lists(regular):
    def unmasked(array):
        return ak.Array(ak.contents.UnmaskedArray(array.layout))

    def function(e):
        lists = ak.to_regular(e.jets[two_jets(e)], axis=1) if regular else e.jets
        flags = e.flags[two_jets(e)] if regular else e.flags
        return ak.where(unmasked(flags), unmasked(lists), lists)

    result, loaded = loaded_by(function)
    assert "pt-data" not in loaded
    assert "s-data" not in loaded
    expected = EVENTS.jets[two_jets(EVENTS)] if regular else EVENTS.jets
    assert result.to_list() == expected.to_list()


@pytest.mark.parametrize("option", [False, True])
def test_enforce_type_of_one_field(option):
    def function(e):
        records = e[["flags", "met"]]
        if option:
            records = ak.mask(records, [True, False, True])
        else:
            records = records[[0, 2]]
        type_ = "{flags: 2 * bool, met: float64}"
        return ak.enforce_type(records, "?" + type_ if option else type_)

    result, loaded = loaded_by(function)
    assert loaded == {"flags-offsets", "flags-data"}
    assert result.flags[0].to_list() == [True, False]
    assert result.met[-1] == 30


def test_option_types_without_missing_values():
    def nullable(e):
        layout = ak.to_layout(e.jets.pt)
        content = ak.contents.UnmaskedArray(layout.content)
        return ak.Array(layout.copy(content=content))

    for axis in (None, 1):
        result, loaded = loaded_by(lambda e, a=axis: ak.drop_none(nullable(e), axis=a))
        assert loaded == {"jets-offsets"}
        assert str(result.type) == "3 * var * float64"
        assert result.to_list() == EVENTS.jets.pt.to_list()

    records = EVENTS[["flags", "met"]]
    result, loaded = loaded_by(
        lambda e: ak.drop_none(
            ak.mask(e[["flags", "met"]], [True, False, True]), axis=0
        )
    )
    assert loaded == set()
    assert result.to_list() == records[[0, 2]].to_list()

    def with_regular_flags(e):
        layout = ak.contents.UnmaskedArray(ak.to_layout(e[["met", "flags"]][:1]))
        return ak.enforce_type(layout, "?{met: float64, flags: 2 * bool}")

    result, loaded = loaded_by(with_regular_flags)
    assert loaded == {"flags-offsets"}
    assert result.to_list() == EVENTS[["met", "flags"]][:1].to_list()


def test_pad_none_of_missing_values_in_long_lists():
    content = ak.contents.ByteMaskedArray(
        ak.index.Index8([1, 0, 1]), ak.contents.NumpyArray([1, 2, 3]), valid_when=True
    )
    layout = ak.contents.ListArray(
        ak.index.Index64([1, 0]), ak.index.Index64([3, 1]), content
    )
    form, length, container = ak.to_buffers(layout)
    loaded = []

    def load(name):
        loaded.append(name)
        return container[name]

    virtual = {name: lambda name=name: load(name) for name in container}
    result = ak.pad_none(ak.from_buffers(form, length, virtual), 0)
    assert not any(name.endswith("mask") for name in loaded)
    assert result.to_list() == [[None, 3], [1]]


@pytest.mark.parametrize("function", [ak.is_none, ak.singletons])
def test_records_do_not_need_the_bit_masks_of_their_fields(function):
    x = ak.contents.BitMaskedArray(
        ak.index.IndexU8([1]), ak.contents.NumpyArray([1, 2]), True, 2, True
    )
    form, length, container = ak.to_buffers(ak.Array({"x": ak.Array(x)}))
    loaded = []

    def load(name):
        loaded.append(name)
        return container[name]

    virtual = {name: lambda name=name: load(name) for name in container}
    function(ak.from_buffers(form, length, virtual))
    assert loaded == []
