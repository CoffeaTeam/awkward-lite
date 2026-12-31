# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import copy
import itertools
import pickle

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("protocol", [2, 5])
@pytest.mark.parametrize("dtype", ["datetime64[s]", "timedelta64[D]", "float64"])
def test_pickle(dtype, protocol):
    for data in (np.arange(6), np.arange(12).reshape(3, 4)[:, ::2], np.zeros((3, 0))):
        array = ak.Array(data.astype(dtype))
        result = pickle.loads(pickle.dumps(array, protocol))
        assert result.type == array.type
        assert ak.array_equal(result, array)


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle_array_builder(protocol):
    with pytest.raises(TypeError, match="cannot pickle"):
        pickle.dumps(ak.ArrayBuilder(), protocol)


def test_buffers_of_strided_arrays():
    data = np.arange(12).reshape(4, 3)[:, ::2]
    assert ak.from_buffers(*ak.to_buffers(ak.Array(data))).to_list() == data.tolist()


@pytest.mark.parametrize(
    "array",
    [
        ak.Array([[1.5], [2.5, 3.5], [], [4.5]]),
        ak.Array([[1.5, None], None, [2.5]]),
        ak.Array([1, "a", None]),
        ak.unflatten(np.arange(16).reshape(4, 4), [1, 3]),
        ak.Array(np.arange(6).reshape(3, 2)),
    ],
)
def test_loaded_and_lazy_buffers(array):
    form, length, container = ak.to_buffers(array)
    for lazy in itertools.product([False, True], repeat=len(container)):
        buffers = {
            key: (lambda x=x: x) if is_lazy else x
            for (key, x), is_lazy in zip(container.items(), lazy, strict=True)
        }
        result = ak.from_buffers(form, length, buffers)
        assert ak.from_buffers(*ak.to_buffers(result)).to_list() == array.to_list()
        assert result.to_list() == array.to_list()


def test_typetracers():
    def typetracer(array):
        return ak.Array(array.layout.to_typetracer(forget_length=True))

    strings, numbers = ak.Array(["a", "b"]), ak.Array(["1", "2"])
    records = ak.Array([{"x": 1}])
    nested = ak.to_regular(ak.Array([[True], [False]]))
    lists = ak.concatenate([ak.Array([[1, 2], [3]]), ak.Array([["a"], []])])
    empty_lists = ak.Array(np.zeros((2, 0)))
    for function, array in (
        (lambda x: x == x, strings),
        (lambda x: ak.full_like(x, "z"), strings),
        (ak.run_lengths, strings),
        (lambda x: ak.strings_astype(x, np.int64), numbers),
        (lambda x: ak.with_field(x, None, "y"), records),
        (lambda x: ak.where(x)[1], nested),
        (ak.flatten, lists),
        (lambda x: ak.cartesian([ak.Array([]), x, x], nested=[1]), empty_lists[:0]),
    ):
        result = function(typetracer(array))
        assert result.type.content == function(array).type.content


def test_copies_of_typetracers_share_the_report():
    form = ak.Array([{"x": 1.0}]).layout.form_with_key("node{id}")
    layout, report = ak.typetracer.typetracer_with_report(form)
    copy.deepcopy(ak.Array(layout)).x + 1
    assert report.data_touched == [form.content("x").form_key]


def test_loaded_virtual_buffers():
    def virtual_buffers(array):
        form, length, container = ak.to_buffers(array)
        lazy = {k: lambda v=v: v for k, v in container.items()}
        layout = ak.from_buffers(form, length, lazy).layout
        return {
            "node0-offsets": layout.offsets.data,
            "node1-data": layout.content.data,
        }

    integers, floats = ak.Array([[1, 2], [3]]), ak.Array([[1.0, 2.0], [3.0]])
    for loaded in (
        [],
        ["node0-offsets"],
        ["node1-data"],
        ["node0-offsets", "node1-data"],
    ):
        buffers = virtual_buffers(integers)
        for name in loaded:
            buffers[name].materialize()
        with pytest.raises(ValueError, match="Mismatch of dtypes"):
            ak.from_buffers(floats.layout.form_with_key("node{id}"), 2, buffers)
        form = integers.layout.form_with_key("node{id}")
        array = ak.from_buffers(form, 2, buffers)
        assert array.to_list() == integers.to_list()


@pytest.mark.parametrize("byteorder", ["<", ">"])
@pytest.mark.parametrize("loaded", [False, True])
def test_byteorder_of_virtual_buffers(loaded, byteorder):
    array = ak.Array([[1, 2], [3]])
    form, length, container = ak.to_buffers(array)
    lazy = {k: lambda v=v: v for k, v in container.items()}
    virtual = ak.from_buffers(form, length, lazy)
    if loaded:
        ak.materialize(virtual)
    buffers = ak.to_buffers(virtual, byteorder=byteorder)
    assert ak.from_buffers(*buffers, byteorder=byteorder).to_list() == array.to_list()
    # the same, but the buffers are loaded in between
    for buffer in buffers[2].values():
        np.asarray(buffer)
    assert ak.from_buffers(*buffers, byteorder=byteorder).to_list() == array.to_list()
