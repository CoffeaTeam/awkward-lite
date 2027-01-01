# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest

import awkward as ak
from awkward._backends.numpy import NumpyBackend
from awkward._backends.typetracer import TypeTracerBackend
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import TypeTracerArray
from awkward._nplikes.virtual import VirtualNDArray
from awkward._singleton import PrivateSingleton

numpy = Numpy.instance()


def index64(*values):
    return ak.index.Index64(np.array(values, dtype=np.int64))


def index8(*values):
    return ak.index.Index8(np.array(values, dtype=np.int8))


def layouts():
    x = ak.contents.NumpyArray(np.arange(6) * 1.1)
    strings = ak.to_layout(["one", "two", ""])
    return {
        "NumpyArray": ak.contents.NumpyArray(
            np.arange(12).reshape(3, 4), parameters={"a": [1, {"b": None}]}
        ),
        "EmptyArray": ak.contents.EmptyArray(),
        "RegularArray": ak.contents.RegularArray(x, 4),
        "RegularArray of size 0": ak.contents.RegularArray(x, 0, zeros_length=5),
        "ListArray": ak.contents.ListArray(index64(0, 3), index64(2, 6), x),
        "ListOffsetArray": ak.contents.ListOffsetArray(index64(0, 2, 2, 6), x),
        "IndexedArray": ak.contents.IndexedArray(index64(3, 1, 0), x),
        "IndexedOptionArray": ak.contents.IndexedOptionArray(index64(3, -1, 0), x),
        "ByteMaskedArray": ak.contents.ByteMaskedArray(index8(1, 0, 1), x, True),
        "BitMaskedArray": ak.contents.BitMaskedArray(
            ak.index.IndexU8(np.array([5], np.uint8)), x, True, 5, False
        ),
        "UnmaskedArray": ak.contents.UnmaskedArray(x),
        "RecordArray": ak.contents.RecordArray([x, strings], ["x", "y"], length=2),
        "RecordArray without fields": ak.contents.RecordArray([], None, length=7),
        "UnionArray": ak.contents.UnionArray(
            index8(0, 1, 0), index64(0, 0, 1), [x, strings]
        ),
        "strings": strings,
    }


def with_report(layout):
    return ak.typetracer.typetracer_with_report(
        layout.form_with_key("node{id}"), buffer_key="{form_key}-{attribute}"
    )


def round_trips(x):
    for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
        yield pickle.loads(pickle.dumps(x, protocol))
    buffers = []
    pickled = pickle.dumps(x, 5, buffer_callback=buffers.append)
    yield pickle.loads(pickled, buffers=buffers)
    # what comes from a network or a file may be read-only
    yield pickle.loads(pickled, buffers=[bytes(b.raw()) for b in buffers])


@pytest.mark.parametrize("name", layouts())
def test_layouts(name):
    layout = layouts()[name]
    for out in round_trips(layout):
        assert type(out) is type(layout)
        assert out.form == layout.form
        assert out.length == layout.length
        assert out.to_list() == layout.to_list()
        assert out[1:].to_list() == layout[1:].to_list()
        assert out.backend is layout.backend


@pytest.mark.parametrize("forget_length", [False, True])
@pytest.mark.parametrize("name", layouts())
def test_typetracers(name, forget_length):
    layout = layouts()[name].to_typetracer(forget_length=forget_length)
    for out in round_trips(layout):
        assert type(out) is type(layout)
        assert out.form == layout.form
        assert (out.length is unknown_length) == (layout.length is unknown_length)
        assert out.length is unknown_length or out.length == layout.length
        assert out.backend is TypeTracerBackend.instance()


@pytest.mark.parametrize("name", layouts())
def test_loading_touches_nothing(name):
    layout, report = with_report(layouts()[name])
    for loaded_layout, loaded_report in round_trips((layout, report)):
        assert type(loaded_layout) is type(layout)
        assert loaded_report.shape_touched == loaded_report.data_touched == []
    assert report.shape_touched == report.data_touched == []


def test_loaded_typetracers_share_their_report():
    pickled = pickle.dumps(with_report(layouts()["RecordArray"]))
    layout, report = pickle.loads(pickled)
    assert layout.content("y").offsets.data.report is report
    ak.num(layout["y"], axis=0)
    ak.sum(layout["x"], axis=None, highlevel=False)
    assert "node1-data" in report.data_touched
    assert "node3-data" not in report.data_touched


@pytest.mark.parametrize("shape", [(), (3,), (unknown_length, 2)])
def test_typetracer_buffers(shape):
    array = TypeTracerArray._new(np.dtype(np.int32), shape, form_key="key")
    for out in round_trips(array):
        assert out.dtype == array.dtype
        assert out.form_key == "key"
        assert out.report is None
        assert all(a is b or a == b for a, b in zip(out.shape, shape, strict=True))


def test_buffers_are_not_copied():
    layout = layouts()["ListOffsetArray"]
    for x in (layout, ak.Array(layout)):
        buffers = []
        pickled = pickle.dumps(x, 5, buffer_callback=buffers.append)
        assert sorted(b.raw().nbytes for b in buffers) == [32, 48]
        out = ak.to_layout(pickle.loads(pickled, buffers=buffers))
        assert np.shares_memory(out.offsets.data, layout.offsets.data)
        assert np.shares_memory(out.content.data, layout.content.data)
        assert out.content.data.flags.writeable
        out = pickle.loads(pickled, buffers=[bytes(b.raw()) for b in buffers])
        assert not ak.to_layout(out).content.data.flags.writeable
        assert ak.sum(out, axis=-1).to_list() == ak.sum(layout, axis=-1).to_list()


@pytest.mark.parametrize("name", layouts())
def test_virtual_arrays_are_loaded(name):
    layout = layouts()[name]
    form, length, container = ak.to_buffers(layout)
    # functions in a function cannot be pickled
    container = {k: (lambda v=v: v) for k, v in container.items()}
    for highlevel in (False, True):
        virtual = ak.from_buffers(form, length, container, highlevel=highlevel)
        out = ak.to_layout(pickle.loads(pickle.dumps(virtual)))
        assert out.is_all_materialized
        assert out.to_list() == layout.to_list()
    array = VirtualNDArray(numpy, (3,), np.int64, lambda: np.arange(3, dtype=np.int64))
    assert type(pickle.loads(pickle.dumps(array))) is np.ndarray


@pytest.mark.parametrize(
    "make",
    [
        lambda: layouts()["RecordArray"],
        lambda: layouts()["RecordArray"].to_typetracer(forget_length=True),
        lambda: layouts()["RecordArray"].form,
        lambda: ak.record.Record(layouts()["RecordArray"], 1),
        lambda: index64(1, 2),
        lambda: TypeTracerArray._new(np.dtype(np.int32), (unknown_length,)),
        NumpyBackend.instance,
        lambda: layouts()["RecordArray"].to_list,
        lambda: ak.Array(layouts()["RecordArray"]),
    ],
)
@pytest.mark.skipif(sys.platform == "emscripten", reason="cannot start processes")
def test_the_first_thing_that_a_process_sees(make):
    # as in the worker of a cluster, where nothing is imported yet
    code = """
import pickle, sys
x = pickle.load(sys.stdin.buffer)
sys.stdout.write(type(x).__name__ + repr(getattr(x, "form", None)))
"""
    x = make()
    out = subprocess.run(
        [sys.executable, "-c", code],
        input=pickle.dumps(x),
        capture_output=True,
        check=True,
    )
    expected = type(x).__name__ + repr(getattr(x, "form", None))
    assert out.stdout.decode().replace("\r\n", "\n") == expected


@pytest.mark.parametrize("name", layouts())
def test_state_has_what_older_versions_need(name):
    # the layouts were Python classes, and the state is what they had in their __dict__
    layout = layouts()[name]
    state = layout.__reduce_ex__(2)[2]
    assert state["_backend"] is layout.backend
    assert "_parameters" in state
    if layout.is_regular:
        assert state["_zeros_length_generator"] is None
    if layout.is_record or isinstance(layout, ak.contents.BitMaskedArray):
        assert state["_length_generator"] is None


def test_backends_that_cloudpickle_wrote_with_older_versions():
    # it calls the method of the Python class with the class of the backend
    ensure_instance = PrivateSingleton.__dict__["_ensure_instance"].__func__
    assert ensure_instance(NumpyBackend) is NumpyBackend.instance()
    assert ensure_instance(TypeTracerBackend) is TypeTracerBackend.instance()


def test_contexts():
    context = ak._layout.HighLevelContext(behavior={"a": 1}, attrs={"b": 2}).finalize()
    for out in (copy.copy(context), copy.deepcopy(context), *round_trips(context)):
        assert (out.behavior, out.attrs) == ({"a": 1}, {"b": 2})


@pytest.mark.parametrize("protocol", [0, 2, 5])
def test_typetracers_of_virtual_arrays(protocol):
    for array in (
        ak.Array([[{"x": 1}], []]),
        ak.to_regular(ak.Array([[1, 2], [3, 4]])),
        ak.Array(
            ak.mask(ak.Array([1, 2]), [True, False]).layout.to_BitMaskedArray(
                True, True
            )
        ),
    ):
        form, length, container = ak.to_buffers(array)
        lazy = {k: lambda v=v: v for k, v in container.items()}
        virtual = ak.from_buffers(form, length, lazy, highlevel=False)
        typetracer = ak.to_backend(virtual, "typetracer", highlevel=False)
        out = pickle.loads(pickle.dumps(typetracer, protocol))
        assert out.form == typetracer.form
        assert out.is_equal_to(typetracer)
