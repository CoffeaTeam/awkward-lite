# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

"""
Contents, forms, indexes, backends and arrays are extension types. Python code can still
pickle, copy, subclass and patch them as it could when they were Python classes.
"""

from __future__ import annotations

import collections
import copy
import gc
import inspect
import pickle
import weakref

import numpy as np
import pytest

import awkward as ak
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.placeholder import PlaceholderArray
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import TypeTracer, TypeTracerArray
from awkward._nplikes.virtual import VirtualNDArray


def one_layout_of_each_class():
    numbers = ak.contents.NumpyArray(np.arange(6.0))
    index = ak.index.Index64(np.array([2, 0, 1]))
    option = ak.index.Index64(np.array([2, -1, 1]))
    offsets = ak.index.Index64(np.array([0, 2, 2, 6]))
    bytemask = ak.index.Index8(np.array([1, 0, 1], np.int8))
    bitmask = ak.index.IndexU8(np.array([5], np.uint8))
    tags = ak.index.Index8(np.array([0, 1, 0], np.int8))
    strings = ak.to_layout(["a", "b", "c"])
    c = ak.contents
    return [
        numbers,
        c.EmptyArray(),
        c.ListOffsetArray(offsets, numbers, parameters={"a": 1}),
        c.ListArray(offsets[:-1], offsets[1:], numbers),
        c.RegularArray(numbers, 2),
        c.IndexedArray(index, numbers),
        c.IndexedOptionArray(option, numbers),
        c.ByteMaskedArray(bytemask, numbers, valid_when=True),
        c.BitMaskedArray(bitmask, numbers, True, 3, False),
        c.UnmaskedArray(numbers),
        c.RecordArray([numbers[:3], strings], ["x", "y"]),
        c.RecordArray([numbers], None),
        c.UnionArray(tags, index, [numbers, strings]),
    ]


every_class = pytest.mark.parametrize(
    "layout", one_layout_of_each_class(), ids=lambda x: type(x).__name__
)


# Attributes and signatures


@every_class
def test_instances_have_no_new_attributes_but_weak_references(layout):
    for x in (layout, layout.form):
        assert weakref.ref(x)() is x
        with pytest.raises(AttributeError):
            x.not_an_attribute = 1


@every_class
def test_form_and_layout_have_the_same_structure(layout):
    form = layout.form
    for name in ("purelist_depth", "minmax_depth", "branch_depth", "fields"):
        assert getattr(form, name) == getattr(layout, name)
    with pytest.raises(TypeError, match="unhashable"):
        hash(form)


@every_class
def test_signature_in_the_docstring_is_up_to_date(layout):
    # `inspect` reads it from there, and nothing else compares it with `__init__`
    not_in_the_signature = {"form_key", "backend", "length"}
    for x in (layout, layout.form):
        arguments = {name.removeprefix("_") for name in x._state_names}
        assert set(inspect.signature(type(x)).parameters) >= (
            arguments - not_in_the_signature
        )
        assert "--" not in (type(x).__doc__ or "")
    assert "recursive" in inspect.signature(layout.to_packed).parameters


def test_parameters_and_contents_can_be_changed_in_place():
    form = ak.forms.RecordForm([ak.forms.NumpyForm("int64")], ["x"])
    form.parameters["name"] = "value"
    assert form.parameter("name") == "value"
    form.contents[0] = ak.forms.NumpyForm("float64")
    assert form.content("x").primitive == "float64"


def test_contents_can_be_added_to_a_form_without_fields():
    form = ak.forms.RecordForm([], None)
    assert form.is_leaf
    assert form.fields == []
    form.contents.append(ak.forms.NumpyForm("int64"))
    assert not form.is_leaf
    assert form.fields == ["0"]
    assert ak.forms.ListForm("i64", "i64", form).fields == ["0"]


# Pickle and copy


@every_class
def test_pickle(layout):
    for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
        for x in (layout, layout.form):
            out = pickle.loads(pickle.dumps(x, protocol))
            assert type(out) is type(x)
            assert out.is_equal_to(x, all_parameters=True)
            assert out.purelist_depth == x.purelist_depth


@every_class
def test_pickle_of_a_form_names_the_module_that_it_always_had(layout):
    cls = type(layout.form)
    assert cls.__module__ == f"awkward.forms.{cls.__name__.lower()}"
    assert pickle.dumps(layout.form).count(cls.__module__.encode()) == 1


def test_pickle_keeps_parameters_that_the_constructor_refuses():
    empty = ak.contents.EmptyArray()
    form = ak.forms.EmptyForm()
    lists = ak.Array([[1], [2, 3]]).layout
    empty.parameters["x"] = form.parameters["x"] = 1
    lists.parameters["__array__"] = "string"
    for x in (empty, form, lists):
        assert pickle.loads(pickle.dumps(x)).parameters == x.parameters
    assert copy.copy(form).parameters == copy.deepcopy(form).parameters == {"x": 1}


def test_pickle_of_a_record_array_from_the_python_class():
    # Python classes put their `__dict__` into a pickle
    content = ak.contents.NumpyArray(np.arange(3))
    layout = ak.contents.RecordArray.__new__(ak.contents.RecordArray)
    layout.__setstate__(
        {
            "_contents": [content],
            "_fields": ["x"],
            "_length": 2,
            "_length_generator": None,
            "_parameters": None,
            "_backend": content.backend,
            "fields": ["x"],
        }
    )
    assert layout.to_list() == [{"x": 0}, {"x": 1}]


def test_pickle_of_a_placeholder_from_the_python_class():
    array = PlaceholderArray.__new__(PlaceholderArray)
    array.__setstate__(
        {
            "_nplike": Numpy.instance(),
            "_shape": (4,),
            "_dtype": np.dtype(np.int64),
            "_buffer_key": "x",
        }
    )
    assert (array.shape, array.dtype, array.buffer_key) == ((4,), np.int64, "x")


def test_pickle_of_reducers():
    for reducer in (ak._reducers.Sum(), ak._reducers.Max(3.0)):
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            out = pickle.loads(pickle.dumps(reducer, protocol))
            assert type(out) is type(reducer)
            assert getattr(out, "_initial", None) == getattr(reducer, "_initial", None)
        with pytest.raises((AttributeError, TypeError)):
            reducer.__setstate__(None)


@every_class
def test_pickle_does_not_touch_typetracers(layout):
    tracer, report = ak.typetracer.typetracer_with_report(
        layout.form_with_key("node{id}")
    )
    for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
        out, out_report = pickle.loads(pickle.dumps((tracer, report), protocol))
        assert out.form == tracer.form
        assert out_report.shape_touched == []
        assert out_report.data_touched == []
        # they still belong together
        out._touch_data(recursive=True)
        assert (out_report.data_touched == []) == (
            type(layout) is ak.contents.EmptyArray
        )
    assert report.data_touched == []


def test_cloudpickle():
    cloudpickle = pytest.importorskip("cloudpickle")
    layout = ak.Array([[1], [2, 3]]).layout
    for x in (layout, layout.to_typetracer(forget_length=True)):
        assert pickle.loads(cloudpickle.dumps(x)).form == x.form
    assert pickle.loads(cloudpickle.dumps(layout.to_list))() == [[1], [2, 3]]
    zeros = pickle.loads(cloudpickle.dumps(ak.index.Index64.zeros))
    assert zeros(2, Numpy.instance()).data.tolist() == [0, 0]


@every_class
def test_copy(layout):
    for x in (layout, layout.form):
        assert copy.copy(x).is_equal_to(x)
        assert copy.deepcopy(x).is_equal_to(x)
        assert type(x.copy()) is type(x)


def test_copy_of_a_virtual_array_that_is_loaded_meanwhile():
    class Subclass(VirtualNDArray):
        original = None

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.original is not None:
                self.original.materialize()

    values = np.arange(3, dtype=np.int64)
    for copy_ in (copy.copy, copy.deepcopy):
        Subclass.original = None
        array = Subclass(Numpy.instance(), (unknown_length,), np.int64, lambda: values)
        Subclass.original = array
        copied = copy_(array)
        assert copied.shape == (3,)
        assert copied.materialize().tolist() == [0, 1, 2]


# Subclasses in Python


class PythonList(ak.contents.ListOffsetArray):
    pass


def test_subclass_of_a_content():
    layout = PythonList(
        ak.index.Index64(np.array([0, 2, 3])), ak.contents.NumpyArray(np.arange(3))
    )
    layout.extra = "kept"
    assert ak.to_list(layout) == [[0, 1], [2]]
    out = pickle.loads(pickle.dumps(layout))
    assert type(out) is PythonList
    assert out.extra == "kept"
    assert out.is_equal_to(layout)


def test_subclass_with_its_own_reduce():
    class Reduced(ak.contents.NumpyArray):
        def __reduce__(self):
            return list, ((1, 2),)

    assert pickle.loads(pickle.dumps(Reduced(np.arange(3)))) == [1, 2]


def test_subclasses_of_index():
    class NoType(ak.index.Index):
        pass

    # it cannot become an Index64, because its objects have a `__dict__`
    with pytest.raises(TypeError, match="layout differs"):
        NoType(np.array([0, 2, 3]))

    class Offsets(ak.index.Index64):
        pass

    content = ak.contents.NumpyArray(np.arange(3))
    offsets = Offsets(np.array([0, 2, 3]))
    assert type(offsets[1:]) is Offsets
    assert ak.contents.ListOffsetArray(offsets, content).to_list() == [[0, 1], [2]]
    stops = ak.index.Index64(np.array([2, 3]))
    assert ak.contents.ListArray(offsets[:-1], stops, content).to_list() == [
        [0, 1],
        [2],
    ]
    assert ak.contents.ListArray(stops, offsets[1:], content).to_list() == [[], []]
    with pytest.raises(TypeError, match="same dtype"):
        ak.contents.ListArray(offsets, ak.index.Index32(np.array([2, 3, 3])), content)


def test_subclass_of_index_with_its_own_dtype_and_constructor():
    class Subclass(ak.index.Index):
        _expected_dtype = np.dtype(np.int32)

        def __init__(self, data, **kwargs):
            super().__init__(data, **kwargs)
            self.name = "x"

    index = Subclass(np.arange(3))
    assert index.dtype == np.dtype(np.int32)
    assert index[1:].name == "x"
    assert index[1:].data.tolist() == [1, 2]


def test_subclass_of_a_placeholder_is_copied_with_its_attributes():
    class Subclass(PlaceholderArray):
        pass

    array = Subclass(Numpy.instance(), (4,), np.int64)
    array.name = "x"
    assert copy.copy(array).name == copy.deepcopy(array).name == "x"


def test_subclass_of_a_virtual_array_with_its_own_materialize():
    class Subclass(VirtualNDArray):
        def materialize(self):
            return np.arange(3)

    array = Subclass(Numpy.instance(), (unknown_length,), np.int64, lambda: None)
    assert array.shape == (3,)
    assert len(array) == 3


def test_subclass_of_a_reducer():
    class NoPosition(ak._reducers.Reducer):
        name = "argmax"
        preferred_dtype = np.float64

        def apply(self, *args):
            return ak._reducers.ArgMax().apply(*args)

    class Position(NoPosition):
        needs_position = True

    layout = ak.Array([[1.0, None, 3.0]]).layout
    with pytest.raises(TypeError, match="needs_position"):
        NoPosition()
    assert ak._do.reduce(layout, Position(), axis=-1).to_list() == [2]


def test_subclasses_are_freed():
    def make(cls, use):
        subclass = type("Subclass", (cls,), {})
        use(subclass)
        return weakref.ref(subclass)

    data = np.arange(3)
    references = [
        make(ak._backends.numpy.NumpyBackend, lambda cls: cls.instance()),
        make(ak.contents.NumpyArray, lambda cls: cls(data).to_list()),
        make(ak.index.Index64, lambda cls: cls(data.astype(np.int64))[1:]),
        make(ak.forms.NumpyForm, lambda cls: cls("int64").type),
    ]
    gc.collect()
    assert [x() for x in references] == [None] * 4


def test_backends_are_singletons():
    numpy_backend = ak._backends.numpy.NumpyBackend
    for cls in (numpy_backend, ak._backends.typetracer.TypeTracerBackend):
        assert type(cls.instance()) is cls
        assert cls.instance() is cls.instance()
        with pytest.raises(TypeError, match="should never be directly instantiated"):
            cls()
    subclass = type("Subclass", (numpy_backend,), {})
    assert subclass.instance() is numpy_backend.instance()


def test_abstract_array_classes():
    for cls in (
        ak._nplikes.array_like.ArrayOperators,
        ak._nplikes.array_like.MaterializableArray,
    ):
        with pytest.raises(TypeError, match="abstract"):
            cls()


# Patches of the classes. Only calls through Python lookup see them.


def test_patched_carry_and_project_are_called(monkeypatch):
    # vector's tests count these calls
    calls = []
    for cls, name in (
        (ak.contents.NumpyArray, "_carry"),
        (ak.contents.IndexedArray, "project"),
    ):
        original = getattr(cls, name)

        def counted(self, *args, name=name, original=original, **kwargs):
            calls.append(name)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, counted)

    records = ak.Array([{"x": 1.0}, {"x": 2.0}, {"x": 3.0}])
    picked = records[[2, 0]]
    assert (picked.x + picked.x).to_list() == [6.0, 2.0]
    assert set(calls) == {"_carry", "project"}


def test_patched_materialize_is_called(monkeypatch):
    calls = []
    original = VirtualNDArray.materialize

    def counted(self):
        calls.append(self)
        return original(self)

    monkeypatch.setattr(VirtualNDArray, "materialize", counted)
    # the default integers have 32 bits on 32-bit platforms
    values = np.arange(3, dtype=np.int64)
    array = VirtualNDArray(
        Numpy.instance(), (unknown_length,), np.int64, lambda: values
    )
    assert array.shape == (3,)
    assert len(calls) == 1
    assert calls[0] is array


def test_patched_apply_of_a_reducer_is_called(monkeypatch):
    calls = []
    original = ak._reducers.Sum.apply

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(ak._reducers.Sum, "apply", counted)
    assert ak.sum(ak.Array([[1, 2]]), axis=-1).to_list() == [3]
    assert calls == [1]


def test_checks_of_typetracer_arrays_can_be_switched_off(monkeypatch):
    # dask-awkward does this
    with pytest.raises(TypeError, match="shape must be a tuple"):
        TypeTracerArray._new(np.dtype(np.int64), [1])
    monkeypatch.setattr(TypeTracerArray, "runtime_typechecks", False)
    assert TypeTracerArray._new(np.dtype(np.int64), [1]).shape == (1,)


# Arguments: C types such as `dict`, `str` and `tuple` would refuse subclasses


def test_parameters_and_form_key_can_be_subclasses_of_dict_and_str():
    parameters = collections.OrderedDict(a=1)
    layout = ak.contents.NumpyArray(np.arange(3), parameters=parameters)
    assert layout.parameters is parameters
    form = ak.forms.NumpyForm("int64", parameters=parameters, form_key=np.str_("key"))
    assert form.parameters is parameters
    assert form.form_key == "key"


def test_names_of_fields_can_be_subclasses_of_str():
    names = np.array(["x", "y"])
    records = ak.zip({name: ak.Array([[1, 2], [3]]) for name in names})
    assert records.layout.content.index_to_field(0) == "x"
    assert records.layout.form.content.index_to_field(1) == "y"
    assert ak.concatenate([records, records]).x.to_list() == [[1, 2], [3]] * 2


def test_results_of_actions_can_be_subclasses_of_tuple():
    Pair = collections.namedtuple("Pair", ["one", "two"])
    one, two = ak.transform(
        lambda layouts, **kwargs: Pair(*layouts) if layouts[0].is_numpy else None,
        ak.Array([[1, 2], [3]]),
        ak.Array([10, 20]),
    )
    assert one.to_list() == [[1, 2], [3]]
    assert two.to_list() == [[10, 10], [20]]


# Index


@pytest.mark.parametrize(
    ("dtype", "cls"),
    [
        (np.int8, ak.index.Index8),
        (np.uint8, ak.index.IndexU8),
        (np.int32, ak.index.Index32),
        (np.uint32, ak.index.IndexU32),
        (np.int64, ak.index.Index64),
        (np.longlong, ak.index.Index64),
    ],
)
def test_index_has_the_class_of_its_dtype(dtype, cls):
    index = ak.index.Index(np.array([0, 1, 2], dtype=dtype))
    assert type(index) is cls
    assert type(index[1:]) is cls
    assert type(pickle.loads(pickle.dumps(index))) is cls
    assert index.dtype == cls(np.array([1])).dtype


def test_index_makes_its_data_contiguous_and_native():
    strided = np.arange(10)[::2]
    swapped = np.arange(5).astype(">i8")
    for data in (strided, swapped, [0, 1, 2]):
        index = ak.index.Index64(data)
        assert index.data.flags.c_contiguous
        assert index.data.dtype.isnative
        assert index.data.tolist() == list(data)
    with pytest.raises(TypeError, match="must be int8, uint8, int32, uint32, int64"):
        ak.index.Index(np.array([1.5]))
    with pytest.raises(TypeError, match="one-dimensional"):
        ak.index.Index(np.zeros((2, 2), np.int64))


def test_index_can_be_initialized_again():
    index = ak.index.Index64(np.arange(3))
    index.__init__(TypeTracer.instance().zeros(5, dtype=np.int64))
    assert index.length == 5
