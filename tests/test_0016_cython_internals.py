# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

import collections
import copy
import gc
import inspect
import pickle
import signal
import sys
import threading
import warnings
import weakref

import numpy as np
import pytest

import awkward as ak
from awkward._namedaxis import NamedAxesWithDims
from awkward._nplikes.numpy import Numpy

DTYPES = [np.dtype(x) for x in "?bBhHiIlLqQefdgFDG"]
UFUNCS = [x for x in vars(np).values() if type(x) is np.ufunc and x.signature is None]


def outcome(function):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            out = function()
        except Exception as err:
            return type(err)
    return out if isinstance(out, tuple) else (out,)


def assert_same(ufunc, args):
    layouts = [ak.Array(x) if isinstance(x, np.ndarray) else x for x in args]
    expected = outcome(lambda: Numpy.instance().apply_ufunc(ufunc, "__call__", args))
    result = outcome(lambda: ufunc(*layouts))
    if isinstance(expected, type) or isinstance(result, type):
        # an unsupported combination, or a result that no layout can hold
        assert isinstance(result, type)
        return
    assert len(result) == len(expected)
    for x, y in zip(result, expected, strict=True):
        x = x.layout.data
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)
        if x.dtype.kind in "fc":
            np.testing.assert_array_equal(np.signbit(x.real), np.signbit(y.real))


@pytest.mark.parametrize("ufunc", UFUNCS, ids=lambda x: x.__name__)
def test_ufuncs_do_what_the_nplike_does(ufunc):
    # Plain arrays are given to NumPy directly. The reference resolves and converts
    # the types first.
    values = np.array([0, 1, 2, 3, 5, 7, 100, 127, 1, 0], dtype=np.int64)
    if ufunc.nin == 1:
        for dtype in DTYPES:
            assert_same(ufunc, [values.astype(dtype)])
    elif ufunc.nin == 2:
        for one in DTYPES:
            for two in DTYPES:
                assert_same(ufunc, [values.astype(one), values[::-1].astype(two)])
            for scalar in (0, 2, 127, 128, 300, -1, 2.0, 2.5, float("nan"), True, 1j):
                assert_same(ufunc, [values.astype(one), scalar])
                assert_same(ufunc, [scalar, values.astype(one)])


def layouts():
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


@pytest.mark.parametrize("layout", layouts(), ids=lambda x: type(x).__name__)
def test_protocols(layout):
    for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
        for x in (layout, layout.form):
            out = pickle.loads(pickle.dumps(x, protocol))
            assert type(out) is type(x)
            assert out.is_equal_to(x, all_parameters=True)
            assert out.purelist_depth == x.purelist_depth
    for x in (layout, layout.form):
        assert copy.deepcopy(x).is_equal_to(x)
        assert copy.copy(x).is_equal_to(x)
        assert weakref.ref(x)() is x
        with pytest.raises(AttributeError):
            x.not_an_attribute = 1
    with pytest.raises(TypeError, match="unhashable"):
        hash(layout.form)
    assert layout.form.purelist_depth == layout.purelist_depth
    assert layout.form.minmax_depth == layout.minmax_depth
    assert layout.form.branch_depth == layout.branch_depth
    assert layout.form.fields == layout.fields
    assert isinstance(layout.copy(), ak.contents.Content)
    assert "recursive" in inspect.signature(layout.to_packed).parameters
    for x in (layout, layout.form):
        # the signature is written in the docstring, so it could be out of date
        names = [k for k in inspect.signature(type(x)).parameters if k != "form_key"]
        assert set(names) >= {k.removeprefix("_") for k in x._state_names} - {
            "form_key",
            "backend",
            "length",
        }
        assert "--" not in (type(x).__doc__ or "")


class PythonList(ak.contents.ListOffsetArray):
    pass


def test_python_subclass():
    layout = PythonList(
        ak.index.Index64(np.array([0, 2, 3])), ak.contents.NumpyArray(np.arange(3))
    )
    layout.extra = "kept"
    assert ak.to_list(layout) == [[0, 1], [2]]
    out = pickle.loads(pickle.dumps(layout))
    assert type(out) is PythonList
    assert out.extra == "kept"
    assert out.is_equal_to(layout)


def test_state_of_older_versions():
    # what Python classes put into a pickle: their __dict__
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


def test_index_converts():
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


def test_subclasses_of_builtin_types_are_accepted():
    parameters = collections.OrderedDict(a=1)
    layout = ak.contents.NumpyArray(np.arange(3), parameters=parameters)
    assert layout.parameters is parameters
    form = ak.forms.NumpyForm("int64", parameters=parameters, form_key=np.str_("key"))
    assert form.parameters is parameters
    assert form.form_key == "key"


def test_parameters_and_contents_are_live():
    form = ak.forms.RecordForm([ak.forms.NumpyForm("int64")], ["x"])
    form.parameters["name"] = "value"
    assert form.parameter("name") == "value"
    form.contents[0] = ak.forms.NumpyForm("float64")
    assert form.content("x").primitive == "float64"


def test_methods_can_be_replaced(monkeypatch):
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


def test_attributes_of_array_classes_can_be_set(monkeypatch):
    # dask-awkward switches these checks off
    cls = ak._nplikes.typetracer.TypeTracerArray
    with pytest.raises(TypeError, match="shape must be a tuple"):
        cls._new(np.dtype(np.int64), [1])
    monkeypatch.setattr(cls, "runtime_typechecks", False)
    assert cls._new(np.dtype(np.int64), [1]).shape == (1,)


def test_names_of_fields_can_be_subclasses_of_str():
    names = np.array(["x", "y"])
    records = ak.zip({name: ak.Array([[1, 2], [3]]) for name in names})
    assert records.layout.content.index_to_field(0) == "x"
    assert records.layout.form.content.index_to_field(1) == "y"
    assert ak.concatenate([records, records]).x.to_list() == [[1, 2], [3]] * 2


def test_actions_can_return_subclasses_of_tuple():
    Pair = collections.namedtuple("Pair", ["one", "two"])
    one, two = ak.transform(
        lambda layouts, **kwargs: Pair(*layouts) if layouts[0].is_numpy else None,
        ak.Array([[1, 2], [3]]),
        ak.Array([10, 20]),
    )
    assert one.to_list() == [[1, 2], [3]]
    assert two.to_list() == [[10, 10], [20]]


def test_kernels_do_not_truncate_floats():
    array = ak.Array([[1, 2, 3], []])
    for function in (
        lambda: array[:, :2.5],
        lambda: ak.pad_none(array, 2.5, axis=1),
        lambda: ak.combinations(array, 2.5),
        lambda: ak.max(array, axis=-1, initial=0.5, mask_identity=False),
    ):
        with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
            function()


@pytest.mark.parametrize("dtype", [np.int64, np.longlong, np.int32])
def test_index_converts_swapped_bytes(dtype):
    # kernels would read them as other numbers
    data = np.array([0, 2, 3], dtype).astype(np.dtype(dtype).newbyteorder())
    index = ak.index.Index(data)
    assert index.dtype.isnative
    assert type(index) is type(ak.index.Index(np.array([0, 2, 3], dtype)))
    content = ak.contents.NumpyArray(np.arange(3))
    assert ak.contents.ListOffsetArray(index, content).to_list() == [[0, 1], [2]]


def test_forms_are_in_the_modules_that_old_pickles_name():
    for layout in layouts():
        cls = type(layout.form)
        assert cls.__module__ == f"awkward.forms.{cls.__name__.lower()}"
        assert pickle.dumps(layout.form).count(cls.__module__.encode()) == 1


def test_form_of_records_without_fields():
    form = ak.forms.RecordForm([], None)
    assert form.is_leaf
    assert form.fields == []
    # `contents` can be changed
    form.contents.append(ak.forms.NumpyForm("int64"))
    assert not form.is_leaf
    assert form.fields == ["0"]
    assert ak.forms.ListForm("i64", "i64", form).fields == ["0"]


def test_objects_without_values_do_not_crash():
    for cls in (ak.contents.ListOffsetArray, ak.contents.RecordArray, ak.index.Index64):
        with pytest.raises(AttributeError):
            cls.__new__(cls).length  # noqa: B018
    form = ak.forms.ListForm.__new__(ak.forms.ListForm)
    with pytest.raises(AttributeError):
        form.purelist_depth  # noqa: B018


def test_broadcast_scalars_with_multidimensional_layouts():
    layout = ak.contents.NumpyArray(np.arange(6).reshape(2, 3))
    out = ak.where(ak.Array(layout) > 1, ak.Array(layout), 0)
    assert out.to_list() == [[0, 0, 2], [3, 4, 5]]


def test_error_message_names_scalars():
    with pytest.raises(ValueError, match=r"cannot broadcast: .*ListOffsetArray.*int"):
        inputs = [ak.to_layout(["a", "b"]), 1]
        ak._broadcasting.broadcast_and_apply(
            inputs,
            lambda inputs, **kwargs: None,
            *NamedAxesWithDims.prepare_contexts(inputs),
        )


def test_only_what_is_needed_is_touched():
    # without a length of the record, its fields must not be asked for theirs
    form = ak.forms.from_type(
        ak.types.from_datashape("{x: var * int64}", highlevel=False)
    )
    layout, report = ak.typetracer.typetracer_with_report(
        ak.forms.form_with_unique_keys(form, ("root",))
    )
    ak.Array(layout).x  # noqa: B018
    assert report.shape_touched == []
    assert report.data_touched == []


def test_no_reference_cycles():
    lists = ak.Array([[1, 2], [3]])
    option = ak.Array([[1, None], None, [3]])
    records = ak.Array([{"x": 1}, {"x": 2}])

    def run():
        lists + lists
        option * 2
        ak.where(option > 1, option, 0)
        ak.zip({"a": lists, "b": lists})
        ak.broadcast_arrays(lists, records)
        ak.transform(lambda layout, **kwargs: None, lists)

    run()
    gc.collect()
    gc.disable()
    try:
        run()
        assert gc.collect() == 0
    finally:
        gc.enable()


@pytest.mark.thread_unsafe(reason="starts its own threads")
@pytest.mark.skipif(sys.platform == "emscripten", reason="cannot start threads")
def test_values_that_are_set_later_from_many_threads():
    # without the GIL, a field that changes must not be read without a lock
    num_threads = 6
    barrier = threading.Barrier(num_threads)
    errors = []

    def make():
        content = ak.contents.NumpyArray(np.arange(4))
        unknown = ak._nplikes.shape.unknown_length
        record = ak.contents.RecordArray([content], None)
        return [
            record,
            ak.contents.BitMaskedArray(
                ak.index.IndexU8(np.array([255], np.uint8)),
                content,
                True,
                unknown,
                False,
                lambda: 3,
            ),
        ]

    rounds = [make() for _ in range(300)]

    def work():
        try:
            for record, masked in rounds:
                barrier.wait()
                assert record.parameters == {}
                assert record.fields == ["0"]
                assert record.minmax_depth == (1, 1)
                assert masked.length == 3
                assert masked._length_generator is None
                assert record.parameters is record.parameters
        except Exception as err:
            errors.append(err)
            barrier.abort()

    threads = [threading.Thread(target=work) for _ in range(num_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


@pytest.mark.thread_unsafe(reason="starts its own threads")
@pytest.mark.skipif(sys.platform == "emscripten", reason="cannot start threads")
def test_virtual_arrays_are_loaded_from_many_threads():
    # a thread must not find that the array is missing, and then a generator that
    # another thread has already replaced
    num_threads = 6
    barrier = threading.Barrier(num_threads)
    unknown = ak._nplikes.shape.unknown_length
    arrays = [
        ak._nplikes.virtual.VirtualNDArray(
            Numpy.instance(),
            (unknown,),
            np.dtype(np.int64),
            lambda i=i: np.arange(i, dtype=np.int64),
            shape_generator,
        )
        for i in range(300)
        for shape_generator in (None, lambda i=i: (i,))
    ]
    results = [[] for _ in range(num_threads)]
    errors = []

    def work(out):
        try:
            for array in arrays:
                barrier.wait()
                assert array[1:].shape == (max(0, array.shape[0] - 1),)
                out.append(array.materialize())
        except Exception as err:
            errors.append(err)
            barrier.abort()

    threads = [threading.Thread(target=work, args=(out,)) for out in results]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    for loaded in zip(*results, strict=True):
        assert all(x is loaded[0] for x in loaded)


def test_cloudpickle():
    cloudpickle = pytest.importorskip("cloudpickle")
    layout = ak.Array([[1], [2, 3]]).layout
    for x in (layout, layout.to_typetracer(forget_length=True)):
        assert pickle.loads(cloudpickle.dumps(x)).form == x.form
    assert pickle.loads(cloudpickle.dumps(layout.to_list))() == [[1], [2, 3]]
    zeros = pickle.loads(cloudpickle.dumps(ak.index.Index64.zeros))
    assert zeros(2, Numpy.instance()).data.tolist() == [0, 0]


@pytest.mark.parametrize("layout", layouts(), ids=lambda x: type(x).__name__)
def test_unpickling_does_not_touch_typetracers(layout):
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


def test_changed_parameters_are_pickled():
    # the constructors refuse these parameters
    empty = ak.contents.EmptyArray()
    form = ak.forms.EmptyForm()
    lists = ak.Array([[1], [2, 3]]).layout
    empty.parameters["x"] = form.parameters["x"] = 1
    lists.parameters["__array__"] = "string"
    for x in (empty, form, lists):
        assert pickle.loads(pickle.dumps(x)).parameters == x.parameters
    assert copy.copy(form).parameters == copy.deepcopy(form).parameters == {"x": 1}


def test_ufunc_on_typetracer_touches_all_operands():
    tracer = ak._nplikes.typetracer.TypeTracer.instance()
    for wrap in (
        lambda x: x.offsets,
        lambda x: x.offsets.data,
        lambda x: ak._nplikes.typetracer.MaybeNone(x.offsets.data),
    ):
        layout, report = ak.typetracer.typetracer_with_report(
            ak.Array([[1.5], [2.5]]).layout.form_with_key("n{id}")
        )
        tracer.apply_ufunc(np.add, "__call__", (wrap(layout), 1))
        assert report.data_touched == report.shape_touched == ["n0"]
    zeros = tracer.zeros(3, dtype=np.int64)
    assert tracer.apply_ufunc(np.add, "__call__", (zeros, ["a"])).dtype == object


def test_dtypes_of_ufuncs_on_typetracer_do_not_depend_on_earlier_calls():
    def negative(dtype):
        layout = ak.Array(np.zeros(1, dtype)).layout.to_typetracer(forget_length=True)
        return (-ak.Array(layout)).layout.dtype

    # these are equal
    for unit in ("1000ns", "us", "1000ns"):
        assert str(negative(f"m8[{unit}]")) == f"timedelta64[{unit}]"
    for metadata in (None, {"x": 1}, None):
        dtype = (
            np.dtype(np.int64, metadata=metadata) if metadata else np.dtype(np.int64)
        )
        assert (
            negative(dtype).metadata == np.negative(np.zeros(1, dtype)).dtype.metadata
        )


def test_interrupts_are_not_swallowed():
    # a signal handler can run in the `__instancecheck__` of the high-level classes
    layout = ak.Array([[1, 2], [3]]).layout

    def interrupt(frame, event, arg):
        if frame.f_code.co_name == "__instancecheck__":
            raise KeyboardInterrupt

    for function in (
        lambda: layout[1],
        lambda: layout[...],
        lambda: ak._layout.maybe_highlevel_to_lowlevel(3),
        lambda: ak._nplikes.typetracer.TypeTracer.instance().asarray(3),
    ):
        trace = sys.gettrace()
        sys.settrace(interrupt)
        try:
            with pytest.raises(KeyboardInterrupt):
                function()
        finally:
            sys.settrace(trace)


def test_backends_are_singletons():
    for cls in (
        ak._backends.numpy.NumpyBackend,
        ak._backends.typetracer.TypeTracerBackend,
    ):
        assert cls.instance() is cls.instance()
        with pytest.raises(TypeError, match="should never be directly instantiated"):
            cls()


def test_placeholder_state_of_older_versions():
    cls = ak._nplikes.placeholder.PlaceholderArray
    state = {
        "_nplike": Numpy.instance(),
        "_shape": (4,),
        "_dtype": np.dtype(np.int64),
        "_buffer_key": "x",
    }
    old = cls.__new__(cls)
    old.__setstate__(state)
    assert (old.shape, old.dtype, old.buffer_key) == ((4,), np.dtype(np.int64), "x")

    class Subclass(cls):
        pass

    x = Subclass(Numpy.instance(), (4,), np.int64)
    x.name = "x"
    assert copy.copy(x).name == copy.deepcopy(x).name == "x"


def test_index_initialized_twice():
    index = ak.index.Index64(np.arange(3))
    tracer = ak._nplikes.typetracer.TypeTracer.instance()
    index.__init__(tracer.zeros(5, dtype=np.int64))
    assert index.length == 5


def test_python_subclasses_of_index():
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


def test_python_subclass_of_index_with_dtype_and_constructor():
    class Subclass(ak.index.Index):
        _expected_dtype = np.dtype(np.int32)

        def __init__(self, data, **kwargs):
            super().__init__(data, **kwargs)
            self.name = "x"

    index = Subclass(np.arange(3))
    assert index.dtype == np.dtype(np.int32)
    assert index[1:].name == "x"
    assert index[1:].data.tolist() == [1, 2]


def test_results_do_not_keep_virtual_offsets():
    form, length, container = ak.to_buffers(ak.Array([[1.5], [None], [], [2.5]]))
    lazy = {k: (lambda v=v: v) for k, v in container.items()}
    array = ak.from_buffers(form, length, lazy)
    out = ak.fill_none(array, 0)
    assert type(out.layout.offsets.data) is np.ndarray
    # it could not be loaded again if it had both lazy and loaded buffers
    assert ak.from_buffers(*ak.to_buffers(out)).to_list() == [[1.5], [0], [], [2.5]]


def test_patched_materialize(monkeypatch):
    cls = ak._nplikes.virtual.VirtualNDArray
    calls = []
    materialize = cls.materialize

    def spy(self):
        calls.append(self)
        return materialize(self)

    monkeypatch.setattr(cls, "materialize", spy)
    unknown = ak._nplikes.shape.unknown_length
    # the default integers have 32 bits on 32-bit platforms
    values = np.arange(3, dtype=np.int64)
    array = cls(Numpy.instance(), (unknown,), np.int64, lambda: values)
    assert array.shape == (3,)
    assert calls == [array] or calls[0] is array


def test_contents_of_another_backend_are_refused():
    array = ak.Array([{"x": [1, 2, 3], "y": 1}, {"x": [], "y": 2}])
    tracer = ak.to_backend(array, "typetracer")

    def to_numpy(layout, **kwargs):
        if layout.is_numpy:
            return ak.contents.NumpyArray(np.arange(30))

    def to_typetracer(layout, **kwargs):
        if layout.is_numpy:
            return layout.to_typetracer()

    for function, x in (
        (to_numpy, tracer.x),
        (to_numpy, tracer[["y"]]),
        (to_typetracer, array.x),
        (to_typetracer, array[["y"]]),
    ):
        with pytest.raises((AssertionError, TypeError)):
            ak.transform(function, x)


def test_broadcast_records_without_fields_keep_their_backend():
    for array in (
        ak.Array([{}, {}, {}]),
        ak.Array([[{}], [{}, {}]]),
        ak.to_regular(ak.Array([[{}, {}], [{}, {}]])),
    ):
        tracer = ak.Array(array.layout.to_typetracer(forget_length=True))
        out = ak.isclose(tracer, 1)
        assert out.layout.backend.name == "typetracer"
        assert out.layout.form == ak.isclose(array, 1).layout.form
        assert ak.isclose(out, 1).layout.backend.name == "typetracer"


@pytest.mark.thread_unsafe(reason="starts its own threads")
@pytest.mark.skipif(sys.platform == "emscripten", reason="cannot start threads")
def test_lengths_are_computed_from_many_threads():
    unknown = ak._nplikes.shape.unknown_length
    empty = ak.contents.EmptyArray()
    layouts = []
    for _ in range(1000):
        layouts.append(ak.contents.RecordArray([], [], unknown, lambda: 7))
        layouts.append(ak.contents.RegularArray(empty, 0, unknown, lambda: 7))
        # the content is longer than the record
        content = ak.contents.NumpyArray(np.arange(9))
        layouts.append(ak.contents.RecordArray([content], ["x"], unknown, lambda: 7))
    num_threads = 6
    barrier = threading.Barrier(num_threads)
    errors = []

    def work(number):
        try:
            barrier.wait()
            for layout in layouts:
                assert (layout.copy() if number % 2 else layout).length == 7
        except BaseException as err:
            errors.append(err)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(num_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


def test_wrong_objects_do_not_crash():
    record = ak.contents.RecordArray.__new__(ak.contents.RecordArray)
    with pytest.raises((AttributeError, TypeError)):
        repr(record)
    record = ak.contents.RecordArray([ak.contents.NumpyArray(np.arange(3))], ["x"])
    record.contents.append(5)
    tracer = ak.contents.RecordArray([ak.contents.EmptyArray()], ["x"]).to_typetracer()
    tracer.contents.append(5)
    union = layouts()[-1]
    union.contents.append(5)
    for function in (
        lambda: record.minmax_depth,
        lambda: record[0:1],
        lambda: ak._do.recursively_apply(record, lambda layout, **kwargs: None),
        lambda: ak._do.recursively_apply(tracer, lambda layout, **kwargs: None),
        lambda: ak._do.recursively_apply(union, lambda layout, **kwargs: None),
    ):
        with pytest.raises((AttributeError, TypeError)):
            function()


def test_carry_does_not_write_into_read_only_memory():
    record = ak.contents.RecordArray([ak.contents.NumpyArray(np.arange(3))], ["x"])
    where = np.array([-1, 0], dtype=np.int64)
    where.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        record._carry(ak.index.Index64(where), "copied")
    assert where.tolist() == [-1, 0]


def test_ufuncs_with_core_dimensions():
    array = ak.Array(np.arange(6.0).reshape(3, 2))
    assert np.vecdot(array, 2.0).to_list() == [2, 10, 18]
    assert np.vecdot(array, 300).to_list() == [300, 1500, 2700]
    assert np.vecdot(array, ak.Array(np.ones((3, 1)))).to_list() == [1, 5, 9]


def test_actions_can_change_options():
    def action(layouts, options, **kwargs):
        options["left_broadcast"] = False

    lists, numbers = ak.Array([[1, 2], [3]]), ak.Array([10, 20])
    with pytest.raises(ValueError, match="cannot broadcast"):
        ak.transform(action, lists, numbers, expect_return_value=False)

    # vector does this
    def action(layouts, options, **kwargs):
        options.pop("broadcast_parameters_rule", None)

    ak.transform(action, lists, numbers, expect_return_value=False)


def test_slices_beyond_int64():
    flat = ak.Array([1.0, 2, 3, 4])
    lists = ak.Array([[1, 2, 3], [], [4, 5]])
    regular = ak.to_regular(ak.Array([[1, 2], [3, 4]]))
    for big in (2**63 - 1, 2**63, 2**64):
        assert flat[::big].to_list() == [1]
        assert lists[::-big].to_list() == [[4, 5]]
        for array in (lists, regular):
            assert array[:, -big:].to_list() == array.to_list()
            assert array[:, :big].to_list() == array.to_list()
            assert array[:, big:].to_list() == [[]] * len(array)
            assert array[:, ::big].to_list() == [x[:1] for x in array.to_list()]
            # the step is added to a position that is not zero
            assert array[:, 1::big].to_list() == [x[1:2] for x in array.to_list()]
            assert array[:, 1::-big].to_list() == [x[1::-9] for x in array.to_list()]
    longer = ak.Array([list(range(10)), [1, 2, 3]])
    for big in (2**62, 2**63 - 2, 2**64, np.int64(2**63 - 1), np.uint64(2**64 - 1)):
        assert longer[:, 5::big].to_list() == [[5], []]
        assert longer[:, big:].to_list() == [[], []]
        assert longer[:, :big].to_list() == longer.to_list()


def test_reducers_from_python(monkeypatch):
    class NoPosition(ak._reducers.Reducer):
        name = "argmax"
        preferred_dtype = np.float64

        def apply(self, *args):
            return ak._reducers.ArgMax().apply(*args)

    layout = ak.Array([[1.0, None, 3.0]]).layout
    with pytest.raises(TypeError, match="needs_position"):
        NoPosition()

    class Position(NoPosition):
        needs_position = True

    assert ak._do.reduce(layout, Position(), axis=-1).to_list() == [2]

    calls = []
    apply = ak._reducers.Sum.apply
    monkeypatch.setattr(
        ak._reducers.Sum, "apply", lambda *args: calls.append(1) or apply(*args)
    )
    assert ak.sum(ak.Array([[1, 2]]), axis=-1).to_list() == [3]
    assert calls == [1]


def test_nesting_is_limited():
    # compiled functions that call themselves would run out of stack
    layout = ak.contents.NumpyArray(np.arange(1))
    form = ak.forms.NumpyForm("int64")
    for _ in range(400):
        layout = ak.contents.RegularArray(layout, 1)
        form = ak.forms.RecordForm([form], ["x"])
    assert layout.minmax_depth == (401, 401)
    assert layout.to_packed().is_equal_to(layout)
    assert isinstance(layout.form.type, ak.types.RegularType)
    assert form == ak.forms.from_dict(form.to_dict())
    assert ak.sum(ak.Array(layout), axis=-1).ndim == 400
    for make in (
        lambda: ak.contents.RegularArray(layout, 1),
        lambda: ak.contents.ListOffsetArray(ak.index.Index64(np.array([0, 1])), layout),
        lambda: ak.contents.RecordArray([layout], ["x"]),
        lambda: ak.contents.UnmaskedArray(layout),
        lambda: ak.forms.RegularForm(form, 1),
        lambda: ak.forms.UnionForm("i8", "i64", [form, ak.forms.EmptyForm()]),
    ):
        with pytest.raises(RecursionError, match="nested more than 400 levels"):
            make()


def test_nesting_of_what_users_pass_is_limited():
    # these functions call themselves before there is a layout or form
    form = {"class": "ListOffsetArray", "offsets": "i64"}
    form["content"] = form
    record = {"class": "RecordArray", "fields": ["x"], "contents": []}
    record["contents"].append(record)
    type_ = ak.types.ListType(ak.types.NumpyType("int64"))
    type_._content = type_
    sequence = []
    sequence.append(sequence)
    for function in (
        lambda: ak.forms.from_dict(form),
        lambda: ak.forms.from_dict(record),
        lambda: ak.from_buffers(form, 0, {}),
        lambda: ak.forms.from_type(type_),
        lambda: ak._nplikes.typetracer.TypeTracer.instance().asarray(sequence),
    ):
        with pytest.raises(RecursionError, match="nested more than 400 levels"):
            function()


@pytest.mark.thread_unsafe(reason="starts its own thread")
@pytest.mark.skipif(sys.platform == "emscripten", reason="cannot start threads")
def test_nested_layouts_fit_into_a_small_stack():
    layout = ak.contents.NumpyArray(np.arange(1))
    for _ in range(380):
        layout = ak.contents.RegularArray(layout, 1)
    array = ak.Array(layout)
    results = []

    def work():
        for function in (
            lambda: array[..., :1],
            lambda: array + array,
            lambda: ak.sort(array, axis=-1),
            lambda: ak.zip({"x": array, "y": array}),
        ):
            results.append(function().ndim)

    # threads have this much in musl, and more elsewhere
    previous = threading.stack_size(1024 * 1024)
    # Python 3.11 counts calls, and does not look at the stack
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(100_000)
    try:
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
    finally:
        threading.stack_size(previous)
        sys.setrecursionlimit(limit)
    assert results == [381] * 4


def test_shape_of_a_buffer_is_changed():
    data = np.array([1], dtype=np.int64)
    index = ak.index.Index64(data)
    layout = ak.contents.NumpyArray(data)
    with warnings.catch_warnings():
        # deprecated since NumPy 2.5
        warnings.simplefilter("ignore", DeprecationWarning)
        data.shape = ()
    for x in (index, layout):
        with pytest.raises(IndexError):
            len(x)


def test_dtype_of_a_buffer_is_changed():
    values = np.array([0, 2, 3], dtype=np.int64)
    data = values.copy()
    index = ak.index.Index64(data)
    numbers = ak.contents.NumpyArray(np.arange(100))
    changed = ak.Array(ak.contents.ListOffsetArray(index, numbers))
    lists = ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(values), numbers))
    with warnings.catch_warnings():
        # deprecated since NumPy 2.5
        warnings.simplefilter("ignore", DeprecationWarning)
        data.dtype = np.int8
    # pointers to int64 would read, and write, beyond the buffer
    record = ak.contents.RecordArray([numbers], ["x"])
    for x in (record._carry(index, True).index, index[:]):
        assert type(x) is ak.index.Index64
        assert x.data.dtype == np.dtype(np.int64)
        assert x.data.tolist() == values.view(np.int8).tolist()
    with pytest.raises(ValueError, match="cannot broadcast"):
        lists + changed


def test_materialize_of_a_subclass():
    class Subclass(ak._nplikes.virtual.VirtualNDArray):
        def materialize(self):
            return np.arange(3)

    unknown = ak._nplikes.shape.unknown_length
    array = Subclass(Numpy.instance(), (unknown,), np.int64, lambda: None)
    assert array.shape == (3,)
    assert len(array) == 3


def test_actions_can_copy_what_they_get():
    copies = []

    def action(layouts, **kwargs):
        for value in kwargs.values():
            copy.copy(value)
            copy.deepcopy(value)
        copies.append(copy.deepcopy(kwargs["depth_context"]))
        assert copies[-1] == kwargs["depth_context"]

    array = ak.with_named_axis(ak.Array([[1, 2], [3]]), ("x", "y"))
    ak.transform(action, array)
    ak.transform(action, array, array)
    (named_axes,) = copies[-1].values()
    assert "named_axis=[{'x': 0, 'y': 1}, {'x': 0, 'y': 1}]" in repr(named_axes)


def test_virtual_array_is_loaded_while_it_is_copied():
    cls = ak._nplikes.virtual.VirtualNDArray
    unknown = ak._nplikes.shape.unknown_length

    class Subclass(cls):
        original = None

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.original is not None:
                self.original.materialize()

    values = np.arange(3, dtype=np.int64)
    for copy_ in (copy.copy, copy.deepcopy):
        Subclass.original = None
        array = Subclass(Numpy.instance(), (unknown,), np.int64, lambda: values)
        Subclass.original = array
        copied = copy_(array)
        assert copied.shape == (3,)
        assert copied.materialize().tolist() == [0, 1, 2]


def test_pickle_of_subclasses_and_reducers():
    class Reduced(ak.contents.NumpyArray):
        def __reduce__(self):
            return list, ((1, 2),)

    assert pickle.loads(pickle.dumps(Reduced(np.arange(3)))) == [1, 2]
    for reducer in (ak._reducers.Sum(), ak._reducers.Max(3.0)):
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            out = pickle.loads(pickle.dumps(reducer, protocol))
            assert type(out) is type(reducer)
            assert getattr(out, "_initial", None) == getattr(reducer, "_initial", None)
        with pytest.raises((AttributeError, TypeError)):
            reducer.__setstate__(None)


def test_abstract_array_classes():
    for cls in (
        ak._nplikes.array_like.ArrayOperators,
        ak._nplikes.array_like.MaterializableArray,
    ):
        with pytest.raises(TypeError, match="abstract"):
            cls()


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs POSIX signals")
@pytest.mark.skipif(sys.platform == "emscripten", reason="has no signals")
@pytest.mark.thread_unsafe(reason="signals go to the main thread")
def test_to_list_can_be_interrupted():
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.arange(3_000_001)),
        ak.contents.NumpyArray(np.arange(3_000_000)),
    )

    def interrupt(*args):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.05)
        with pytest.raises(KeyboardInterrupt):
            layout.to_list()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_length_of_regular_array_with_virtual_content():
    unknown = ak._nplikes.shape.unknown_length
    virtual = ak._nplikes.virtual.VirtualNDArray(
        Numpy.instance(), (unknown,), np.int64, lambda: np.arange(0, dtype=np.int64)
    )
    content = ak.contents.NumpyArray(virtual)
    assert ak.contents.RegularArray(content, 0, 11).length == 11
    assert ak.contents.RegularArray(content, 0, unknown, lambda: 11).length == 11


def test_python_subclasses_are_freed():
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


def test_index_of_memory_that_is_not_aligned():
    def shifted(values):
        data = np.array(values, np.int64)
        out = np.ndarray(data.shape, data.dtype, bytearray(data.nbytes + 1), offset=1)
        out[:] = data
        assert not out.flags.aligned
        return out

    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(shifted([1, 3, 6])), ak.contents.NumpyArray(np.arange(6))
    )
    assert (ak.Array(layout) + 1).to_list() == [[2, 3], [4, 5, 6]]
    assert (ak.Array(layout) + ak.Array(layout)).to_list() == [[2, 4], [6, 8, 10]]


@pytest.mark.parametrize(
    "method, wrong",
    [
        (ak.index.Index64.to64, 5),
        (ak.forms.NumpyForm.to_RegularForm, ak.forms.EmptyForm()),
        (ak.contents.ListOffsetArray.to_RegularArray, ak.contents.EmptyArray()),
        (ak._nplikes.virtual.VirtualNDArray.materialize, np.arange(3)),
    ],
)
def test_methods_check_the_type_of_self(method, wrong):
    with pytest.raises(TypeError, match="descriptor"):
        method(wrong)
