# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

"""
Compiled code has to raise an exception where Python code did, or give the right result:
not crash, read or write memory of others, leak, or hang.
"""

from __future__ import annotations

import gc
import platform
import signal
import sys
import threading
import warnings

import numpy as np
import pytest

import awkward as ak
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import TypeTracer
from awkward._nplikes.virtual import VirtualNDArray

# Wrong objects


@pytest.mark.parametrize(
    "method, wrong",
    [
        (ak.index.Index64.to64, 5),
        (ak.forms.NumpyForm.to_RegularForm, ak.forms.EmptyForm()),
        (ak.contents.ListOffsetArray.to_RegularArray, ak.contents.EmptyArray()),
        (VirtualNDArray.materialize, np.arange(3)),
    ],
)
def test_methods_check_the_type_of_self(method, wrong):
    with pytest.raises(TypeError, match="descriptor"):
        method(wrong)


def test_objects_that_were_not_initialized():
    for cls in (ak.contents.ListOffsetArray, ak.contents.RecordArray, ak.index.Index64):
        with pytest.raises(AttributeError):
            cls.__new__(cls).length  # noqa: B018
    form = ak.forms.ListForm.__new__(ak.forms.ListForm)
    with pytest.raises(AttributeError):
        form.purelist_depth  # noqa: B018
    record = ak.contents.RecordArray.__new__(ak.contents.RecordArray)
    with pytest.raises((AttributeError, TypeError)):
        repr(record)


def test_contents_that_are_not_layouts():
    numbers = ak.contents.NumpyArray(np.arange(3))
    record = ak.contents.RecordArray([numbers], ["x"])
    tracer = ak.contents.RecordArray([ak.contents.EmptyArray()], ["x"]).to_typetracer()
    union = ak.contents.UnionArray(
        ak.index.Index8(np.array([0, 1, 0], np.int8)),
        ak.index.Index64(np.arange(3)),
        [numbers, ak.to_layout(["a", "b", "c"])],
    )
    for layout in (record, tracer, union):
        layout.contents.append(5)
    for function in (
        lambda: record.minmax_depth,
        lambda: record[0:1],
        lambda: ak._do.recursively_apply(record, lambda layout, **kwargs: None),
        lambda: ak._do.recursively_apply(tracer, lambda layout, **kwargs: None),
        lambda: ak._do.recursively_apply(union, lambda layout, **kwargs: None),
    ):
        with pytest.raises((AttributeError, TypeError)):
            function()


def test_contents_of_another_backend():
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


# Buffers: pointers to them are only right for some dtypes, shapes and flags


@pytest.mark.parametrize("dtype", [np.int64, np.longlong, np.int32])
def test_index_with_swapped_bytes(dtype):
    # kernels would read them as other numbers
    data = np.array([0, 2, 3], dtype).astype(np.dtype(dtype).newbyteorder())
    index = ak.index.Index(data)
    assert index.dtype.isnative
    assert type(index) is type(ak.index.Index(np.array([0, 2, 3], dtype)))
    content = ak.contents.NumpyArray(np.arange(3))
    assert ak.contents.ListOffsetArray(index, content).to_list() == [[0, 1], [2]]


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


def test_index_of_read_only_memory():
    record = ak.contents.RecordArray([ak.contents.NumpyArray(np.arange(3))], ["x"])
    where = np.array([-1, 0], dtype=np.int64)
    where.flags.writeable = False
    # negative positions are replaced in place
    with pytest.raises(ValueError, match="read-only"):
        record._carry(ak.index.Index64(where), "copied")
    assert where.tolist() == [-1, 0]


def test_buffer_that_gets_another_shape():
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


def test_buffer_that_gets_another_dtype():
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


# Nesting: a compiled function that calls itself crashes when it runs out of stack


def test_layouts_and_forms_have_at_most_400_levels():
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


def test_what_becomes_a_layout_or_form_has_at_most_400_levels():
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
        lambda: TypeTracer.instance().asarray(sequence),
    ):
        with pytest.raises(RecursionError, match="nested more than 400 levels"):
            function()


def records_that_contain(make):
    """A record, a union and their forms, whose list of contents was changed later"""
    numbers = ak.contents.NumpyArray(np.arange(3))
    record = ak.contents.RecordArray([numbers], ["x"])
    form = record.form.copy()
    form.contents[0] = make(form)
    record.contents[0] = make(record)
    union = ak.contents.UnionArray(
        ak.index.Index8([0, 1, 0]),
        ak.index.Index64([0, 1, 2]),
        [numbers, ak.contents.RecordArray([numbers], ["x"])],
    )
    union_form = union.form.copy()
    union_form.contents[1] = make(union_form)
    union.contents[1] = make(union)
    return record, union, form, union_form


@pytest.mark.parametrize(
    "function",
    [
        lambda x: x.minmax_depth,
        lambda x: x.branch_depth,
        lambda x: x.purelist_depth,
        lambda x: x.purelist_isregular,
        lambda x: x.purelist_parameter("y"),
        lambda x: x.fields,
        lambda x: x.is_tuple,
        lambda x: x.dimension_optiontype,
        lambda x: x._mergeable_next(x, True, "same_kind"),
        lambda x: getattr(x, "form", x).type,
        lambda x: getattr(x, "form", x).length_one_array(),
        lambda x: getattr(x, "form", x).expected_from_buffers(),
        lambda x: getattr(x, "form", x) == getattr(x, "form", x),
        lambda x: x[:2] if isinstance(x, ak.contents.Content) else None,
        lambda x: ak.isclose(x, x) if isinstance(x, ak.contents.Content) else None,
        lambda x: (
            list(ak._do._number_dtypes(x))
            if isinstance(x, ak.contents.Content)
            else None
        ),
        lambda x: getattr(x, "is_all_materialized", None),
        lambda x: getattr(x, "is_any_materialized", None),
        lambda x: getattr(x, "form", x).to_dict(),
        lambda x: getattr(x, "form", x).columns(),
        lambda x: getattr(x, "form", x).select_columns("x*"),
        lambda x: ak.forms.UnmaskedForm.simplified(getattr(x, "form", x)),
        *(
            lambda x, f=f: f(x) if isinstance(x, ak.contents.Content) else None
            for f in (
                list,
                ak.ravel,
                lambda x: ak.isclose(
                    *[
                        ak.contents.IndexedArray.simplified(
                            ak.index.Index64([0, 1, 2]), x
                        )
                    ]
                    * 2
                ),
                lambda x: x.to_list(),
                lambda x: x.to_packed(),
                lambda x: x.to_typetracer(),
                lambda x: x.is_equal_to(x.copy()),
                lambda x: x.nbytes,
                lambda x: x[0],
                lambda x: x[[True, False, True]],
                lambda x: ak._do.mergemany([x, x]),
                ak.contents.UnmaskedArray.simplified,
                ak.to_buffers,
                ak.validity_error,
                ak.materialize,
                lambda x: ak.mask(x, [True, False, True]),
                lambda x: ak.fill_none(x, 0),
                ak.without_parameters,
            )
        ),
    ],
)
def test_layouts_that_contain_themselves(function):
    for x in records_that_contain(lambda x: x):
        try:
            function(x)
        except RecursionError as error:
            # not the limit of Python, which is too late if the stack is small
            assert "nested more than 400 levels" in str(error)
        except (TypeError, ValueError):
            # ufuncs of records and unions
            pass

    # nothing is wrong if the new contents are only deeper than the old ones
    lists = ak.contents.NumpyArray(np.zeros((3, 1, 1, 1))).to_RegularArray()
    changed = records_that_contain(
        lambda x: lists if isinstance(x, ak.contents.Content) else lists.form
    )
    for x in changed:
        function(x)
    assert [x.minmax_depth for x in changed] == [(4, 4), (1, 4), (4, 4), (1, 4)]


def test_form_with_duplicate_fields_that_contains_itself():
    form = ak.forms.RecordForm([ak.forms.NumpyForm("int64")] * 2, ["x", "x"])
    form.contents[1] = form
    with pytest.raises(RecursionError, match="nested more than 400 levels"):
        form == form  # noqa: B015


def test_generator_that_needs_its_own_array():
    form = ak.forms.RecordForm(
        [
            ak.forms.ListOffsetForm(
                "i64", ak.forms.NumpyForm("int64", form_key="x"), form_key="y"
            )
        ],
        ["x"],
    )
    arrays = {}
    arrays["a"] = ak.from_buffers(
        form,
        3,
        {
            "x-data": lambda: arrays["a"].layout.contents[0].content.data,
            "y-offsets": lambda: arrays["a"].layout.contents[0].offsets.data,
        },
    )
    for function in (ak.sum, ak.to_list, ak.to_packed):
        with pytest.raises(RecursionError):
            function(arrays["a"].x)

    form = ak.forms.RecordForm([ak.forms.NumpyForm("int64", form_key="x")], ["x"])
    # a generator can return another virtual array
    data = ak.from_buffers(
        form, 3, {"x-data": lambda: np.arange(3, dtype=np.int64)}
    ).layout
    other = ak.from_buffers(form, 3, {"x-data": lambda: data.contents[0].data})
    assert other.x.to_list() == [0, 1, 2]


@pytest.mark.thread_unsafe(reason="starts its own thread")
@pytest.mark.skipif(sys.platform == "emscripten", reason="cannot start threads")
def test_nested_layouts_fit_into_a_small_stack():
    # Python 3.13 has a fixed limit of 1000 calls in C there
    few_calls = sys.version_info[:2] == (3, 13) and platform.machine() == "ARM64"
    levels = 300 if few_calls else 380
    layout = ak.contents.NumpyArray(np.arange(1))
    for _ in range(levels):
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

    # Python 3.11 counts calls of compiled functions, too
    previous_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(10_000)
    # threads have this much in musl, and more elsewhere
    previous_size = threading.stack_size(1024 * 1024)
    try:
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
    finally:
        threading.stack_size(previous_size)
        sys.setrecursionlimit(previous_limit)
    assert results == [levels + 1] * 4


# Threads: without the GIL, a field that changes must not be read without a lock


def run_in_threads(work, number=6):
    """Call `work(i, barrier)` in threads that start together."""
    barrier = threading.Barrier(number)
    errors = []

    def run(i):
        try:
            barrier.wait()
            work(i, barrier)
        except BaseException as err:
            errors.append(err)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(number)]
    try:
        for thread in threads:
            thread.start()
    except BaseException:
        # the others would wait forever for a thread that could not start
        barrier.abort()
        raise
    for thread in threads:
        thread.join()
    assert errors == []


@pytest.mark.thread_unsafe(reason="starts its own threads")
@pytest.mark.skipif(sys.platform == "emscripten", reason="cannot start threads")
def test_values_that_are_set_later_from_many_threads():
    content = ak.contents.NumpyArray(np.arange(4))
    mask = ak.index.IndexU8(np.array([255], np.uint8))
    layouts = [
        (
            ak.contents.RecordArray([content], None),
            ak.contents.BitMaskedArray(
                mask, content, True, unknown_length, False, lambda: 3
            ),
        )
        for _ in range(300)
    ]

    def work(i, barrier):
        for record, masked in layouts:
            barrier.wait()
            assert record.parameters == {}
            assert record.fields == ["0"]
            assert record.minmax_depth == (1, 1)
            assert masked.length == 3
            assert masked._length_generator is None
            assert record.parameters is record.parameters

    run_in_threads(work)


@pytest.mark.thread_unsafe(reason="starts its own threads")
@pytest.mark.skipif(sys.platform == "emscripten", reason="cannot start threads")
def test_lengths_are_computed_from_many_threads():
    empty = ak.contents.EmptyArray()
    # longer than the record
    numbers = ak.contents.NumpyArray(np.arange(9))
    layouts = []
    for _ in range(1000):
        layouts += [
            ak.contents.RecordArray([], [], unknown_length, lambda: 7),
            ak.contents.RegularArray(empty, 0, unknown_length, lambda: 7),
            ak.contents.RecordArray([numbers], ["x"], unknown_length, lambda: 7),
        ]

    def work(i, barrier):
        for layout in layouts:
            assert (layout.copy() if i % 2 else layout).length == 7

    run_in_threads(work)


@pytest.mark.thread_unsafe(reason="starts its own threads")
@pytest.mark.skipif(sys.platform == "emscripten", reason="cannot start threads")
def test_virtual_arrays_are_loaded_from_many_threads():
    # a thread must not find that the array is missing, and then a generator that
    # another thread has already replaced
    arrays = [
        VirtualNDArray(
            Numpy.instance(),
            (unknown_length,),
            np.dtype(np.int64),
            lambda i=i: np.arange(i, dtype=np.int64),
            shape_generator,
        )
        for i in range(300)
        for shape_generator in (None, lambda i=i: (i,))
    ]
    results = [[] for _ in range(6)]

    def work(i, barrier):
        for array in arrays:
            barrier.wait()
            assert array[1:].shape == (max(0, array.shape[0] - 1),)
            results[i].append(array.materialize())

    run_in_threads(work, len(results))
    for loaded in zip(*results, strict=True):
        assert all(x is loaded[0] for x in loaded)


# Ctrl-C, and memory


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
        lambda: TypeTracer.instance().asarray(3),
    ):
        trace = sys.gettrace()
        sys.settrace(interrupt)
        try:
            with pytest.raises(KeyboardInterrupt):
                function()
        finally:
            sys.settrace(trace)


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

    # exceptions are ignored in callbacks of weak references and of the garbage collector,
    # which other packages can install
    gc.collect()
    gc.disable()
    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.05)
        with pytest.raises(KeyboardInterrupt):
            layout.to_list()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        gc.enable()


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
    # what other tests left, such as the compiler of Numba, can take more than one pass
    while gc.collect():
        pass
    gc.disable()
    try:
        run()
        assert gc.collect() == 0
    finally:
        gc.enable()


@pytest.mark.thread_unsafe(reason="starts its own threads")
@pytest.mark.skipif(sys.platform == "emscripten", reason="cannot start threads")
@pytest.mark.skipif(sys.maxsize < 2**32, reason="not enough memory for the threads")
def test_many_threads_can_wait_for_the_same_buffer():
    # more threads than nested calls are allowed
    number = 410
    everybody = threading.Barrier(number)

    def generator():
        everybody.wait(timeout=60)
        return np.arange(3, dtype=np.int64)

    array = VirtualNDArray(Numpy.instance(), (3,), np.dtype(np.int64), generator)
    previous_size = threading.stack_size(256 * 1024)
    try:
        run_in_threads(lambda i, barrier: array.materialize(), number)
    finally:
        threading.stack_size(previous_size)
    assert array.materialize().tolist() == [0, 1, 2]
