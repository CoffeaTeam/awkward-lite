# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

"""
Typed code and fast paths give the results of the general code: the same values, dtypes and
errors, and on a typetracer the same touched buffers.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

import awkward as ak
from awkward._namedaxis import NamedAxesWithDims
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import MaybeNone, TypeTracer
from awkward._nplikes.virtual import VirtualNDArray

DTYPES = [np.dtype(x) for x in "?bBhHiIlLqQefdgFDG"]
# several names stand for the same ufunc
UFUNCS = [
    x
    for x in dict.fromkeys(x for x in vars(np).values() if type(x) is np.ufunc)
    if x.signature is None
]


# Ufuncs


def outcome(function):
    """The results as a tuple, or the type of the exception."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            out = function()
        except Exception as err:
            return type(err)
    return out if isinstance(out, tuple) else (out,)


def assert_same_as_nplike(ufunc, args):
    # Plain arrays are given to NumPy directly. The nplike resolves and converts the
    # types first.
    layouts = [ak.Array(x) if isinstance(x, np.ndarray) else x for x in args]
    expected = outcome(lambda: Numpy.instance().apply_ufunc(ufunc, "__call__", args))
    result = outcome(lambda: ufunc(*layouts))
    if isinstance(expected, type) or isinstance(result, type):
        assert result is expected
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
    values = np.array([0, 1, 2, 3, 5, 7, 100, 127, 1, 0], dtype=np.int64)
    if ufunc.nin == 1:
        for dtype in DTYPES:
            assert_same_as_nplike(ufunc, [values.astype(dtype)])
    elif ufunc.nin == 2:
        for one in DTYPES:
            for two in DTYPES:
                args = [values.astype(one), values[::-1].astype(two)]
                assert_same_as_nplike(ufunc, args)
            for scalar in (0, 2, 127, 128, 300, -1, 2.0, 2.5, float("nan"), True, 1j):
                assert_same_as_nplike(ufunc, [values.astype(one), scalar])
                assert_same_as_nplike(ufunc, [scalar, values.astype(one)])


def test_ufuncs_with_core_dimensions():
    array = ak.Array(np.arange(6.0).reshape(3, 2))
    assert np.vecdot(array, 2.0).to_list() == [2, 10, 18]
    assert np.vecdot(array, 300).to_list() == [300, 1500, 2700]
    assert np.vecdot(array, ak.Array(np.ones((3, 1)))).to_list() == [1, 5, 9]


def test_dtypes_of_ufuncs_on_typetracer_do_not_depend_on_earlier_calls():
    # they are cached, and these dtypes are equal but not the same
    def negative(dtype):
        layout = ak.Array(np.zeros(1, dtype)).layout.to_typetracer(forget_length=True)
        return (-ak.Array(layout)).layout.dtype

    for unit in ("1000ns", "us", "1000ns"):
        assert str(negative(f"m8[{unit}]")) == f"timedelta64[{unit}]"
    for metadata in (None, {"x": 1}, None):
        dtype = (
            np.dtype(np.int64, metadata=metadata) if metadata else np.dtype(np.int64)
        )
        assert (
            negative(dtype).metadata == np.negative(np.zeros(1, dtype)).dtype.metadata
        )


# Touched buffers


def test_ufunc_on_typetracer_touches_all_operands():
    tracer = TypeTracer.instance()
    for wrap in (
        lambda x: x.offsets,
        lambda x: x.offsets.data,
        lambda x: MaybeNone(x.offsets.data),
    ):
        layout, report = ak.typetracer.typetracer_with_report(
            ak.Array([[1.5], [2.5]]).layout.form_with_key("n{id}")
        )
        tracer.apply_ufunc(np.add, "__call__", (wrap(layout), 1))
        assert report.data_touched == report.shape_touched == ["n0"]
    zeros = tracer.zeros(3, dtype=np.int64)
    assert tracer.apply_ufunc(np.add, "__call__", (zeros, ["a"])).dtype == object


def test_field_of_a_record_touches_nothing():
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


# Broadcasting


def test_broadcast_scalars_with_multidimensional_layouts():
    layout = ak.contents.NumpyArray(np.arange(6).reshape(2, 3))
    out = ak.where(ak.Array(layout) > 1, ak.Array(layout), 0)
    assert out.to_list() == [[0, 0, 2], [3, 4, 5]]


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


def test_broadcast_error_names_scalars():
    inputs = [ak.to_layout(["a", "b"]), 1]
    with pytest.raises(ValueError, match=r"cannot broadcast: .*ListOffsetArray.*int"):
        depth_context, lateral_context = NamedAxesWithDims.prepare_contexts(inputs)
        ak._broadcasting.broadcast_and_apply(
            inputs,
            lambda inputs, **kwargs: None,
            depth_context=depth_context,
            lateral_context=lateral_context,
        )


def test_actions_can_change_options():
    lists, numbers = ak.Array([[1, 2], [3]]), ak.Array([10, 20])

    def without_left_broadcast(layouts, options, **kwargs):
        options["left_broadcast"] = False

    with pytest.raises(ValueError, match="cannot broadcast"):
        ak.transform(without_left_broadcast, lists, numbers, expect_return_value=False)

    # vector does this, when it has reached the numbers
    def without_a_rule(layouts, options, **kwargs):
        if all(layout.is_numpy for layout in layouts):
            options.pop("broadcast_parameters_rule", None)

    ak.transform(without_a_rule, lists, numbers, expect_return_value=False)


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


# C integers


def test_results_do_not_keep_virtual_offsets():
    form, length, container = ak.to_buffers(ak.Array([[1.5], [None], [], [2.5]]))
    lazy = {k: (lambda v=v: v) for k, v in container.items()}
    array = ak.from_buffers(form, length, lazy)
    out = ak.fill_none(array, 0)
    assert type(out.layout.offsets.data) is np.ndarray
    # it could not be loaded again if it had both lazy and loaded buffers
    assert ak.from_buffers(*ak.to_buffers(out)).to_list() == [[1.5], [0], [], [2.5]]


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


def test_floats_are_not_truncated():
    array = ak.Array([[1, 2, 3], []])
    for function in (
        lambda: array[:, :2.5],
        lambda: ak.pad_none(array, 2.5, axis=1),
        lambda: ak.combinations(array, 2.5),
        lambda: ak.max(array, axis=-1, initial=0.5, mask_identity=False),
    ):
        with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
            function()


def test_length_of_regular_array_with_virtual_content():
    virtual = VirtualNDArray(
        Numpy.instance(),
        (unknown_length,),
        np.int64,
        lambda: np.arange(0, dtype=np.int64),
    )
    content = ak.contents.NumpyArray(virtual)
    assert ak.contents.RegularArray(content, 0, 11).length == 11
    assert ak.contents.RegularArray(content, 0, unknown_length, lambda: 11).length == 11
