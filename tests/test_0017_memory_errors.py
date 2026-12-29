# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak

# These read or wrote beyond the end of a buffer, or a buffer that was freed


def test_reduce_regular_array_with_unreachable_content():
    lists = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 2, 4, 6])), ak.contents.NumpyArray(np.arange(6))
    )
    array = ak.Array(ak.contents.RegularArray(lists, 2))
    assert array.to_list() == [[[0, 1], [2, 3]]]
    assert ak.sum(array, axis=-2).to_list() == [[2, 4]]
    assert ak.argmax(array, axis=-2).to_list() == [[1, 1]]

    empty = ak.Array(ak.contents.RegularArray(lists, 0, zeros_length=3))
    assert ak.argmin(empty, axis=-2).to_list() == [[], [], []]
    assert ak.sum(empty, axis=-2).to_list() == [[], [], []]


@pytest.mark.parametrize("regular", [False, True])
def test_mask_with_other_advanced_items(regular):
    if regular:
        data = np.arange(12).reshape(4, 3)
        array = ak.Array(data)
    else:
        array = ak.Array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
        data = ak.to_numpy(array)
    mask = [True, False, True]
    for where in (
        (0, mask),
        (-1, mask),
        ([1, 2], mask),
        ([[1], [2]], mask),
        ([True, False, True, False], 1),
        ([True, False, True, False], mask),
        ([True, False, True, False], [2, 0]),
        ([True, False, False, False], [2, 0]),
        (slice(1, 3), mask),
    ):
        where = tuple([np.asarray(x) if isinstance(x, list) else x for x in where])
        assert ak.to_list(array[where]) == data[where].tolist()
    with pytest.raises((ValueError, IndexError)):
        array[np.array([0, 1, 2]), np.array(mask)]


def test_pad_none_of_empty_lists():
    layout = ak.contents.ListArray(
        ak.index.Index64(np.empty(0, np.int64)),
        ak.index.Index64(np.empty(0, np.int64)),
        ak.contents.NumpyArray(np.arange(3)),
    )
    out = ak.pad_none(ak.Array(layout), 2)
    assert out.to_list() == []
    assert out.layout.form.content.is_option


@pytest.mark.parametrize("dtype", ["i8", "m8[s]", "c16"])
def test_virtual_array_that_is_not_cached(dtype):
    data = np.arange(12).astype(dtype)
    for generator, expected in (
        (data.copy, data),
        (lambda: data.copy()[::2], data[::2]),
        (lambda: data.copy()[:0], data[:0]),
    ):
        array = ak._nplikes.virtual.VirtualNDArray(
            ak._nplikes.numpy.Numpy.instance(),
            expected.shape,
            expected.dtype,
            generator,
            __enable_caching__=False,
        )
        out = np.asarray(array)
        # would get the memory of the array, if that is free
        others = [np.full(expected.shape, 7, expected.dtype) for _ in range(10)]
        assert out.tolist() == expected.tolist()
        assert out.dtype == expected.dtype
        del others


def test_unique_of_lists_with_missing_values():
    # the buffers are as short as possible, so that sanitizers see a read beyond them
    for lists, expected in (
        ([[1, 2], [3]], [[1, 2], [3]]),
        ([[1, None], [2]], [[1, None], [2]]),
    ):
        content = [x for xs in lists for x in xs]
        index = np.array([-1 if x is None else i for i, x in enumerate(content)], int)
        data = np.array([0 if x is None else x for x in content], np.int64)
        layout = ak.contents.ListOffsetArray(
            ak.index.Index64(np.cumsum([0, *[len(xs) for xs in lists]])),
            ak.contents.IndexedOptionArray(
                ak.index.Index64(index), ak.contents.NumpyArray(data)
            ),
        )
        assert ak._do.unique(layout, axis=-1).to_list() == expected


def test_unique_of_lists_with_only_missing_values():
    # some of the offsets were not initialized
    lists = [[None], [2], [None], [1, 1], [None, None]] * 20
    out = ak._do.unique(ak.Array(lists).layout, axis=-1)
    assert ak.is_valid(out)
    assert ak.drop_none(out).to_list() == [[], [2], [], [1], []] * 20


def test_unique_of_strings_with_missing_values():
    array = ak.Array([["a", "a"], ["a"], [""], [None, ""]])
    assert ak._do.unique(array.layout, axis=-1).to_list() == ["", "a", None]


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
