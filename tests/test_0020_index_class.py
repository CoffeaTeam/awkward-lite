# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

import awkward as ak
from awkward.index import Index, Index8, Index32, Index64, IndexU8, IndexU32


@pytest.mark.parametrize(
    "dtype, cls",
    [
        (np.int8, Index8),
        (np.uint8, IndexU8),
        (np.int32, Index32),
        (np.uint32, IndexU32),
        (np.int64, Index64),
        (np.longlong, Index64),
    ],
)
def test_class_of_index(dtype, cls):
    data = np.array([1, 2, 3], dtype)
    index = Index(data)
    assert type(index) is cls
    assert index.dtype == np.dtype(dtype)
    assert np.shares_memory(index.data, data)
    for out in (
        copy.copy(index),
        copy.deepcopy(index),
        pickle.loads(pickle.dumps(index)),
    ):
        assert type(out) is cls
        assert out.data.tolist() == [1, 2, 3]
    tracer = ak.contents.NumpyArray(data).to_typetracer(forget_length=True).data
    assert type(Index(tracer)) is cls


def test_wrong_dtype():
    with pytest.raises(TypeError, match="must be int8, uint8"):
        Index(np.array([1.5]))


def test_subclass_with_another_constructor():
    class Named(Index64):
        def __init__(self, data, name, **kwargs):
            super().__init__(data, **kwargs)
            self.name = name

    index = Named(np.array([1, 2], np.int64), "x")
    assert (type(index), index.name) == (Named, "x")
