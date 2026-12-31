# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.virtual import VirtualNDArray


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("mask_identity", [False, True])
def test_covar_and_corr_of_lists_with_different_lengths(weighted, mask_identity):
    x = ak.Array([[1.0, 2.0, 5.0], [3.0], [], [7.0, 1.0], [2.0, None]])
    y = ak.Array([[2.0, 1.0, 3.0], [5.0], [], [6.0, 4.0], [1.0, 9.0]])
    weight = ak.Array([[1.0, 2.0, 1.0], [0.5], [], [2.0, 1.0], [3.0, 4.0]])
    kwargs = {"weight": weight if weighted else None, "mask_identity": mask_identity}

    def columns(array):
        rows = array.to_list()
        return [[r[i] for r in rows if len(r) > i] for i in range(3)]

    covar = ak.covar(x, y, axis=0, **kwargs)
    corr = ak.corr(x, y, axis=0, **kwargs)
    groups = zip(columns(x), columns(y), columns(weight), strict=True)
    for i, values in enumerate(groups):
        values = [v for v in zip(*values, strict=True) if v[0] is not None]
        values = np.array(values).T
        options = {"aweights": values[2]} if weighted else {}
        expected = np.cov(values[0], values[1], ddof=0, **options)
        assert covar[i] == pytest.approx(expected[0, 1])
        if len(values[0]) > 1:
            assert corr[i] == pytest.approx(
                expected[0, 1] / np.sqrt(expected[0, 0] * expected[1, 1])
            )

    assert ak.covar(x, x, axis=0).to_list() == pytest.approx(
        ak.var(x, axis=0).to_list()
    )
    assert ak.covar(x, y, axis=0, keepdims=True, **kwargs).to_list() == [
        covar.to_list()
    ]
    # another level of lists
    nested = [ak.unflatten(array, [2, 3], axis=0) for array in (x, y)]
    for function in (ak.covar, ak.corr):
        result = function(*nested, axis=1)
        for i in range(2):
            expected = function(nested[0][i], nested[1][i], axis=0)
            np.testing.assert_allclose(result[i], expected)


def test_covar_and_corr_of_typetracers():
    array = ak.Array([[1.0, 2.0], [3.0]])
    tracer = ak.Array(array.layout.to_typetracer(forget_length=True))
    for function in (ak.covar, ak.corr):
        result, expected = (function(x, x, axis=0).layout for x in (tracer, array))
        assert result.form == expected.form


def test_columns_of_unions():
    form = ak.Array([{"u": 1, "v": 2}, {"u": {"x": [1.5]}, "v": 3}]).layout.form
    assert form.columns() == ["u", "u.x", "v"]
    assert len(form.columns()) == len(form.column_types())
    assert form.select_columns(form.columns()) == form


@pytest.mark.parametrize("values", [["q", "r"], ["q", None]])
def test_strings_and_categoricals(values):
    pytest.importorskip("pyarrow")
    categorical = ak.str.to_categorical(ak.Array(values))
    for other in (["q"], ["q", None], [{"x": 1}, "q"]):
        arrays = [ak.Array(other), categorical]
        result = ak.concatenate(arrays)
        assert result.to_list() == other + values
        assert ak.is_valid(result)
        assert "categorical" not in str(result.type)
        tracers = [ak.Array(x.layout.to_typetracer(forget_length=True)) for x in arrays]
        assert ak.concatenate(tracers).layout.form == result.layout.form


def test_virtual_where():
    where = VirtualNDArray(
        Numpy.instance(),
        (3,),
        np.dtype(np.bool_),
        lambda: np.array([True, False, True]),
    )
    result = np.add(np.arange(3.0), 1, out=np.zeros(3), where=where)
    assert result.tolist() == [1, 0, 3]
