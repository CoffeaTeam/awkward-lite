# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

import threading

import numpy as np
import pytest

import awkward as ak
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.virtual import VirtualNDArray


def categorical(values):
    """all values as categories, also if they are not unique"""
    return ak.contents.IndexedArray(
        ak.index.Index64(np.arange(len(values))),
        ak.Array(values).layout,
        parameters={"__array__": "categorical"},
    )


def test_dask_tokens():
    array = ak.Array([{"x": 1}])
    token = array.__dask_tokenize__()
    assert array.__dask_tokenize__() == token
    array["y"] = 2
    assert array.__dask_tokenize__() != token
    # arrays that are deleted right away often have the same `id`
    assert len({ak.Array([i]).__dask_tokenize__() for i in range(100)}) == 100


@pytest.mark.parametrize("offset", [0, 1e9])
@pytest.mark.parametrize("axis", [None, -1, 0])
@pytest.mark.parametrize("weighted", [False, True])
def test_statistics_of_large_numbers(offset, axis, weighted):
    rng = np.random.default_rng(42)
    x = offset + rng.normal(size=(5, 20))
    y = 2 * x + rng.normal(size=(5, 20))
    weight = rng.random(size=(5, 20)) if weighted else None
    jagged = [ak.from_regular(z) if z is not None else None for z in (x, y, weight)]

    mean = np.average(x, axis=axis, weights=weight, keepdims=True)
    var = np.average((x - mean) ** 2, axis=axis, weights=weight)
    np.testing.assert_allclose(ak.var(jagged[0], jagged[2], axis=axis), var, rtol=1e-6)
    np.testing.assert_allclose(
        ak.std(jagged[0], jagged[2], axis=axis), np.sqrt(var), rtol=1e-6
    )

    fit = ak.linear_fit(*jagged, axis=axis)
    other = ak.linear_fit(jagged[0] - offset, *jagged[1:], axis=axis)
    np.testing.assert_allclose(fit.slope, other.slope, rtol=1e-5)
    np.testing.assert_allclose(fit.slope_error, other.slope_error, rtol=1e-5)


def test_variance_of_float32():
    for value in (45.3, 1234.567):
        array = ak.Array(np.full((1, 3), value, dtype=np.float32))
        assert ak.var(array, axis=1)[0] == pytest.approx(0, abs=1e-7)
        assert ak.std(array[:, :1], axis=1).to_list() == [0]
    # there is no mean to subtract, or it does not broadcast
    assert ak.var(ak.Array([[], [None]]), axis=None, mask_identity=True) is None
    array = ak.Array([[1.0, 2.0], [3.0]])
    assert ak.var(array, axis=0).to_list() == [1, 0]


@pytest.mark.parametrize("unsigned", [False, True])
@pytest.mark.parametrize("bits", [8, 16, 32, 64])
def test_arrow_dictionaries(bits, unsigned, tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    index_type = getattr(pyarrow, f"{'u' if unsigned else ''}int{bits}")()
    values = ["b", "a", None, "b"]
    array = pyarrow.array(values, pyarrow.dictionary(index_type, pyarrow.string()))
    result = ak.from_arrow(array)
    assert result.to_list() == values
    assert ak.from_arrow(array[1:]).to_list() == values[1:]
    assert str(result.type) == "4 * categorical[type=?string]"
    ak.to_parquet(ak.zip({"x": result}), tmp_path / "x.parquet")

    pyarrow_parquet = pytest.importorskip("pyarrow.parquet")
    pyarrow_parquet.write_table(pyarrow.table({"x": array}), tmp_path / "y.parquet")
    assert ak.from_parquet(tmp_path / "y.parquet").x.to_list() == values


def test_arrow_dictionaries_in_missing_structs():
    pyarrow = pytest.importorskip("pyarrow")
    type_ = pyarrow.struct(
        [("x", pyarrow.dictionary(pyarrow.int8(), pyarrow.string()))]
    )
    for values in ([None, {"x": None}], [None, {"x": "a"}], [None]):
        assert ak.from_arrow(pyarrow.array(values, type_)).to_list() == values


@pytest.mark.parametrize(
    "unique",
    [
        [[1], [1, 2], []],
        [[1, 1], [2]],
        [{"x": 1, "y": 1}, {"x": 1, "y": 2}],
        [{"x": 1}, {"x": "a"}, {"x": None}],
        ["a", "b"],
        [1.5, 2.5],
    ],
)
def test_validity_of_categoricals(unique):
    assert ak.validity_error(categorical(unique)) == ""
    duplicates = [*unique, unique[-1]]
    assert "unique" in ak.validity_error(categorical(duplicates))
    for values in (unique, duplicates):
        assert ak.is_valid(categorical(values).to_typetracer(forget_length=False))


def test_concatenate_categorical_and_union():
    union = ak.Array([{"x": 1}, "a"])
    strings = categorical(["a", "b"])
    result = ak.concatenate([strings, union])
    assert result.to_list() == ["a", "b", {"x": 1}, "a"]
    assert ak.is_valid(result)
    with pytest.raises(NotImplementedError, match="merging categorical arrays"):
        ak.concatenate([strings, strings])


def test_concatenate_with_union_of_128_types():
    arrays = [ak.Array([{f"x{i}": i}]) for i in range(128)]
    result = ak.concatenate([arrays[5], ak.concatenate(arrays)])
    assert result.to_list() == [{"x5": 5}, *({f"x{i}": i} for i in range(128))]
    assert ak.is_valid(result)


@pytest.mark.parametrize("initial", [-1, 0, 1])
@pytest.mark.parametrize("resize", [0, 1, 8])
def test_small_buffers(initial, resize):
    values = [[i, "abc" * i, None, {"x": 1.5}] for i in range(50)]
    options = {"initial": initial, "resize": resize}
    assert ak.from_iter(values, **options).to_list() == values
    builder = ak.ArrayBuilder(**options)
    for i in range(50):
        builder.integer(i)
    assert builder.snapshot().to_list() == list(range(50))


def test_small_buffers_in_numba():
    numba = pytest.importorskip("numba")

    @numba.njit
    def fill(buffer):
        for i in range(50):
            buffer.append(i)

    for function in (fill, fill.py_func):
        buffer = ak.numba.GrowableBuffer("int64", initial=0)
        function(buffer)
        assert buffer.snapshot().tolist() == list(range(50))


@pytest.mark.thread_unsafe(reason="starts its own threads")
def test_threads_load_the_same_array():
    number = 4

    def run(function):
        errors = []
        barrier = threading.Barrier(number)

        def target():
            try:
                barrier.wait(timeout=60)
                function()
            except BaseException as err:
                errors.append(err)
                barrier.abort()

        threads = [threading.Thread(target=target) for _ in range(number)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []

    for _ in range(50):
        loading = threading.Barrier(number)

        def generator(loading=loading):
            # all threads load the array before the first one can store it
            loading.wait(timeout=60)
            return np.arange(3)

        array = VirtualNDArray(
            Numpy.instance(), (unknown_length,), np.arange(3).dtype, generator
        )
        results = []
        run(lambda array=array, results=results: results.append(array.materialize()))
        assert all(x is array.materialize() for x in results)
        assert array.shape == (3,)
