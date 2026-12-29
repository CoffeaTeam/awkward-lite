"""Record what many operations do on many kinds of arrays, to compare two environments.

usage: record_behavior.py OUT.json   (then compare two files with: record_behavior.py A.json B.json)

For each operation and array: the result, its form or the error message, the buffers that a typetracer
reports as touched, and the buffers that are read from virtual arrays.
"""

import json
import re
import sys
import warnings

if len(sys.argv) == 3:
    one, two = (json.load(open(x)) for x in sys.argv[1:])
    different = [k for k in sorted(one.keys() | two.keys()) if one.get(k) != two.get(k)]
    print(len(one), "records,", len(different), "different")
    for k in different[:40]:
        print(k, "\n   ", str(one.get(k))[:400], "\n   ", str(two.get(k))[:400])
    sys.exit(bool(different))

import numpy as np

import awkward as ak

warnings.simplefilter("ignore")
np.seterr(all="ignore")
c, index = ak.contents, ak.index


def arrays():
    numbers = c.NumpyArray(np.array([1.5, -2.0, 3.0, 0.0, 5.5, 6.0, 7.0]))
    ints = c.NumpyArray(np.array([3, 1, 2, 0, 5, 4, 6], np.int32))
    offsets = index.Index64(np.array([0, 3, 3, 5, 7]))
    lists = c.ListOffsetArray(offsets, numbers)
    listarray = c.ListArray(
        index.Index32(np.array([4, 0, 2, 2], np.int32)),
        index.Index32(np.array([6, 2, 2, 5], np.int32)),
        numbers,
    )
    record = c.RecordArray([lists, ints], ["x", "y"])
    option = c.IndexedOptionArray(index.Index64(np.array([2, -1, 0, 4])), numbers)
    strings = ak.to_layout(["one", "two", "", "three"])
    named = c.RecordArray([numbers, ints], ["x", "y"], parameters={"__record__": "P"})
    out = {
        "flat": numbers[:4],
        "ints": ints[:4],
        "bools": c.NumpyArray(np.array([True, False, True, True])),
        "lists": lists,
        "shifted lists": c.ListOffsetArray(
            index.IndexU32(np.array([1, 3, 3, 4, 7], np.uint32)), ints
        ),
        "listarray": listarray,
        "regular": c.RegularArray(numbers[:4], 1),
        "regular2": c.RegularArray(c.NumpyArray(np.arange(8)), 2),
        "2d": c.NumpyArray(np.arange(12).reshape(4, 3)),
        "record": record,
        "tuple": c.RecordArray([ints, lists], None),
        "list of records": c.ListOffsetArray(offsets, named),
        "option": option,
        "bytemasked": c.ByteMaskedArray(
            index.Index8(np.array([1, 0, 0, 1], np.int8)), ints, valid_when=False
        ),
        "bitmasked": c.BitMaskedArray(
            index.IndexU8(np.array([5], np.uint8)), numbers, True, 4, True
        ),
        "unmasked": c.UnmaskedArray(ints[:4]),
        "option lists": c.IndexedOptionArray(
            index.Index64(np.array([3, -1, 0, 1])), lists
        ),
        "lists of option": c.ListOffsetArray(
            offsets,
            c.IndexedOptionArray(
                index.Index64(np.array([2, -1, 0, 4, 6, -1, 1])), numbers
            ),
        ),
        "indexed": c.IndexedArray(index.Index64(np.array([3, 0, 0, 2])), record),
        "strings": strings,
        "lists of strings": ak.to_layout([["a", "bc"], [], ["d"], ["a"]]),
        "union": c.UnionArray(
            index.Index8(np.array([0, 1, 0, 1], np.int8)),
            index.Index64(np.array([0, 0, 1, 1])),
            [numbers, strings],
        ),
        "nested": c.ListOffsetArray(index.Index64(np.array([0, 1, 1, 3, 4])), lists),
        "empty lists": ak.to_layout([[], [], [], []]),
        "nothing": lists[:0],
    }
    return {k: ak.Array(v) for k, v in out.items()}


mask = ak.Array([[True, False, True], [], [False, True], [True, True]])
picks = ak.Array([[0, -1], [], [1], [0]])
flat = ak.Array([10, 20, 30, 40])
pairs = ak.Array([[1, 2, 3], [], [4, 5], [6, 7]])
OPERATIONS = {
    "a + 1": lambda a: a + 1,
    "a * 2.5": lambda a: a * 2.5,
    "a + a": lambda a: a + a,
    "a * flat": lambda a: a * flat,
    "pairs - a": lambda a: pairs - a,
    "a == a": lambda a: a == a,
    "sqrt": np.sqrt,
    "a & True": lambda a: a & True,
    "divmod": lambda a: np.divmod(a, 2),
    "a[0]": lambda a: a[0],
    "a[-1]": lambda a: a[-1],
    "a[9]": lambda a: a[9],
    "a[1:3]": lambda a: a[1:3],
    "a[::-2]": lambda a: a[::-2],
    "a[[2, 0]]": lambda a: a[[2, 0]],
    "a[[9]]": lambda a: a[[9]],
    "a[[]]": lambda a: a[[]],
    "a[bools]": lambda a: a[[True, False, True, False]],
    "a[mask]": lambda a: a[mask],
    "a[picks]": lambda a: a[picks],
    "a[option]": lambda a: a[ak.Array([1, None, 0])],
    "a[:, 0]": lambda a: a[:, 0],
    "a[:, :1]": lambda a: a[:, :1],
    "a[:, [0]]": lambda a: a[:, [0]],
    "a[..., 0]": lambda a: a[..., 0],
    "a[None]": lambda a: a[None],
    "a.x": lambda a: a["x"],
    "a[[y]]": lambda a: a[["y"]],
    "num": ak.num,
    "count": lambda a: ak.count(a, axis=-1),
    "sum": lambda a: ak.sum(a, axis=-1),
    "sum axis=0": lambda a: ak.sum(a, axis=0),
    "sum None": lambda a: ak.sum(a, axis=None),
    "max": lambda a: ak.max(a, axis=-1, mask_identity=False),
    "argmin": lambda a: ak.argmin(a, axis=-1),
    "any": lambda a: ak.any(a, axis=-1),
    "sort": ak.sort,
    "argsort": lambda a: ak.argsort(a, ascending=False),
    "flatten": ak.flatten,
    "flatten None": lambda a: ak.flatten(a, axis=None),
    "ravel": ak.ravel,
    "firsts": ak.firsts,
    "singletons": ak.singletons,
    "is_none": ak.is_none,
    "fill_none": lambda a: ak.fill_none(a, 0),
    "drop_none": ak.drop_none,
    "pad_none": lambda a: ak.pad_none(a, 3),
    "pad_none clip": lambda a: ak.pad_none(a, 2, clip=True),
    "local_index": ak.local_index,
    "combinations": lambda a: ak.combinations(a, 2),
    "cartesian": lambda a: ak.cartesian([a, pairs]),
    "zip": lambda a: ak.zip({"p": a, "q": pairs}),
    "zip flat": lambda a: ak.zip({"p": a, "q": flat}, depth_limit=1),
    "where": lambda a: ak.where(a == a, a, 0),
    "mask": lambda a: ak.mask(a, a == a),
    "concatenate": lambda a: ak.concatenate([a, pairs]),
    "concatenate 1": lambda a: ak.concatenate([a, pairs], axis=1),
    "broadcast": lambda a: ak.broadcast_arrays(a, pairs)[0],
    "with_field": lambda a: ak.with_field(a, flat, "new"),
    "to_regular": ak.to_regular,
    "from_regular": ak.from_regular,
    "run_lengths": ak.run_lengths,
    "to_packed": ak.to_packed,
    "values_astype": lambda a: ak.values_astype(a, np.float32),
    "without_parameters": ak.without_parameters,
    "unzip": lambda a: ak.unzip(a)[0],
    "isclose": lambda a: ak.isclose(a, a),
    "nan_to_num": ak.nan_to_num,
    "std": lambda a: ak.std(a, axis=-1),
    "to_numpy": lambda a: ak.Array(ak.to_numpy(a, allow_missing=True)),
    "to_arrow": lambda a: ak.from_arrow(ak.to_arrow(a)),
    "is_valid": lambda a: ak.Array([ak.is_valid(a)]),
    "transform": lambda a: ak.transform(lambda layout, **kw: None, a),
    "strings": lambda a: ak.str.upper(a),
}


def clean(text):
    return re.sub(r"0x[0-9a-f]+", "0x", str(text))


def describe(function, array):
    try:
        out = function(array)
    except Exception as err:
        return [type(err).__name__, clean(err)]
    if isinstance(out, tuple):
        out = out[0]
    if isinstance(out, (ak.Array, ak.Record)):
        layout = out.layout.array if isinstance(out, ak.Record) else out.layout
        form = layout.form.to_dict(verbose=False)
        if layout.backend.name == "typetracer":
            return [form, str(out.type)]
        return [form, clean(ak.to_list(out)), str(out.type)]
    return [type(out).__name__, clean(out)]


def describe_virtual(function, form, length, container):
    read = []

    def load(k):
        return lambda: (read.append(k), container[k])[1]

    virtual = ak.from_buffers(form, length, {k: load(k) for k in container})

    def run(array):
        out = function(array)
        # looking at the result reads the rest
        read.append("done")
        return out

    out = describe(run, virtual)
    return [out, read[: read.index("done")] if "done" in read else read]


records = {}
for name, array in arrays().items():
    form, length, container = ak.to_buffers(array)
    for operation, function in OPERATIONS.items():
        key = f"{operation} | {name}"
        records[key] = describe(function, array)

        for forget_length in (False, True):
            layout, report = ak.typetracer.typetracer_with_report(form)
            if not forget_length:
                layout = array.layout.to_typetracer(forget_length=False)
            records[f"{key} | typetracer {forget_length}"] = [
                describe(function, ak.Array(layout)),
                sorted(report.shape_touched),
                sorted(report.data_touched),
            ]

        records[f"{key} | virtual"] = describe_virtual(
            function, form, length, container
        )

json.dump(records, open(sys.argv[1], "w"), default=str)
print(len(records), "records")
