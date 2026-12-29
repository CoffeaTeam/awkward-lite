"""Do operations keep their input buffers alive until the garbage collector runs?"""

import gc

import numpy as np

import awkward as ak

off = np.arange(0, 4001, 4)


def arr():
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(off), ak.contents.NumpyArray(np.random.rand(4000))
        )
    )


ops = {
    "a + 1": lambda a: a + 1,
    "a * a": lambda a: a * a,
    "a > 0.5": lambda a: a > 0.5,
    "ak.zip": lambda a: ak.zip({"x": a, "y": a}),
    "ak.where": lambda a: ak.where(a > 0.5, a, 0),
    "ak.with_field": lambda a: ak.with_field(ak.zip({"x": a}), a, "y"),
    "ak.cartesian": lambda a: ak.cartesian([a, a]),
    "ak.combinations": lambda a: ak.combinations(a, 2),
    "ak.sum": lambda a: ak.sum(a, axis=1),
    "ak.firsts": lambda a: ak.firsts(a),
    "ak.fill_none": lambda a: ak.fill_none(ak.firsts(a), 0),
    "a[a>0.5]": lambda a: a[a > 0.5],
    "ak.flatten": lambda a: ak.flatten(a),
    "ak.to_list": lambda a: ak.to_list(a),
    "ak.pad_none": lambda a: ak.pad_none(a, 5),
    "ak.num": lambda a: ak.num(a),
    "ak.broadcast_arrays": lambda a: ak.broadcast_arrays(a, a),
    "ak.to_packed": lambda a: ak.to_packed(a),
    "ak.concatenate": lambda a: ak.concatenate([a, a], axis=1),
}
bad = []
for k, f in ops.items():
    a = arr()
    f(a)
    f(a)
    gc.collect()
    gc.disable()
    for _ in range(10):
        f(a)
    n = gc.collect()
    gc.enable()
    if n:
        bad.append(f"{k}: {n / 10:.0f}")
print("objects left in cycles per call ->", ", ".join(bad) or "none")
