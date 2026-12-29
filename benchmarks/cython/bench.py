"""Per-call time of common awkward operations. usage: bench.py N_EVENTS  (prints JSON: name -> us)"""

import json
import sys
import timeit

import numpy as np
import vector

import awkward as ak

vector.register_awkward()
n = int(sys.argv[1])
rng = np.random.default_rng(0)
counts = rng.poisson(4, n)
m = int(counts.sum())
off = ak.index.Index64(np.concatenate([[0], np.cumsum(counts)]))
L = lambda c: ak.Array(ak.contents.ListOffsetArray(off, ak.contents.NumpyArray(c)))
pt, eta, phi, mass = (
    L(rng.exponential(40, m)),
    L(rng.normal(0, 2, m)),
    L(rng.uniform(-3, 3, m)),
    L(rng.uniform(0, 5, m)),
)
jets = ak.zip({"pt": pt, "eta": eta, "phi": phi, "mass": mass}, with_name="Momentum4D")
met = ak.Array(rng.exponential(40, n))
events = ak.zip({"jets": jets, "met": met}, depth_limit=1)
mask, evmask = pt > 30, met > 30
opt = ak.firsts(pt)
xyz = jets.to_xyzt()
cases = {
    "layout getitem field": lambda: jets.layout["pt"],
    "events.jets.pt": lambda: events.jets.pt,
    "met > 30": lambda: met > 30,
    "pt > 30": lambda: pt > 30,
    "pt * eta": lambda: pt * eta,
    "pt * met (broadcast)": lambda: pt * met,
    "pt[pt > 30]": lambda: pt[mask],
    "jets[pt > 30]": lambda: jets[mask],
    "events[met > 30]": lambda: events[evmask],
    "jets[:, :2]": lambda: jets[:, :2],
    "option + 1": lambda: opt + 1,
    "ak.sum axis=1": lambda: ak.sum(pt, axis=1),
    "ak.num": lambda: ak.num(pt),
    "ak.zip 4 fields": lambda: ak.zip({"a": pt, "b": eta, "c": phi, "d": mass}),
    "ak.where": lambda: ak.where(mask, pt, 0.0),
    "ak.firsts": lambda: ak.firsts(pt),
    "ak.argsort": lambda: ak.argsort(pt),
    "ak.combinations 2": lambda: ak.combinations(jets, 2),
    "ak.fill_none": lambda: ak.fill_none(opt, 0.0),
    "ak.flatten": lambda: ak.flatten(pt),
    "vector xyzt + xyzt": lambda: xyz + xyz,
}
out = {}
for name, fn in cases.items():
    fn()
    t1 = timeit.timeit(fn, number=5) / 5
    k = max(5, int(0.02 / t1))
    out[name] = min(timeit.repeat(fn, number=k, repeat=9)) / k * 1e6
print(json.dumps(out))
