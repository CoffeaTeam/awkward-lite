"""Per-call time of operations on virtual arrays. usage: bench_virtual.py N_EVENTS  (prints JSON: name -> us)"""

import json
import sys
import timeit

import numpy as np

import awkward as ak

n = int(sys.argv[1])
rng = np.random.default_rng(0)
counts = rng.poisson(4, n)
m = int(counts.sum())
L = lambda c: ak.unflatten(c, counts)
events = ak.zip(
    {
        "jets": ak.zip(
            {k: L(rng.exponential(40, m)) for k in ("pt", "eta", "phi", "mass")}
        ),
        "met": rng.exponential(40, n),
    },
    depth_limit=1,
)
form, length, buffers = ak.to_buffers(events)
virtual = {k: (lambda v=v: v) for k, v in buffers.items()}
make = lambda: ak.from_buffers(form, length, virtual)
lazy, loaded = make(), ak.materialize(make())
read = make()
ak.sum(read.jets.pt), ak.sum(read.jets.eta)
mask = read.jets.pt > 30


def analysis():
    a = make()
    good = a.jets[a.jets.pt > 30]
    return ak.sum(good.pt * good.eta, axis=1) + a.met


cases = {
    "virt from_buffers": make,
    "virt events.jets.pt (lazy)": lambda: lazy.jets.pt,
    "virt events[10:50] (lazy)": lambda: lazy[10:50],
    "virt read + pt > 30": lambda: make().jets.pt > 30,
    "virt pt * eta (read before)": lambda: read.jets.pt * read.jets.eta,
    "virt jets[mask] (lazy fields)": lambda: read.jets[mask],
    "virt materialize": lambda: ak.materialize(make()),
    "virt short analysis": analysis,
    "real pt * eta": lambda: loaded.jets.pt * loaded.jets.eta,
}
out = {}
for name, fn in cases.items():
    fn()
    k = max(3, int(0.02 / (timeit.timeit(fn, number=5) / 5)))
    out[name] = min(timeit.repeat(fn, number=k, repeat=7)) / k * 1e6
print(json.dumps(out))
