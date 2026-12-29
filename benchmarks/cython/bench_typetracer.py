"""Per-call time of tracing with typetracer arrays. usage: bench_typetracer.py  (prints JSON: name -> us)"""

import json
import timeit

import numpy as np

import awkward as ak

n = 100
rng = np.random.default_rng(0)
counts = rng.poisson(4, n)
m = int(counts.sum())
L = lambda c: ak.unflatten(c, counts)
jets = ak.zip({k: L(rng.exponential(40, m)) for k in ("pt", "eta", "phi", "mass")})
events = ak.zip(
    {"jets": jets, "met": rng.exponential(40, n), "opt": ak.firsts(jets.pt)},
    depth_limit=1,
)
form = ak.to_layout(events).form_with_key("node{id}")
tt = ak.Array(form.length_zero_array().to_typetracer(forget_length=True))
jets, met, opt = tt.jets, tt.met, tt.opt
pt, eta = jets.pt, jets.eta
mask = pt > 30


def chain():
    array, _ = ak.typetracer.typetracer_with_report(form)
    a = ak.Array(array)
    good = a.jets[a.jets.pt > 30]
    pairs = ak.combinations(good, 2, fields=["a", "b"])
    mass = np.sqrt(
        2 * pairs.a.pt * pairs.b.pt * (np.cosh(pairs.a.eta - pairs.b.eta) - 1)
    )
    lead = ak.fill_none(ak.firsts(good.pt), 0.0)
    return ak.sum(mass, axis=1) + lead * a.met


cases = {
    "tt jets.pt": lambda: jets.pt,
    "tt met > 30": lambda: met > 30,
    "tt pt * eta": lambda: pt * eta,
    "tt pt * met (broadcast)": lambda: pt * met,
    "tt jets[pt > 30]": lambda: jets[mask],
    "tt jets[:, :2]": lambda: jets[:, :2],
    "tt option + 1": lambda: opt + 1,
    "tt ak.zip 2 fields": lambda: ak.zip({"a": pt, "b": eta}),
    "tt ak.sum axis=1": lambda: ak.sum(pt, axis=1),
    "tt ak.firsts": lambda: ak.firsts(pt),
    "tt ak.combinations 2": lambda: ak.combinations(jets, 2),
    "tt ak.fill_none": lambda: ak.fill_none(opt, 0.0),
    "tt length_one_array": lambda: form.length_one_array(highlevel=False),
    "tt analysis chain": chain,
}
out = {}
for name, fn in cases.items():
    fn()
    k = max(3, int(0.02 / (timeit.timeit(fn, number=5) / 5)))
    out[name] = min(timeit.repeat(fn, number=k, repeat=7)) / k * 1e6
print(json.dumps(out))
