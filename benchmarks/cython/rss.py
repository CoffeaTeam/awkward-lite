"""Peak memory of 200 chained calls (inputs are 8 MB temporaries), dropped right away (default GC)."""

import resource

import numpy as np

import awkward as ak

a = ak.Array(np.random.rand(1_000_000))
a * 1.0
r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
for _ in range(200):
    (a * 1.0) + 1.0
print(
    f"peak RSS grew by {(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - r0) / 1e6:.0f} MB"
)
