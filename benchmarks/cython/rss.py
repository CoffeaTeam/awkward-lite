"""Peak memory of 200 chained calls (inputs are 8 MB temporaries), dropped right away (default GC)."""

import resource
import sys

import numpy as np

import awkward as ak

a = ak.Array(np.random.rand(1_000_000))
a * 1.0
r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
for _ in range(200):
    (a * 1.0) + 1.0
growth = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - r0
# bytes on macOS, KiB on Linux
print(f"peak RSS grew by {growth / (1e6 if sys.platform == 'darwin' else 1e3):.0f} MB")
