"""Run all benchmarks, alternating between environments, and print a table with the speedups over the first one.

usage: run.py [-r ROUNDS] LABEL=PYTHON [LABEL=PYTHON ...]
"""

import argparse
import json
import math
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {
    "100 events": ["bench.py", "100"],
    "10k events": ["bench.py", "10000"],
    "typetracer": ["bench_typetracer.py"],
    "virtual, 10k events": ["bench_virtual.py", "10000"],
}
IMPORT = "import time, numpy, fsspec; t = time.perf_counter(); import awkward; print(1e3 * (time.perf_counter() - t))"

parser = argparse.ArgumentParser()
parser.add_argument("-r", "--rounds", type=int, default=2)
parser.add_argument("envs", nargs="+")
args = parser.parse_args()
envs = dict(e.split("=", 1) for e in args.envs)


def run(python, *argv):
    return subprocess.run(
        [python, *argv], check=True, capture_output=True, text=True
    ).stdout.strip()


for title, (script, *rest) in SETS.items():
    runs = {label: [] for label in envs}
    for _ in range(args.rounds):
        for label, python in envs.items():
            runs[label].append(json.loads(run(python, f"{HERE}/{script}", *rest)))
    best = {
        label: {k: min(r[k] for r in rs) for k in rs[0]} for label, rs in runs.items()
    }
    first, *others = envs
    print(
        f"\n{title:32s}{first + ' us':>12s}"
        + "".join(f"{label:>18s}" for label in others)
    )
    for k, t in best[first].items():
        print(
            f"{k:32s}{t:12.1f}"
            + "".join(f"{best[o][k]:10.1f} {t / best[o][k]:6.2f}x" for o in others)
        )
    geo = [
        math.exp(
            sum(math.log(t / best[o][k]) for k, t in best[first].items())
            / len(best[first])
        )
        for o in others
    ]
    print(f"{'geomean speedup':44s}" + "".join(f"{g:17.2f}x" for g in geo))

print()
for label, python in envs.items():
    times = sorted(float(run(python, "-c", IMPORT)) for _ in range(7))
    print(
        f"{label}: import {times[3]:.0f} ms (median of 7); {run(python, f'{HERE}/rss.py')}; {run(python, f'{HERE}/cycles.py')}"
    )
