# Progress: awkward-lite internals in Cython

The task is described in `~/repos/integration-challenge/local_bench/work/lite_cython/PROMPT.md`, the design in `CYTHON_PLAN.md`.

## State

| Phase | State |
|---|---|
| 0 baseline | done |
| 1 design | done, **waiting for approval**. Do not start phase 2 before that |
| 2 compile unchanged | not started |
| 3 real Cython, then stop | not started |
| 4 the rest | not started, needs its own approval |

No file in `src/` has changed yet.

## Environments

All in `V=~/repos/integration-challenge/local_bench/work/venvs`:

| Path | What |
|---|---|
| `lite-cython-base` | Python 3.14.10, pure Python awkward-lite (same sources as `main` at f8bc4a89d) and the downstream packages. Do not change it |
| `lite-cython-dev` | same packages and build tools, awkward editable from this checkout |
| `lite-cython-ft-base` | Python 3.14.8t, pure Python awkward-lite |
| `lite-cython-build/` | CMake build directories of `lite-cython-dev`, separate from `build/` |
| `lite-cython-downstream/` | snapshots of vector, dask-awkward, uproot and coffea. Downstream tests run here, the clones are never touched |
| `lite-cython-prototype/` | sources of the phase 1 prototype |
| `lite-cython-logs/` | full output of the baseline runs |

The global `py3.14` micromamba environment is an editable install of this same checkout. **From phase 2 on, awkward does not import there while this branch is checked out.** Do not repair that environment from here.

## Commands

```bash
V=~/repos/integration-challenge/local_bench/work/venvs; PY=$V/lite-cython-dev/bin/python
# build (a clean environment is needed, the shell may carry conda compiler variables)
env -i HOME=$HOME PATH=$V/lite-cython-dev/bin:/usr/bin:/bin VIRTUAL_ENV=$V/lite-cython-dev ~/.local/bin/uv pip install \
  --no-build-isolation --no-deps -e . -C build-dir=$V/lite-cython-build/{wheel_tag}
# main suite (33 s) and kernel tests (13 s)
PYTHONDONTWRITEBYTECODE=1 $PY -m pytest -p no:cacheprovider -p no:asyncio -q -n 6 tests
PYTHONDONTWRITEBYTECODE=1 $PY -m pytest -p no:cacheprovider -p no:asyncio -q -n 2 tests-cpu-kernels tests-cpu-kernels-explicit
# targeted downstream tests, logs in $V/lite-cython-logs/TAG-*.txt
$V/lite-cython-downstream.sh dev TAG
# all benchmarks, alternating between environments (40 s). Run nothing else meanwhile
$PY benchmarks/cython/run.py base=$V/lite-cython-base/bin/python new=$PY
```

`-p no:asyncio` is needed because a deprecation warning of pytest-asyncio counts as an error.

## Baseline results (pure Python)

| Suite | Result |
|---|---|
| main, 3.14 | 12915 passed, 111 skipped |
| main, 3.14t | 12438 passed, 132 skipped, GIL stays off |
| kernels | 14488 passed, 340 skipped |
| vector / dask-awkward / uproot / coffea (targeted) | 145 / 185 / 48 / 163 passed, 0 / 0 / 1 / 11 skipped |
| `cycles.py` | no objects left |
| `rss.py` | peak RSS grows by 8 MB |
| import | 55-57 ms (NumPy and fsspec already loaded) |

Benchmarks in µs. Two runs of the same environment differ by 1-3 % per row and 0 % in the mean.

| Operation | 100 events | 10k events |
|---|---:|---:|
| layout getitem field | 1.3 | 1.4 |
| events.jets.pt | 49.7 | 49.5 |
| met > 30 | 49.0 | 51.8 |
| pt > 30 | 62.2 | 70.8 |
| pt * eta | 66.6 | 75.4 |
| pt * met (broadcast) | 78.7 | 129.1 |
| pt[pt > 30] | 73.3 | 135.2 |
| jets[pt > 30] | 81.5 | 139.0 |
| events[met > 30] | 11.9 | 17.6 |
| jets[:, :2] | 44.7 | 121.7 |
| option + 1 | 72.5 | 96.9 |
| ak.sum axis=1 | 24.4 | 46.1 |
| ak.num | 12.1 | 16.5 |
| ak.zip 4 fields | 64.7 | 64.8 |
| ak.where | 62.7 | 73.9 |
| ak.firsts | 14.6 | 22.2 |
| ak.argsort | 21.0 | 114.2 |
| ak.combinations 2 | 47.3 | 335.3 |
| ak.fill_none | 26.6 | 48.6 |
| ak.flatten | 10.1 | 10.0 |
| vector xyzt + xyzt | 411.9 | 424.9 |

| Operation | µs |
|---|---:|
| tt jets.pt | 2.7 |
| tt met > 30 | 80.7 |
| tt pt * eta | 149.1 |
| tt pt * met (broadcast) | 160.9 |
| tt jets[pt > 30] | 96.4 |
| tt jets[:, :2] | 76.8 |
| tt option + 1 | 127.0 |
| tt ak.zip 2 fields | 132.3 |
| tt ak.sum axis=1 | 62.4 |
| tt ak.firsts | 34.6 |
| tt ak.combinations 2 | 64.1 |
| tt ak.fill_none | 55.3 |
| tt length_one_array | 32.7 |
| tt analysis chain | 1856.1 |
| virt from_buffers | 27.2 |
| virt events.jets.pt (lazy) | 5.6 |
| virt events[10:50] (lazy) | 8.8 |
| virt read + pt > 30 | 144.3 |
| virt pt * eta (read before) | 95.9 |
| virt jets[mask] (lazy fields) | 144.4 |
| virt materialize | 71.8 |
| virt short analysis | 588.3 |
| real pt * eta | 92.4 |

## Decisions

- One `cdef class Meta` root, no per-node mixins (plan, section 1).
- One library with an import finder. Import time stays at the level of pure Python.
- Values that the user passes are `object` fields. Typed `dict` and `str` fields reject subclasses that work today.
- Fields that change after construction are only used inside `cython.critical_section`. Without it, 3.14t crashed in a test.
- `Index(data)` changes its type with `Py_SET_TYPE`. Replacing `tp_new` did not work.
- `_carry` and `IndexedArray.project` stay replaceable, because vector's tests replace them.

## Tests changed

None so far. The plan, section 10, lists the ones that will need it.

## Open problems

- Pyodide wheels: NumPy headers at build time.
- `graphed` (optional package of coffea and uproot) is not installed, so its use of awkward internals is not checked.
- Linux and Windows builds cannot be tested here.
- `nplike.apply_ufunc` is most of what is left of a ufunc on small arrays. A direct path needs a test over all dtype pairs first.

## Next

Phase 2, step 1: Cython in `CMakeLists.txt`, the module table and the import finder, with one small module as a test. `lite-cython-prototype/CMakeLists.txt` and `core_table.cpp` show a working version.
