# Progress: awkward-lite internals in Cython

The task is described in `~/repos/integration-challenge/local_bench/work/lite_cython/PROMPT.md`, the design in `CYTHON_PLAN.md`.

## State

All phases are done. Before phase 4, a code review of the branch found 13 problems. 12 are fixed; Pyodide wheels stay broken, as agreed.

`NumpyLike`, `Numpy`, `TypeTracer` and `UnknownLength` stay Python classes in compiled modules. All other classes of the internals that matter for speed are `cdef` classes.

## Results

| | Python | Phase 2 | Phase 3 | Phase 4 |
|---|---:|---:|---:|---:|
| Speedup, 100 events | | 1.22x | 3.18x | 4.07x |
| Speedup, 10k events | | 1.16x | 2.05x | 2.31x |
| Speedup, typetracer | | 1.35x | 1.98x | 5.69x |
| Speedup, virtual arrays | | 1.15x | 2.06x | 2.27x |
| Full analysis, median of 3 runs | 6.74 s | 6.60 s | 5.45 s | 5.28 s |
| Import | 56 ms | 105 ms | 76 ms | 79 ms |
| Cython modules | 0 | 69 | 46 | 46 |

- The analysis in phase 2 was measured in another session, where pure Python took 6.95 s.
- Histograms of the full analysis: exact=139 in all runs. Peak memory 1.65-1.82 GB in all versions, no difference beyond the noise.
- `cycles.py`: none. `rss.py`: 8 MB, as before.
- With 10k events, 40-80 % of the time is in the C++ kernels and NumPy.

| Suite | Result |
|---|---|
| main, 3.14 | 13054 passed, 111 skipped |
| main, 3.11 | 13057 passed, 108 skipped |
| kernels | 14488 passed, 340 skipped |
| main, 3.14t | 12577 passed, 132 skipped, GIL stays off |
| main, 3.14t, 4 threads per test | 11931 passed, 132 skipped |
| `record_behavior.py`, Python against this branch | 7400 cases, no difference |

The whole downstream suites give the same results with pure Python and with this branch:

| Package | Result |
|---|---|
| vector | 4913 passed, 16 skipped, 1 error (`test_notebooks.py` cannot be imported here) |
| dask-awkward | 643 passed, 4 skipped, 22 xfailed |
| uproot | 4674 passed, 412 skipped |
| coffea | 1430 passed, 75 skipped, 2 xfailed |

**100 events** (µs)

| Operation | Python | Phase 3 | | Phase 4 | |
|---|---:|---:|---:|---:|---:|
| layout getitem field | 1.4 | 0.3 | 4.19x | 0.3 | 4.02x |
| events.jets.pt | 50.5 | 38.1 | 1.32x | 34.5 | 1.46x |
| met > 30 | 49.1 | 7.7 | 6.41x | 6.8 | 7.23x |
| pt > 30 | 62.9 | 8.6 | 7.34x | 8.0 | 7.86x |
| pt * eta | 67.8 | 8.3 | 8.17x | 8.0 | 8.43x |
| pt * met (broadcast) | 79.8 | 12.4 | 6.44x | 11.9 | 6.68x |
| pt[pt > 30] | 74.7 | 16.7 | 4.46x | 10.6 | 7.05x |
| jets[pt > 30] | 83.8 | 17.9 | 4.68x | 11.5 | 7.30x |
| events[met > 30] | 12.0 | 5.0 | 2.40x | 3.5 | 3.42x |
| jets[:, :2] | 45.2 | 10.2 | 4.43x | 7.2 | 6.31x |
| option + 1 | 72.6 | 14.0 | 5.18x | 12.7 | 5.72x |
| ak.sum axis=1 | 24.9 | 12.4 | 2.00x | 7.9 | 3.14x |
| ak.num | 12.3 | 8.3 | 1.48x | 4.7 | 2.60x |
| ak.zip 4 fields | 65.7 | 13.6 | 4.85x | 11.9 | 5.53x |
| ak.where | 63.1 | 15.2 | 4.16x | 13.4 | 4.69x |
| ak.firsts | 14.8 | 9.5 | 1.57x | 5.8 | 2.54x |
| ak.argsort | 21.1 | 10.4 | 2.03x | 7.4 | 2.86x |
| ak.combinations 2 | 47.8 | 15.7 | 3.05x | 12.0 | 4.00x |
| ak.fill_none | 27.0 | 20.9 | 1.29x | 17.1 | 1.58x |
| ak.flatten | 10.2 | 6.3 | 1.62x | 3.7 | 2.77x |
| vector xyzt + xyzt | 415.2 | 223.8 | 1.86x | 206.3 | 2.01x |
| **geometric mean** |  |  | 3.18x |  | 4.07x |

**10k events** (µs)

| Operation | Python | Phase 3 | | Phase 4 | |
|---|---:|---:|---:|---:|---:|
| layout getitem field | 1.4 | 0.3 | 4.11x | 0.3 | 4.02x |
| events.jets.pt | 49.9 | 37.3 | 1.34x | 34.5 | 1.45x |
| met > 30 | 52.8 | 10.3 | 5.14x | 9.4 | 5.60x |
| pt > 30 | 70.7 | 16.5 | 4.28x | 15.9 | 4.44x |
| pt * eta | 74.3 | 15.0 | 4.95x | 17.5 | 4.25x |
| pt * met (broadcast) | 129.8 | 61.8 | 2.10x | 63.5 | 2.04x |
| pt[pt > 30] | 131.9 | 79.4 | 1.66x | 68.9 | 1.91x |
| jets[pt > 30] | 139.5 | 70.7 | 1.97x | 64.3 | 2.17x |
| events[met > 30] | 17.7 | 9.7 | 1.82x | 8.3 | 2.13x |
| jets[:, :2] | 121.9 | 84.0 | 1.45x | 80.5 | 1.51x |
| option + 1 | 97.0 | 38.1 | 2.55x | 36.8 | 2.64x |
| ak.sum axis=1 | 46.4 | 33.3 | 1.39x | 29.1 | 1.60x |
| ak.num | 16.5 | 12.2 | 1.35x | 6.9 | 2.39x |
| ak.zip 4 fields | 65.1 | 13.9 | 4.68x | 12.0 | 5.41x |
| ak.where | 74.1 | 26.7 | 2.77x | 24.9 | 2.97x |
| ak.firsts | 22.3 | 16.8 | 1.33x | 11.5 | 1.94x |
| ak.argsort | 112.8 | 102.5 | 1.10x | 99.2 | 1.14x |
| ak.combinations 2 | 333.8 | 303.5 | 1.10x | 291.9 | 1.14x |
| ak.fill_none | 48.5 | 42.4 | 1.14x | 38.6 | 1.26x |
| ak.flatten | 9.9 | 6.4 | 1.55x | 3.7 | 2.67x |
| vector xyzt + xyzt | 429.2 | 245.0 | 1.75x | 228.4 | 1.88x |
| **geometric mean** |  |  | 2.05x |  | 2.31x |

**typetracer** (µs)

| Operation | Python | Phase 3 | | Phase 4 | |
|---|---:|---:|---:|---:|---:|
| tt jets.pt | 2.8 | 1.9 | 1.45x | 1.7 | 1.61x |
| tt met > 30 | 80.2 | 30.4 | 2.64x | 10.5 | 7.65x |
| tt pt * eta | 147.5 | 60.3 | 2.44x | 17.1 | 8.62x |
| tt pt * met (broadcast) | 159.3 | 64.4 | 2.47x | 18.2 | 8.77x |
| tt jets[pt > 30] | 96.3 | 47.2 | 2.04x | 12.2 | 7.91x |
| tt jets[:, :2] | 76.0 | 39.9 | 1.91x | 8.7 | 8.75x |
| tt option + 1 | 126.5 | 52.6 | 2.41x | 15.7 | 8.06x |
| tt ak.zip 2 fields | 134.7 | 61.4 | 2.19x | 19.3 | 6.97x |
| tt ak.sum axis=1 | 63.8 | 37.1 | 1.72x | 9.2 | 6.94x |
| tt ak.firsts | 35.0 | 23.4 | 1.49x | 6.1 | 5.77x |
| tt ak.combinations 2 | 65.0 | 28.5 | 2.28x | 7.6 | 8.52x |
| tt ak.fill_none | 55.5 | 32.9 | 1.68x | 15.5 | 3.57x |
| tt length_one_array | 32.6 | 22.6 | 1.45x | 21.2 | 1.54x |
| tt analysis chain | 1846.2 | 870.6 | 2.12x | 338.2 | 5.46x |
| **geometric mean** |  |  | 1.98x |  | 5.69x |

**virtual, 10k events** (µs)

| Operation | Python | Phase 3 | | Phase 4 | |
|---|---:|---:|---:|---:|---:|
| virt from_buffers | 27.0 | 22.0 | 1.22x | 20.7 | 1.30x |
| virt events.jets.pt (lazy) | 5.8 | 3.9 | 1.49x | 3.5 | 1.65x |
| virt events[10:50] (lazy) | 8.9 | 4.4 | 1.99x | 3.6 | 2.46x |
| virt read + pt > 30 | 145.6 | 60.2 | 2.42x | 56.4 | 2.58x |
| virt pt * eta (read before) | 95.6 | 29.9 | 3.20x | 28.3 | 3.38x |
| virt jets[mask] (lazy fields) | 143.6 | 73.9 | 1.94x | 66.9 | 2.15x |
| virt materialize | 70.9 | 46.3 | 1.53x | 41.5 | 1.71x |
| virt short analysis | 591.4 | 270.9 | 2.18x | 242.5 | 2.44x |
| real pt * eta | 94.1 | 25.2 | 3.74x | 24.6 | 3.82x |
| **geometric mean** |  |  | 2.06x |  | 2.27x |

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
| `lite-cython-py311` | Python 3.11, build tools and test packages |
| `lite-cython-docs` | Sphinx, to check the API reference |
| `lite-cython-ov/NAME`, `NAME-python` | unpacked wheels (`phase2`, `phase3`, `phase4`, `ft`, `py311`, `prof`) and a Python that uses them |
| `lite-cython-logs/` | full output of the test and benchmark runs |

The global `py3.14` micromamba environment is an editable install of this same checkout. **Awkward does not import there while this branch is checked out.** Do not repair that environment from here.

## Commands

```bash
V=~/repos/integration-challenge/local_bench/work/venvs; PY=$V/lite-cython-dev/bin/python
$V/lite-cython-build.sh                  # rebuild the editable install (needed after each change of a Cython file)
$V/lite-cython-test.sh [TESTS...]        # main suite and kernel tests, prints the failures
$V/lite-cython-downstream.sh dev TAG     # targeted downstream tests, logs in lite-cython-logs/TAG-*.txt
$V/lite-cython-downstream-full.sh dev TAG PACKAGE   # one whole downstream suite
$V/lite-cython-compare.sh                # behavior against pure Python, 7400 cases
$V/lite-cython-overlay.sh dev NAME       # wheel, unpacked to lite-cython-ov/NAME; ft-base instead of dev for 3.14t
PROFILE=1 $V/lite-cython-overlay.sh dev prof   # with Cython's profiling: cProfile shows the .pyx functions
$V/lite-cython-commit.sh "MESSAGE"       # lint and commit, signed
# benchmarks, alternating between environments (1 minute). Run nothing else meanwhile
$PY benchmarks/cython/run.py base=$V/lite-cython-base/bin/python new=$V/lite-cython-ov/NAME-python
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
- One extension module per `.pyx` file, as other Cython projects do. No import hook.
- Values that the user passes are `object` fields. Typed `dict` and `str` fields reject subclasses that work today.
- Fields that change after construction are only used inside `cython.critical_section`. Without it, 3.14t crashed in a test.
- `Index(data)` changes its type with `Py_SET_TYPE`. Replacing `tp_new` did not work.
- `_carry` and `IndexedArray.project` stay replaceable, because vector's tests replace them.

- A ufunc on plain arrays of numbers calls NumPy directly. `test_0016` compares it with the nplike for all ufuncs and dtype pairs.
- Kernel calls return `None` or a `KernelError`, so the call sites did not change. Datetime buffers count as `int64`.
- `ak.from_parquet` returns the attributes of a file next to the layout, not on it.

## Tests changed

| Test | Change |
|---|---|
| `conftest.py` | Reads the original property with `__get__`. The guard sees compiled code only below awkward's Python code, not when a test calls a layout method directly. That is a gap |
| `test_2751` | The two tests of the guard call from a Python file |
| `test_4338` | `cls.__new__(cls)` in place of `object.__new__(cls)` |
| `test_4339` | `Backend`, `MaterializableArray` and `TypeTracerArray` have no metaclass any more. They are still tested not to accept duck types, and to have all of the array interface |
| `test_4480` | Without the fixture that checked the arguments of `NumpyKernel.__call__`: layouts do not use it any more. The assertions on results stay |
| `test_0016` | New: ufuncs, pickling, copies, subclasses, live containers, replaced methods, cycles, threads |

`test_2852`, `test_4402`, `test_4403` and `test_4270` replace methods to show that they are not called. They are unchanged, and it was checked that replaced methods are still seen. **`test_4270` replaces `Index64.empty`**: keep calls through Python lookup in the sorting code, or the test proves nothing.

## Differences from the Python version

- No new attributes on layouts, forms, `Index` and `Record` objects. A method that is replaced on a class is only seen by calls through Python lookup.
- Calling a method of one content class with an object of another class is not checked and can crash.
- An integer that does not fit the type of a kernel raises OverflowError. It used to wrap around silently.
- Pickles of typetracer and placeholder arrays of older versions do not load.
- `inspect.signature` of the classes has no annotations.

## Open problems

- Import takes about 23 ms more than pure Python on macOS, about 0.5 ms for each module. Not measured on Linux.
- Linux and Windows builds cannot be tested here, and Pyodide needs NumPy headers at build time. CI has to show it; the Pyodide job will fail until then.
- Kernels that take a `long double` cannot be tested on this machine, where it is a double.
- `graphed` (optional package of coffea and uproot) is not installed, so its use of awkward internals is not checked.
- ruff, mypy, pylint and coverage do not see Cython files.
- Phase 4 itself was not reviewed by a second pair of eyes, only tested.
- Found, not fixed, also in pure Python: `RecordArray.is_equal_to` returns False for a record compared with itself if a field is longer than the record. coffea's `pdune.py` calls `awkward._util.recursively_apply`, which does not exist.

## Next

Run CI on Linux and Windows. After that, what is left for small arrays is mostly awkward's high-level Python: `_dispatch.py`, `_errors.py` and the constructor and attribute access of `ak.Array`.
