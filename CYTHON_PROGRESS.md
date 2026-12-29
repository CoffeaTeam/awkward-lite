# Progress: awkward-lite internals in Cython

The task is described in `~/repos/integration-challenge/local_bench/work/lite_cython/PROMPT.md`, the design in `CYTHON_PLAN.md`.

## State

| Phase | State |
|---|---|
| 0 baseline | done |
| 1 design | done, approved |
| 2 compile unchanged | done |
| 3 real Cython | done, **waiting for a decision on phase 4** |
| 4 the rest | not started, needs its own approval |

Done in phase 3: kernel calls, backends, `Index`, `Meta`, all forms, the classes, fields and constructors of all contents, slicing and carrying of `NumpyArray`, `ListOffsetArray` and `RecordArray`, broadcasting, and the ufunc code.

Compiled but not typed yet: `_nplikes/*` (including the typetracer and virtual arrays), `_slicing`, `_reducers`, `_do`, `_layout`, `_regularize`, `record`, and the method bodies of the other contents.

## Results of phase 3

| | Python | Phase 2 | Phase 3 |
|---|---:|---:|---:|
| Speedup, 100 events | | 1.22x | 3.20x |
| Speedup, 10k events | | 1.16x | 2.10x |
| Speedup, typetracer | | 1.35x | 1.97x |
| Speedup, virtual arrays | | 1.15x | 2.02x |
| Full analysis, median of 3 runs | 6.95 s | 6.60 s | 5.72 s |
| Import | 58 ms | 105 ms | 86 ms |
| Cython modules | 0 | 69 | 46 |

- Histograms of the full analysis: exact=139 in all nine runs. Peak memory 1.65-1.82 GB in all versions, no difference beyond the noise.
- `cycles.py`: none. `rss.py`: 8 MB, as before.
- Profile of the full analysis: 13 % in code converted in phase 3, 11 % in compiled code that is not typed yet, 16 % in awkward's high-level Python, the rest outside awkward (correctionlib 33 %).

| Suite | Result |
|---|---|
| main, 3.14 | 13045 passed, 111 skipped |
| kernels | 14488 passed, 340 skipped |
| main, 3.14t | 12568 passed, 132 skipped, GIL stays off |
| main, 3.14t, 4 threads per test | 11922 passed, 132 skipped |
| vector / dask-awkward / uproot / coffea | as the baseline: 145 / 185 / 48 / 163 passed |
| `record_behavior.py`, Python against phase 3 | 7400 cases, no difference |

**100 events** (µs)

| Operation | Python | Phase 2 | | Phase 3 | |
|---|---:|---:|---:|---:|---:|
| layout getitem field | 1.4 | 1.4 | 1.01x | 0.3 | 4.13x |
| events.jets.pt | 49.9 | 49.9 | 1.00x | 37.4 | 1.34x |
| met > 30 | 49.8 | 33.6 | 1.48x | 7.6 | 6.59x |
| pt > 30 | 63.1 | 45.2 | 1.40x | 8.5 | 7.41x |
| pt * eta | 66.7 | 43.0 | 1.55x | 8.1 | 8.20x |
| pt * met (broadcast) | 77.5 | 55.9 | 1.39x | 12.0 | 6.45x |
| pt[pt > 30] | 72.6 | 58.4 | 1.24x | 16.5 | 4.40x |
| jets[pt > 30] | 83.2 | 62.5 | 1.33x | 17.5 | 4.76x |
| events[met > 30] | 11.8 | 11.3 | 1.05x | 5.1 | 2.32x |
| jets[:, :2] | 45.5 | 36.0 | 1.27x | 9.9 | 4.59x |
| option + 1 | 73.2 | 54.7 | 1.34x | 13.9 | 5.27x |
| ak.sum axis=1 | 24.6 | 21.2 | 1.16x | 12.5 | 1.96x |
| ak.num | 12.6 | 10.9 | 1.16x | 8.3 | 1.51x |
| ak.zip 4 fields | 65.4 | 48.6 | 1.35x | 13.4 | 4.86x |
| ak.where | 62.9 | 48.1 | 1.31x | 14.9 | 4.22x |
| ak.firsts | 14.8 | 13.4 | 1.11x | 9.4 | 1.58x |
| ak.argsort | 21.2 | 19.2 | 1.11x | 10.1 | 2.10x |
| ak.combinations 2 | 46.9 | 40.5 | 1.16x | 15.0 | 3.12x |
| ak.fill_none | 27.0 | 24.1 | 1.12x | 21.1 | 1.28x |
| ak.flatten | 10.4 | 8.8 | 1.19x | 6.3 | 1.67x |
| vector xyzt + xyzt | 405.8 | 366.0 | 1.11x | 221.2 | 1.83x |
| **geometric mean** |  |  | 1.22x |  | 3.20x |

**10k events** (µs)

| Operation | Python | Phase 2 | | Phase 3 | |
|---|---:|---:|---:|---:|---:|
| layout getitem field | 1.4 | 1.4 | 0.96x | 0.3 | 4.27x |
| events.jets.pt | 49.8 | 51.3 | 0.97x | 37.6 | 1.33x |
| met > 30 | 52.4 | 37.3 | 1.40x | 10.3 | 5.09x |
| pt > 30 | 71.5 | 54.3 | 1.32x | 16.6 | 4.32x |
| pt * eta | 77.0 | 53.4 | 1.44x | 15.4 | 5.01x |
| pt * met (broadcast) | 132.5 | 107.4 | 1.23x | 62.8 | 2.11x |
| pt[pt > 30] | 135.0 | 117.2 | 1.15x | 73.1 | 1.85x |
| jets[pt > 30] | 142.1 | 120.9 | 1.18x | 72.2 | 1.97x |
| events[met > 30] | 17.9 | 17.2 | 1.04x | 9.8 | 1.82x |
| jets[:, :2] | 126.0 | 112.8 | 1.12x | 84.6 | 1.49x |
| option + 1 | 98.5 | 79.7 | 1.24x | 38.1 | 2.59x |
| ak.sum axis=1 | 47.0 | 42.5 | 1.11x | 33.8 | 1.39x |
| ak.num | 16.9 | 15.0 | 1.12x | 12.1 | 1.40x |
| ak.zip 4 fields | 66.4 | 50.7 | 1.31x | 13.9 | 4.78x |
| ak.where | 75.2 | 59.7 | 1.26x | 27.0 | 2.78x |
| ak.firsts | 23.0 | 20.6 | 1.11x | 16.6 | 1.38x |
| ak.argsort | 116.1 | 110.9 | 1.05x | 102.3 | 1.13x |
| ak.combinations 2 | 359.4 | 331.3 | 1.09x | 298.2 | 1.21x |
| ak.fill_none | 50.4 | 46.1 | 1.09x | 42.9 | 1.17x |
| ak.flatten | 10.2 | 8.9 | 1.14x | 6.2 | 1.66x |
| vector xyzt + xyzt | 438.1 | 390.2 | 1.12x | 243.4 | 1.80x |
| **geometric mean** |  |  | 1.16x |  | 2.10x |

**typetracer** (µs)

| Operation | Python | Phase 2 | | Phase 3 | |
|---|---:|---:|---:|---:|---:|
| tt jets.pt | 2.8 | 2.8 | 1.02x | 1.9 | 1.50x |
| tt met > 30 | 81.8 | 51.7 | 1.58x | 30.6 | 2.67x |
| tt pt * eta | 149.9 | 102.6 | 1.46x | 62.0 | 2.42x |
| tt pt * met (broadcast) | 162.2 | 109.9 | 1.48x | 67.3 | 2.41x |
| tt jets[pt > 30] | 95.9 | 69.2 | 1.39x | 48.2 | 1.99x |
| tt jets[:, :2] | 75.7 | 55.1 | 1.37x | 39.4 | 1.92x |
| tt option + 1 | 126.1 | 92.5 | 1.36x | 53.9 | 2.34x |
| tt ak.zip 2 fields | 133.2 | 97.1 | 1.37x | 62.3 | 2.14x |
| tt ak.sum axis=1 | 62.5 | 44.2 | 1.41x | 37.5 | 1.67x |
| tt ak.firsts | 35.1 | 26.4 | 1.33x | 23.8 | 1.48x |
| tt ak.combinations 2 | 65.1 | 46.1 | 1.41x | 28.9 | 2.26x |
| tt ak.fill_none | 56.5 | 39.1 | 1.45x | 34.0 | 1.66x |
| tt length_one_array | 33.8 | 32.0 | 1.06x | 23.3 | 1.45x |
| tt analysis chain | 1935.2 | 1419.6 | 1.36x | 891.2 | 2.17x |
| **geometric mean** |  |  | 1.35x |  | 1.97x |

**virtual, 10k events** (µs)

| Operation | Python | Phase 2 | | Phase 3 | |
|---|---:|---:|---:|---:|---:|
| virt from_buffers | 27.6 | 26.4 | 1.04x | 23.1 | 1.19x |
| virt events.jets.pt (lazy) | 5.9 | 5.9 | 1.00x | 4.0 | 1.46x |
| virt events[10:50] (lazy) | 8.9 | 8.0 | 1.11x | 4.7 | 1.91x |
| virt read + pt > 30 | 146.0 | 122.9 | 1.19x | 64.3 | 2.27x |
| virt pt * eta (read before) | 94.5 | 74.3 | 1.27x | 28.8 | 3.29x |
| virt jets[mask] (lazy fields) | 144.9 | 122.6 | 1.18x | 76.5 | 1.89x |
| virt materialize | 72.7 | 59.5 | 1.22x | 48.8 | 1.49x |
| virt short analysis | 604.9 | 533.4 | 1.13x | 295.5 | 2.05x |
| real pt * eta | 93.1 | 74.1 | 1.26x | 23.8 | 3.91x |
| **geometric mean** |  |  | 1.15x |  | 2.02x |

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
| `lite-cython-ov/NAME`, `NAME-python` | unpacked wheels (`phase2`, `phase3`, `ft`, `prof`) and a Python that uses them |
| `lite-cython-logs/` | full output of the test and benchmark runs |

The global `py3.14` micromamba environment is an editable install of this same checkout. **Awkward does not import there while this branch is checked out.** Do not repair that environment from here.

## Commands

```bash
V=~/repos/integration-challenge/local_bench/work/venvs; PY=$V/lite-cython-dev/bin/python
$V/lite-cython-build.sh                  # rebuild the editable install (needed after each change of a Cython file)
$V/lite-cython-test.sh [TESTS...]        # main suite and kernel tests, prints the failures
$V/lite-cython-downstream.sh dev TAG     # targeted downstream tests, logs in lite-cython-logs/TAG-*.txt
$V/lite-cython-overlay.sh dev NAME       # wheel, unpacked to lite-cython-ov/NAME; ft-base instead of dev for 3.14t
PROFILE=1 $V/lite-cython-overlay.sh dev prof   # with Cython's profiling: cProfile shows the .pyx functions
$V/lite-cython-commit.sh "MESSAGE"       # lint and commit, signed
# benchmarks, alternating between environments (1 minute). Run nothing else meanwhile
$PY benchmarks/cython/run.py base=$V/lite-cython-base/bin/python new=$V/lite-cython-ov/NAME-python
# compare behavior: record both, then compare the files
$PY benchmarks/cython/record_behavior.py new.json
$PY benchmarks/cython/record_behavior.py base.json new.json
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
| `test_4339` | `Backend` is not in the list of classes with the nominal metaclass any more |
| `test_4480` | Without the fixture that checked the arguments of `NumpyKernel.__call__`: layouts do not use it any more. The assertions on results stay |
| `test_0016` | New: ufuncs, pickling, copies, subclasses, live containers, replaced methods, cycles, threads |

`test_2852`, `test_4402`, `test_4403` and `test_4270` replace methods to show that they are not called. They are unchanged, and it was checked that replaced methods are still seen. **`test_4270` replaces `Index64.empty`**: keep calls through Python lookup in the sorting code, or the test proves nothing.

## Open problems

- Import takes 28 ms more than pure Python on macOS, about 0.6 ms for each module. Not measured on Linux.
- Linux and Windows builds cannot be tested here, and Pyodide needs NumPy headers at build time. CI has to show it.
- Kernels that take a `long double` cannot be tested on this machine, where it is a double.
- `graphed` (optional package of coffea and uproot) is not installed, so its use of awkward internals is not checked.
- ruff, mypy, pylint and coverage do not see Cython files.
- Found, not fixed, also in pure Python: `RecordArray.is_equal_to` returns False for a record compared with itself if a field is longer than the record. coffea's `pdune.py` calls `awkward._util.recursively_apply`, which does not exist.

## Next

Phase 4, if approved. By the profiles: `typetracer` (`TypeTracerArray._new`, `apply_ufunc`, `asarray`), then `_slicing` and `ListArray`, `virtual`, `indexedarray`, then reducers and the rest.
