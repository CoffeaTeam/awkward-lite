# AGENTS.md

This file provides guidance to agents when working with code in this repository.

## Repository layout: one package

This repo is a **single package**, `awkward`, built with scikit-build-core (`pyproject.toml` and `CMakeLists.txt` at the root). It is installed from the repository, not from PyPI. Everything installs inside the `awkward` package:

- **`awkward`** — the Python code, in `src/awkward`.
- **`awkward._cpp`** — the compiled C++ components: CMake installs the libraries (the pybind11 module `_ext`, `libawkward` and the CPU kernels) into `awkward/_cpp/lib`, and `src/awkward/_cpp` loads them. The C++ sources are in `src/cpu-kernels`, `src/libawkward` and `src/python`, the headers in `include/awkward`, and RapidJSON is a submodule in `extern/rapidjson`.

Upstream awkward ships the C++ part as a separate `awkward-cpp` package, imported as `awkward_cpp`. Here its files are at the root (`awkward-cpp/X` → `X`, except `awkward-cpp/src/awkward_cpp` → `src/awkward/_cpp`, `awkward-cpp/rapidjson` → `extern/rapidjson` and `awkward-cpp/docs` → `docs/doxygen`), and `awkward_cpp` is imported as `awkward._cpp`.

Parts of the C++ build are generated; building from the repository generates them automatically (CMake runs the `dev/` generation scripts at configure time).

## Development setup

```bash
git clone --recursive https://github.com/CoffeaTeam/awkward-lite.git  # rapidjson submodule
uv sync   # builds the C++ code (generating headers, kernel signatures, and kernel tests) and installs the package editable
```

Any `uv run ...` command does the same setup on demand and rebuilds the C++ and Cython code when the sources or the kernel spec change (see `cache-keys` in `pyproject.toml`). The `dev` dependency group holds the test dependencies. Without uv:

```bash
python -m pip install -v -e .
```

- `nox -s prepare` runs the generation scripts without building; it accepts `--headers --signatures --tests --docs` to select targets (`--docs` data is the only target the build doesn't cover). `noxfile.py` is a uv script (`./noxfile.py -s prepare` also works without nox installed); `nox -R -s ...` reuses the session venv.
- Changes to `.py` files need no rebuild (editable install). Rebuilding is only needed when C++, Cython (`.pyx`, `.pxd`, `.pxi`) or the kernel spec changes; the CMake build directory is kept in `build/`, so rebuilds are incremental. For fast iteration install the build deps (including `cython`, `pyyaml` and `numpy`) and use `pip install --no-build-isolation --check-build-dependencies -e .`.

## Testing

```bash
python -m pytest -n auto tests                      # main test suite
python -m pytest tests/test_XXXX-description.py     # single test file
python -m pytest -n auto tests-spec         # generated kernel-spec tests (Python reference impls)
python -m pytest -n auto tests-cpu-kernels  # generated tests against compiled kernels
```

The generated kernel test dirs are created by building the package from the repository (or by `nox -s prepare -- --tests`).

Test files are named `tests/test_XXXX-description.py` where `XXXX` is the GitHub issue or PR number (enforced by `dev/validate-test-names.py`). New code needs a new test file following this convention.

Warnings are errors in pytest (`filterwarnings = ["error", ...]`).

## Linting

```bash
prek -a --quiet    # or: nox -s lint (or pre-commit run -a if prek is missing)
```

There is also `nox -s pylint`.

## Architecture

### Layered Python design (`src/awkward`)

- `highlevel.py` — user-facing `ak.Array`, `ak.Record`, `ak.ArrayBuilder`. These wrap a low-level layout.
- `operations/ak_*.py` — one file per public `ak.*` function. Each goes through `_dispatch.py` (`@high_level_function`), which enables third-party overload dispatch; the function body is split into a `dispatch` generator yielding array arguments, then the `_impl` function.
- `contents/` — the layout node types (`NumpyArray`, `ListOffsetArray`, `RecordArray`, `IndexedOptionArray`, `UnionArray`, etc.), forming a tree that represents nested/ragged data columnar-wise. `index.pyx` holds the integer index buffers. `_do.pyx` contains cross-cutting operations on layouts.
- `forms/` — metadata-only mirrors of each content type (the "form" = type + buffer structure without data), used for serialization and typetracer.
- `_meta/meta.pyx` — `Meta`, the common base of contents and forms, with everything that can be said about a node's structure (depth, fields, mergeability) written once for both.
- `_backends/` and `_nplikes/` — abstraction over array libraries: NumPy and **typetracer** (shape-only arrays with possibly-unknown lengths, used by dask-awkward to compute without data). Code in `contents/` must go through the nplike API. The exception is a fast path for plain `numpy.ndarray` buffers (`if self.real:`), which has to give the same result as the general path.
- `_cpp/kernels.pyx` — direct calls of the compiled kernels: one function per kernel name (generated, `_cpp/_kernel_*.pxi`) that picks the specialization from the types of its arrays.
- `_kernels.py` + `_cpp/_kernel_signatures.py` — the same kernels through ctypes, for `backend[name, ...]` from Python and for the kernel tests.
- `_connect/` — integrations: numba, pyarrow (Arrow/Parquet), numexpr, RDataFrame, cling/cppyy.
- `behaviors/` — built-in behaviors (e.g. strings as character lists) layered on the `ak.behavior` registry, which maps record names/parameters to Python mixin classes.
- `_broadcasting.pyx`, `_slicing.pyx`, `_reducers.pyx` — the core algorithms behind ufuncs, `__getitem__`, and reductions.

### Cython

The internals are Cython (`.pyx`, `.pxd`), one extension module per `.pyx` file; the forms are `.pxi` files included by `forms/form.pyx`. The high-level layer is Python. **Changes to Cython files need a rebuild**, also with an editable install.

- Contents, forms, `Index` and backends are `cdef` classes: no new attributes on instances, and C methods cannot be overridden from Python. `_carry` and `IndexedArray.project` must stay `def` methods that are called through Python lookup, because vector's tests replace them.
- C functions and methods take keyword arguments, at no cost, so calls can look like in Python. Only an optional argument in the middle cannot be left out.
- Write `cimport awkward._cpp.kernels as kernels`, not `from awkward._cpp cimport kernels`: Cython does not track the file as a dependency for the second form, and a changed kernel would not rebuild its callers.
- Fields and variables for values that users pass are `object`: C types such as `dict`, `str`, `tuple` and `type` accept no subclasses, and a conversion to a C integer truncates floats.
- Setting attributes on the classes works because of `allow_patching` (`_extension_types.pxd`); dask-awkward sets `TypeTracerArray.runtime_typechecks`.
- Do not write `isinstance(x, (A, B))` with classes that are not cimported: Cython does not check that call for errors, so an exception in it (Ctrl-C, for the high-level classes) is lost. Use one call for each class, or a tuple in a variable.
- Compiled functions that call themselves crash when they run out of stack. Layouts and forms are limited to `MAX_NESTING` levels for that reason; recursion on anything else needs its own limit.
- `auto_pickle` is off: a class that can be pickled needs a `__reduce__`.
- `binding` is off, so that `Index64.to64(5)` raises a TypeError and does not crash. Functions that get attributes, for example from `functools.wraps`, need `binding=True`, as in `_connect/numpy.pyx`.
- Buffers come from users: they can be misaligned, read-only, byte-swapped or change their shape and dtype. Look at the type and the flags of the array itself (`Index.tag` and `real` are from the time when it was made) before using a pointer.
- After changes to pointers, casts or kernel calls, run the tests with a build that has `-fsanitize=address,undefined`, and `PYTHONMALLOC=malloc`.
- The first docstring line of a class (`Name(...)`, then `--`) is its signature for `inspect`. Keep it in line with `__init__`.
- The content modules cimport each other's types. This works because `contents/__init__.py` loads `content` first; do not import between them in Python at module level.
- A function that contains a lambda, a nested function or a generator expression allocates a scope object on every call. Use list comprehensions in hot functions.
- A field that changes after construction may only be used in a `cython.critical_section`, or change once from `None` after `publish()`. Otherwise it crashes on free-threaded Python.
- Do not ask for a length or a shape before it is needed: on a typetracer that reports the buffer as touched.
- A comprehension variable that is also declared with `cdef` in the same function has that C type.
- No nested functions that refer to each other: Cython puts them into one scope object, which makes a reference cycle.
- The API reference is built from stubs of the Cython files, see `docs/cython_stubs.py`.

### Kernels are spec-driven

`kernel-specification.yml` (repo root) is the source of truth for every low-level kernel: signatures plus a Python reference implementation. From it:

- `dev/generate-kernel-signatures.py` → `include/awkward/kernels.h`, `src/awkward/_cpp/_kernel_signatures.py` and `src/awkward/_cpp/_kernel_{declarations,calls}.pxi`.
- `dev/generate-tests.py` + `kernel-test-data.json` → the `tests-spec*` and `tests-cpu-kernels*` suites.

The hand-written C++ implementations live in `src/cpu-kernels/` (one file per kernel) and must match the spec; `nox -s diagnostics` checks kernel definitions. Adding/changing a kernel means touching the YAML spec, the C++ implementation, and (sometimes) test data, then rebuilding (which regenerates) or running `nox -s prepare`.

**`kernel-specification.yml` is the single source of truth for all backends** — the canonical signature, semantics, edge-case behavior, and Python reference. The CPU C++ kernels must conform to it: Awkward guarantees cross-backend consistency (NumPy, typetracer, compiled kernels), so any divergence breaks slicing, broadcasting, masking, union, and Dask typetracer guarantees. Do **not** reorder arguments, change pointer/buffer types, alter edge cases, add kernels directly in C++, or bypass the generation pipeline.

To change a kernel: (1) edit `kernel-specification.yml`; (2) run the generation pipeline (rebuild, or `nox -s prepare -- --signatures --tests`); (3) update the CPU C++ implementation to match the reference; (4) confirm `tests-spec` and `tests-cpu-kernels` pass.

### header-only C++

`header-only/` contains standalone C++ headers (`LayoutBuilder`, `GrowableBuffer`) used by downstream C++ projects; `dev/copy-cpp-headers.py` (part of `prepare`) copies them into `src/awkward/_connect/header-only`, which the package ships for cppyy and cling; the C++ build uses `header-only/` directly. Never edit the copies.

## Conventions and gotchas

- PR titles follow Conventional Commits (`feat:`, `fix:`, `docs:`, ...) — PRs are squash-merged, so the title becomes the commit message. Branches are named `<github-userid>/description`.
- `main` must always be in a working state. Do not commit directly to `main` (PRs only).
- Changes to core dependencies (NumPy, Numba, Pandas, PyArrow) or Python version support must be discussed with maintainers first.
- If a PR requires C++ changes, rebuild the package from the checkout to test it. CI builds wheels for all platforms with cibuildwheel when the C++ code or the build changes.
- AI-assisted contributions must be disclosed in the PR description (see CONTRIBUTING.md).

## Docs

```bash
nox -s prepare -- --docs --headers
nox -s docs -- --serve    # requires Doxygen; serves at localhost:8000
```
