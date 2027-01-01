# AGENTS.md

This file provides guidance to agents when working with code in this repository.

## Repository layout: one package

This repo is a **single package**, `awkward`, built with scikit-build-core (`pyproject.toml` and `CMakeLists.txt` at the root). It is installed from the repository, not from PyPI. Everything installs inside the `awkward` package:

- **`awkward`** — the Python and Cython code, in `src/awkward`.
- **`awkward._cpp`** — the compiled C++ components: CMake installs the libraries (the pybind11 module `_ext`, `libawkward` and the CPU kernels) into `awkward/_cpp/lib`, and `src/awkward/_cpp` loads them. The C++ sources are in `src/cpu-kernels`, `src/libawkward` and `src/python`, the headers in `include/awkward`, and RapidJSON is a submodule in `extern/rapidjson`.

Upstream awkward ships the C++ part as a separate `awkward-cpp` package, imported as `awkward_cpp`. Here its files are at the root (`awkward-cpp/X` → `X`, except `awkward-cpp/src/awkward_cpp` → `src/awkward/_cpp`, `awkward-cpp/rapidjson` → `extern/rapidjson` and `awkward-cpp/docs` → `docs/doxygen`), and `awkward_cpp` is imported as `awkward._cpp`.

Parts of the C++ build are generated; building from the repository generates them automatically (CMake runs the `dev/` generation scripts at configure time).

## Development setup

```bash
git clone --recursive https://github.com/CoffeaTeam/awkward-lite.git  # rapidjson submodule
uv sync   # compiles the C++ and Cython code (generating headers, kernels and kernel tests) and installs the package editable
```

Any `uv run ...` command does the same setup on demand and rebuilds the C++ and Cython code when the sources or the kernel spec change (see `cache-keys` in `pyproject.toml`). The `dev` dependency group holds the test dependencies. Without uv:

```bash
python -m pip install -v -e .
```

- `nox -s prepare` runs the generation scripts without building; it accepts `--headers --signatures --tests --docs` to select targets (`--docs` data is the only target the build doesn't cover). `noxfile.py` is a uv script (`./noxfile.py -s prepare` also works without nox installed); `nox -R -s ...` reuses the session venv.
- Changes to `.py` files need no rebuild (editable install). Changes to Cython (`.pyx`, `.pxd`), C++ and the kernel spec do.
- `uv sync`, `uv run` and `pip install -e .` build in a new isolated environment each time, and compile **everything** again (minutes). To work on compiled code, turn isolation off. `import awkward` then compiles what changed (seconds for a `.pyx` file; a minute or more for a `.pxd` file that many modules use, such as `_meta/meta.pxd`):

  ```bash
  uv pip install scikit-build-core pybind11 cython ninja cmake pyyaml numpy hatch-fancy-pypi-readme
  uv pip install --no-build-isolation -C editable.rebuild=true -C editable.verbose=false -e .
  uv run --no-sync pytest tests/test_XXXX-description.py   # without --no-sync, uv builds in isolation again
  ```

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
- `_backends/` and `_nplikes/` — abstraction over array libraries: NumPy and **typetracer** (shape-only arrays with possibly-unknown lengths, used by dask-awkward to compute without data). Code in `contents/` must go through the nplike API. The exception is a fast path for plain `numpy.ndarray` buffers (`if type(self._data) is cnp.ndarray:`), which has to give the same result as the general path.
- `_cpp/kernels.pyx` — direct calls of the compiled kernels: one function per kernel name (generated, `_cpp/_kernel_*.pxi`) that picks the specialization from the types of its arrays.
- `_kernels.py` + `_cpp/_kernel_signatures.py` — the same kernels through ctypes, for `backend[name, ...]` from Python and for the kernel tests.
- `_connect/` — integrations: numba, pyarrow (Arrow/Parquet), numexpr, RDataFrame, cling/cppyy.
- `behaviors/` — built-in behaviors (e.g. strings as character lists) layered on the `ak.behavior` registry, which maps record names/parameters to Python mixin classes.
- `_broadcasting.pyx`, `_slicing.pyx`, `_reducers.pyx` — the core algorithms behind ufuncs, `__getitem__`, and reductions.

### Cython

The internals are Cython, the high-level layer is Python. A `.pyx` file is the Python file of upstream awkward with types: the same functions, in the same order, with the same names and comments, so that upstream changes can be ported and everybody finds their way. Deviate only where Cython needs it, or for speed that you measured. Every `.pyx` file is one extension module, and a module that gains nothing from Cython stays a `.py` file.

Names:

- A function has its Python name, also as a `cdef` function. Properties cannot be C methods, so the C version of a property `x` is `x_()`, such as `length_()`.
- `new_listoffsetarray(...)` and similar functions make an object from arguments that are known to be valid, without the checks of the constructor.
- C functions take keyword arguments at no cost, so calls can look like in Python.
- A `.pxd` file declares only what other modules cimport.
- A variable has the C type of what is assigned to it: `x = Index64.empty(...)` needs no `cdef`. Declare it only if the value comes from Python.

Types and classes:

- Values that users pass stay `object`. C types such as `dict`, `str` and `tuple` refuse subclasses, and a conversion to a C integer truncates floats. Use the checked cast `<Content?>x` for elements of lists that users can change, such as `contents`.
- Contents, forms, `Index` and backends are `cdef` classes: instances get no new attributes, and Python cannot replace `cdef` methods. `_carry` and `IndexedArray.project` must stay `def` methods that are called through Python lookup, because vector's tests replace them. Attributes of the classes can be set, because they are heap types (`CYTHON_USE_TYPE_SPECS` in `CMakeLists.txt`). A class cannot be a static type if its base is a heap type, so the macro has to be the same for all modules.
- `Index(data)` changes the class of the object to `Index64` and so on, so these subclasses can have no fields and no C methods that are not static.
- A misspelled attribute compiles. Cython looks it up in Python, and it is an AttributeError at run time.
- The first docstring line of a class is its signature for `inspect`: change it together with `__init__`.
- A class that can be pickled needs a `__reduce__`. Contents and forms list their attributes in `_state_names` and restore them in `set_state`, not in the constructor, which would report the buffers of typetracers as touched.
- `binding` is off, so that `Index64.to64(5)` is a TypeError and not a crash. Functions that get attributes, for example from `functools.wraps`, need `binding=True`, as in `_connect/numpy.pyx`.
- `contents/__init__.py` imports `content` first, because the content modules cimport each other. Do not import between them in Python at module level.

What crashes or goes wrong without an error:

- Buffers come from users. They can be misaligned, read-only or byte-swapped, and their shape and dtype can change later. Look at the array itself before using a pointer, see `class_of` in `index.pyx`.
- `if type(self._data) is cnp.ndarray:` is a fast path for plain NumPy arrays. It has to give the same result as the general path.
- Recursion needs a limit, because running out of stack is a crash. Layouts and forms have `MAX_NESTING`. Functions that call themselves for the contents of a record or union loop over `contents_to_visit(self)`, not `self._contents`, because users can change that list. Python's own limit is too late on Windows and Pyodide, where the stack is small.
- Threads: a field that changes after construction is only used in a `cython.critical_section`, or set once, from `None`, after `publish()`.
- `isinstance(x, (A, B))` loses exceptions, such as Ctrl-C, if A or B is not cimported. Use one call for each class.
- Cython does not check for `None` in `enumerate(self._contents)`, if the field is a `list`. Write `enumerate(<object>self._contents)`.
- In a list comprehension, do not chain a C integer with two C booleans, such as `[x.flags & IS_LIST and x.a() and x.b() for x in contents]`: Cython 3.3 mistakes the number for a pointer. Clang refuses to compile it.
- Do not ask for a length or a shape before it is needed: on a typetracer, that reports the buffer as touched.
- Write `cimport awkward._cpp.kernels as kernels`, not `from awkward._cpp cimport kernels`, which Cython does not track as a dependency.

Speed:

- A lambda, a nested function or a generator expression that uses local variables costs an allocation in every call of the function around it, also when it is not reached. Use list comprehensions in hot functions. Nested functions that refer to each other are a reference cycle.
- A comprehension variable that has a `cdef` in the same function has that C type.

Finding problems:

- `print(locals())` shows C variables, too. `breakpoint()` stops in the Python caller and does not see them.
- cProfile only sees calls from Python files. Native profilers and debuggers (`samply`, `perf`, `lldb`, `gdb`) show the Cython functions of an editable install.
- `cython -a -3 --cplus -I src src/awkward/index.pyx -o build/index.cpp` writes `build/index.html`, where lines that call Python are yellow.
- After changes to pointers, casts or kernel calls, run the tests with a build with `-fsanitize=address,undefined`, and `PYTHONMALLOC=malloc`.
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
- CI builds wheels for all platforms with cibuildwheel when the C++ or Cython code or the build changes.
- AI-assisted contributions must be disclosed in the PR description (see CONTRIBUTING.md).

## Docs

```bash
nox -s prepare -- --docs --headers
nox -s docs -- --serve    # requires Doxygen; serves at localhost:8000
```
