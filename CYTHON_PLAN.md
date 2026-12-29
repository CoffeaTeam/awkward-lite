# Plan: awkward-lite internals in Cython

Status: all phases are done. Progress, commands and numbers are in `CYTHON_PROGRESS.md`.

**Changes since the approval:**

- **No import hook (section 8).** CuPy, nvmath-python, cuda-python and cuDF all build one extension module per `.pyx` file, and so does this branch, with a CMake loop like RAPIDS' `rapids_cython_create_modules`. To keep the number of modules down, `_meta` is one module and the forms are `.pxi` files of one module, as in pyarrow.
- **`Meta` is thin (section 1).** It has the recursive properties, mergeability, `parameter()` and the flags. `content`, `contents`, `size` and `child()` are on the concrete classes.
- **No `kind` tag (section 1).** The flags are enough.
- **`LazyLengthContent`** is a common base of `RecordArray`, `RegularArray` and `BitMaskedArray`, so that the locking of lengths that are computed later is written once.
- **`NumpyLike`, `Numpy` and `TypeTracer` stay Python classes** in compiled modules. Their methods are called through Python in any case; what is hot in them is typed, or has a direct path in the callers. `TypeTracerArray`, `VirtualNDArray` and `PlaceholderArray` are `cdef` classes.
- **`_recursively_apply` is written once**, in `Content`. The classes only have `split` and `join`.
- **`nonecheck` is on for all modules**, so that an object whose constructor did not run raises an error and does not crash.
- Attributes on layouts, forms and `Index`, old pickles of typetracer layouts, and Pyodide wheels may break, as agreed.

Statements marked **[P]** were checked with a throwaway prototype (two contents, their forms, `Index`, kernels, a broadcast, a ufunc) on Python 3.14 and 3.14t. Its sources are in `~/repos/integration-challenge/local_bench/work/venvs/lite-cython-prototype`. Statements marked **[E]** are estimates.

## Summary

- One `cdef class Meta` root with `Content(Meta)` and `Form(Meta)`, and one concrete class per node type below each. What a content and its form share is written once, as C functions on `Meta`.
- Every module keeps its name (`awkward.contents.listoffsetarray`, ...), but all are linked into **one** library, `awkward/_cpp/lib/_core`. This keeps the import time of pure Python (55-62 ms, against 157-167 ms for 91 separate modules).
- Kernels are called directly in C, through generated declarations and dispatch.
- Broadcasting has no closures. A small `cdef class Step` holds the state of one level and is also the `continuation` that Python actions get.
- The Python layer (`highlevel.py`, `operations/`, `behaviors/`, ...) does not change, apart from a few lines listed below.

## 1. Class hierarchy

```
Meta                      _parameters, kind, flags, __weakref__
├── Content               _backend
│   ├── NumpyArray        ├── ListOffsetArray    ├── RecordArray    ... (12)
└── Form                  _form_key
    ├── NumpyForm         ├── ListOffsetForm     ├── RecordForm     ... (12)
```

Today a node is `class ListOffsetArray(ListOffsetMeta[Content], Content)`. The mixin `ListOffsetMeta` holds the code shared with `ListOffsetForm`. Extension types have one C base, so the mixins have to go. Three designs were compared:

| | How it shares code | Verdict |
|---|---|---|
| **A. `Meta` → `Content`/`Form` → concrete** | C functions on `Meta`, with a `switch` on `kind` and virtual accessors such as `child()` | **Chosen** |
| B. `Meta` → `ListOffsetMeta` → `ListOffsetArray`/`ListOffsetForm` | Methods on the per-node base, close to today's code | `Content` and `Form` can then not be C types. Every `isinstance(x, Content)`, every typed `_content` field and every virtual content method loses its C form, and those are the hot paths |
| C. One `Content` class with a `kind` and generic fields | Everything in one class | The public classes must stay distinct types with their own constructors, so this only adds a second layer |

A costs one thing: the code for `purelist_depth`, say, is one function that covers all kinds, not one method per mixin. There are about 20 such functions (`purelist_*`, `minmax_depth`, `branch_depth`, `fields`, `is_tuple`, `dimension_optiontype`, `_mergeable_next`, ...). All are tree recursions and read well in this form.

[P] The same C function gives the depth of a content and of a form. For three levels it takes 34 ns in C, 49 ns from Python and 193 ns today.

`_meta/*.py` becomes one module, `awkward._meta.meta`. No downstream package imports `awkward._meta`.

`Record` and `Index` (with its five subclasses) are separate `cdef` classes. `NumpyLike`, `Backend` and `MaterializableArray` are `cdef` base classes of `Numpy`/`TypeTracer`, `NumpyBackend`/`TypeTracerBackend` and `VirtualNDArray`/`PlaceholderArray`. `ArrayModuleNumpyLike` stays as the class between `NumpyLike` and `Numpy`.

## 2. Attributes

Fields keep today's names and are `cdef readonly`, so `layout._content` works from Python, as uproot, coffea and dask-awkward need.

| Class | Fields |
|---|---|
| `Meta` | `object _parameters`, `int kind`, `int flags`, `_pyarrow_original` |
| `Content` | `Backend _backend` |
| `NumpyArray` | `object _data`, `bint real` |
| `ListOffsetArray` | `Index _offsets`, `Content _content` |
| `ListArray` | `Index _starts`, `Index _stops`, `Content _content` |
| `RegularArray` | `Content _content`, `object _size`, `_length`, `_zeros_length_generator` |
| `RecordArray` | `list _contents`, `object _fields`, `_length`, `_length_generator`, cached values |
| indexed, option and union arrays | `Index _index`/`_mask`/`_tags`, `Content _content` or `list _contents`, `bint _valid_when`/`_lsb_order` |
| `Form` | `object _form_key`; buffer names (`_offsets`, ...) as `object`; `Form _content` or `list _contents` |
| `Index` | `object _data`, `NumpyLike _nplike`, `object _metadata`, `bint real`, `int dtype_tag` |
| `Record` | `RecordArray _array`, `object _at` |

Rules:

1. **Values that the user passes are `object`, not `dict`, `str` or `tuple`.** [P] Cython's typed fields reject subclasses. `OrderedDict` parameters and `np.str_` form keys work today and would raise. A `list` field is fine where the constructor already copies anything that is not a list, but it must test for the exact type.
2. **Live containers stay live.** uproot writes into `form.parameters`, and coffea assigns into `form.contents`. Neither may become a copy.
3. **No `__dict__`.** `layout.foo = 1` will raise `AttributeError`. Nothing in the four packages does this. awkward does it in one place: the Arrow code stores `__pyarrow_original` on layouts and forms. That becomes the declared field `_pyarrow_original`, with small edits in `_connect/pyarrow/conversions.py` and `ak_from_arrow.py`. Python subclasses still get a `__dict__`. [P]
4. `out._parameters = ...` after a copy happens in `content.py`, `numpyarray.py`, `numpyform.py` and `indexedform.py`, all converted. They set the C field.

## 3. Methods

- **`cdef`** for calls between converted modules on hot paths: `length_`, `range_c`, `child`, `depth`, `state`, kernel calls, constructors.
- **`def`** for everything that Python calls. A hot method has a thin `def` over the `cdef` one.
- **`cpdef`** only while a base class is converted and some of its subclasses are not. [P] It costs the same as `cdef` (92 against 90 ns for a range slice). Python subclasses can override `def` and `cpdef` methods, not `cdef` ones. No downstream package subclasses a content, a form or `Index`.
- **`_carry` and `IndexedArray.project` are `def` methods, and C code calls them through Python lookup.** Vector's tests replace `NumpyArray._carry` and `IndexedArray.project` to count calls (7 tests in `test_awkward.py`), and they must pass unmodified. Two things are needed. The classes must accept new attributes, which extension types refuse, so the module clears `Py_TPFLAGS_IMMUTABLETYPE` after it creates them. And C code must not bypass the replaced method. [P] Both work on 3.14 and 3.14t, and the lookup costs about 20 ns per call.
- **Type tests in C** use `kind` (an enum) and `flags` (`IS_LIST | IS_OPTION | ...`). From Python, `isinstance`, `x.is_list` and `ListOffsetArray.is_list` (on the class) keep working. [P]
- **Fast constructors.** `new_listoffsetarray(offsets, content, parameters)` skips the checks of `__init__` where the caller has already made sure of them. [P] `ListOffsetArray(...)` from Python takes 62 ns with all checks, against 656 ns.
- `Content.purelist_parameter(s)` calls `Form`'s unbound method on a content today. It becomes a shared C function.
- **`Index(data)` returns `Index64`, `Index32`, ...** by assigning `__class__`, which extension types do not allow. The last line of `Index.__init__` calls `Py_SET_TYPE` instead, only if `type(self) is Index`. The subclasses add no fields, so the memory layout is identical. [P] 480 000 objects per build in 4 threads: right types, reference counts of the types unchanged, no memory growth. Replacing `tp_new` was tried first and did not work.

## 4. Buffers and nplikes

A buffer is a `numpy.ndarray`, a `TypeTracerArray`, a `VirtualNDArray` or a `PlaceholderArray`.

- `NumpyArray` and `Index` set `real = type(data) is ndarray` when `_data` is set.
- **Fast path** if `real`: NumPy C API (`PyArray_DIM`, `PyArray_DATA`, `PyArray_TYPE`, slicing), C integers, no nplike.
- **General path** otherwise: today's code, through the nplike. Its result is the reference, so each fast path has to give the same values, dtypes and errors.
- A `VirtualNDArray` stays on the general path after it is materialized, because reports and shape generators depend on it. Kernels materialize their arguments, as now.
- **Unknown lengths** exist only on the general path. Lengths are `object` (an `int` or `unknown_length`) at the interfaces, and `Py_ssize_t` only inside `if real` branches. A C integer never stands for an unknown length.

[P] Typetracer arrays go through the same classes: `length is unknown_length`, slices and ufuncs work.

`TypeTracerArray` inherits from NumPy's `NDArrayOperatorsMixin`, a Python class, so the `cdef` class must define the operators itself. `nplike.apply_ufunc` takes 2.5 of the 3.0 µs of a ufunc on layouts in the prototype, so it gets a direct path if all inputs are real arrays. Whether that path is exact for every dtype pair is to be shown by a test over all pairs before it is used.

## 5. Broadcasting

`apply_step` has 11 nested functions that share one scope. Under Cython they form a reference cycle, about 53 objects per call. Instead:

```cython
cdef class Step:                      # one level; also the `continuation` object
    cdef readonly object backend
    cdef readonly list inputs
    cdef object action, depth_context, lateral_context, options
    cdef readonly int depth
    def __call__(self): return broadcast_any(self)

cdef class Action:                    # actions written in Cython: no keyword call
    cdef tuple run(self, Step step)
```

- `broadcast_any_list`, `_option`, `_record`, `_union`, ... become module-level `cdef` functions that take the `Step`.
- Python actions are called with the same keywords as today. `continuation` is the `Step`; it takes no arguments, like the closure.
- `array_ufunc` uses an `Action` subclass, so its loop has no Python calls apart from NumPy.
- `_recursively_apply` in the contents gets the same treatment, with a small `Continuation` class in place of the two closures per class.
- `BROADCAST_RULE_TO_FACTORY_IMPL` and `BroadcastParameterRule` stay importable for vector.

[P] No cycles on 3.14 or 3.14t. A ufunc on two list layouts takes 3.0 µs. `pt * pt` on `ak.Array` takes 64 µs today; that also includes the Python layer, named axes and behaviors, so the two are not directly comparable.

## 6. Python protocols

| | How | [P] |
|---|---|---|
| Pickle | `__reduce_ex__` returns `copyreg.__newobj__` and a dict with today's keys. `__setstate__` reads that dict, and the Awkward 1.x tuples for forms | Protocols 2, 4, 5. Pure Python reads what the prototype writes, and the reverse, for contents and forms |
| Pickle of singletons | `Numpy`, `NumpyBackend`, ... keep `_ensure_instance`, which old pickles name | |
| `copy`, `deepcopy` | `__copy__`, `__deepcopy__` as today | yes |
| `weakref` | `__weakref__` slot on `Meta`, `Index`, `Record` | yes |
| Python subclasses | allowed. `__setstate__` puts unknown keys into the `__dict__`, or the subclass loses its attributes when unpickled | yes |
| `inspect.signature` | methods: `embedsignature=clinic`; classes: a signature line in the docstring, or `__signature__` | yes, both ways |
| Docstrings, `__module__`, `__qualname__` | unchanged | yes |
| Hashing | forms stay unhashable, contents hash by identity | yes |
| Setting class attributes | allowed on contents, forms and `Index` (section 3), but C code does not see a replaced method unless it uses Python lookup | yes |

One regression is known: pickles of **typetracer layouts** written by an older version name `object.__new__`, which refuses extension types. Pickling between equal versions works. Such an `ak.Array` cannot be pickled today at all, only its bare layout.

## 7. Kernels

`dev/generate-kernel-signatures.py` also writes `_kernel_dispatch.pxd` and `.pyx` from `kernel-specification.yml`: 490 `extern "C"` declarations and one C function for each of the 141 kernel names.

```cython
cdef int awkward_ListOffsetArray_toRegularArray(
    Backend backend, Error* err, object size, object fromoffsets, object offsetslength) except -1
```

Each function:

1. For a typetracer backend, touches the data of its arguments and returns.
2. Materializes virtual arguments and checks that arrays are contiguous.
3. Picks the specialization by NumPy type number. An unknown combination raises the same `KeyError`.
4. Calls the kernel without the GIL (ctypes also releases it today).

Call sites stay one to one: `backend.maybe_kernel_error(...)` and `self._maybe_index_error(..., slicer)` take the `Error`. The message is built by today's code. [P] The text is identical, and a call takes 81 ns against 1520 ns.

`backend["name", dtypes...]` still works from Python, for the two lookups in `ak_concatenate.py`. The ctypes table stays for `tests-cpu-kernels` and loads on first use. Not covered by the prototype: `long double` scalars (4 kernels) and pointers to pointers (combinations and `flatten_combine`); they need their own cases in the generator.

## 8. Build

- `CMakeLists.txt` runs Cython on each `.pyx` with `--depfile`, compiles the results and links them into `awkward/_cpp/lib/_core`, next to the kernel library, so `RPATH` and wheel repair work as for `_ext`. Each `PyInit_*` gets a unique name, because `dispatch`, `numpy` and `typetracer` occur twice.
- `awkward/__init__.py` adds a finder to `sys.meta_path` that serves only the names in `_core`. `awkward.contents.listoffsetarray` is a normal module after that, with the same `__name__`.
- [P] scikit-build-core builds the prototype this way as a wheel and as an editable install. Changing a `.pxd` rebuilds the modules that use it and no others.
- All 91 modules of the earlier experiment link into one 14.7 MB library (41 MB separately). They compile in 12 s on 11 cores at `-O1`.
- New build requirements: `cython>=3.3` and `numpy>=2.0`. `.pyx` and `.pxd` files go into the sdist, not the wheel, and into uv's `cache-keys`.
- Global directives: `binding`, `embedsignature`, `freethreading_compatible` on, `annotation_typing` off. `boundscheck`, `wraparound` and `cdivision` change only locally.

Costs: changes to internals need a rebuild, also in editable installs. `pkgutil`, PyInstaller and `inspect.getsource` do not see the modules. ruff, pylint and coverage do not cover `.pyx` files. **Pyodide wheels are an open problem**: NumPy headers are needed at build time, and `CMakeLists.txt` notes that NumPy cannot be imported there. I can only test macOS arm64 here; Linux and Windows wheels need CI.

## 9. Free threading

All modules declare `freethreading_compatible`. [P] The GIL stays off.

A `cdef` field is a bare pointer. Reading it while another thread replaces its value is a use-after-free, which pure Python never has. [P] Six threads on a field that is filled and reset without a lock crashed the interpreter on 3.14t; with `cython.critical_section` the same test ran clean. The lock costs nothing with the GIL and about 3 ns without.

Rule: **a field is either set only during construction, or read and written only inside a critical section.** Fields of the second kind:

| Field | Changes when |
|---|---|
| `Meta._parameters` | `parameters` turns `None` into `{}` |
| `RecordArray`/`RegularArray`/`BitMaskedArray` `_length` and its generator | a lazy length is resolved. The generator is Python code, so it runs outside the lock and the first result wins |
| cached `fields`, `minmax_depth`, `branch_depth` (records and unions) | first use |
| `VirtualNDArray._array`, `_shape`, generators | materialization; same rule as lazy lengths |
| `form_key` of forms and typetracer arrays, `report` | their setters |
| `_pyarrow_original` | set and deleted by `ak.from_arrow` |

Fields of the second kind have no generated `readonly` property, because that would read without a lock. Singletons are created at import. `NamedAxis` stays a `threading.local`.

## 10. Compatibility

This was collected from the source and the tests of the four packages (vector 1.8.2, dask-awkward 2026.2.2, uproot 5.7.9, coffea 2026.11.1).

| Package | Uses | Kept by |
|---|---|---|
| uproot | layout `_backend`, `_parameters`, `_index`, `_tags`, `_content`, `_contents`, `_fields`, `_offsets`, `_size`; form `_fields`, `_size`, `_content` | readonly fields with today's names |
| uproot | `Index(x, nplike=)`, `Index8(..., nplike=)`, `Index64(uint8 array)`; `nplike.empty`, `arange`, `shape_item_as_index` | same signatures |
| uproot | `_nplikes.{typetracer.TypeTracerReport, numpy.Numpy, virtual.VirtualNDArray, shape.unknown_length}` | module names do not change |
| uproot | writes into `form.parameters` | live dict |
| coffea | `_util.{copy_behaviors, native_byteorder}`, `_attrs.Attrs`, `_connect.pyarrow.*`, `layout.backend`, `content._to_buffers(form, getkey, container, backend, byteorder)`, `forms.form.from_dict` | `_to_buffers` stays a `def` method |
| coffea | assigns into `form.contents[i]` | live list |
| dask-awkward | `_nplikes.{dispatch.nplike_of_obj, placeholder.PlaceholderArray, typetracer.*}`, `_do.remove_structure`, `contents.content.Content`, `forms.form.Form`, the pickle plugin | module names do not change |
| vector (tests) | replaces `NumpyArray._carry` and `IndexedArray.project` | section 3 |
| vector | `_nplikes.numpy_like.NumpyLike`, `TypeTracer.instance`, `_regularize.is_array_like`, `_broadcasting.{BROADCAST_RULE_TO_FACTORY_IMPL, BroadcastParameterRule}`, `_connect.numba.layout.*` | module names do not change |

No downstream change is needed so far. Two notes:

- coffea's `methods/pdune.py` calls `awkward._util.recursively_apply`, which does not exist in awkward-lite today. That is already broken and not part of this work.
- coffea also has code for the optional package `graphed`. It is not installed and I have no copy of it, so its use of awkward internals is **not checked**.

Tests of awkward itself that use internal details:

| Test | What it does |
|---|---|
| `conftest.py`, `test_2751` | replaces `Index.__array_interface__` and reads Python frames, which Cython functions do not have |
| `test_4338`, `test_4480` | test or patch `CTypesKernel` and `NumpyKernel`, and call `object.__new__(NumpyBackend)`, which extension types refuse |
| `test_2852`, `test_4402`, `test_4403` | replace `Form.length_zero_array`, `Content.form`, `NumpyArray.data` or `RecordArray.content` to show that they are not called |
| `test_4270` | replaces `Index64.empty` |

The first two rows have to change. The others are a trap: replacing the method works, so the tests **pass even if C code calls the original**. For each of them I will check that the guard still fails when the forbidden call is put back, and change the test if it does not. All changes go into the progress file.

## 11. Order of work

**Phase 2.** Build setup, then `git mv` of the internal modules to `.pyx` with minimal edits.

**Phase 3**, in this order. Each step is one or more commits that pass the main suite.

1. `Backend`, `NumpyLike`, `MaterializableArray` as `cdef` bases.
2. Kernel generator and dispatch.
3. `Index`.
4. `Meta`, `Form` and all 12 forms; then `Content` and all 12 contents: classes, fields, constructors, pickling.
5. Typed methods of `NumpyArray`, `ListOffsetArray`, `RecordArray`.
6. `_broadcasting`.
7. `_connect/numpy` and `apply_ufunc`.

Step 4 covers all node types, more than the prompt lists for phase 3. A half-converted hierarchy would need `cpdef` and mixins side by side, and that code would be thrown away in phase 4. The bodies of the other nine contents stay as they are until then.

**Phase 4**, after approval. These groups do not share files:

- `regulararray`, `listarray`
- `indexedarray`, `indexedoptionarray`, `bytemaskedarray`, `bitmaskedarray`, `unmaskedarray`
- `unionarray`, `emptyarray`, `record`
- `_slicing`; `_reducers` and `_do`; `typetracer`; `virtual`, `placeholder` and `array_module`

Shared `.pxd` files are committed first, and only I change them.

## Expected gain

Share of the time that is spent in modules to convert (cProfile, 100 events). The last column is the speedup if that share took no time at all, so it is a limit and not a forecast. cProfile overstates code with many small calls.

| Operation | In scope | Limit |
|---|---|---|
| `typetracer pt*eta` | 92 % | 12x |
| `jets[mask]` | 89 % | 9x |
| `pt*met`, `pt*eta` | 85-86 % | 7x |
| `ak.argsort`, `ak.zip`, `ak.combinations`, `ak.sum` | 79-82 % | 5x |
| vector `xyz+xyz` | 55 % | 2.2x |
| `events.jets.pt` | 41 % | 1.7x |

[E] I expect 2.5-4x for single operations on small arrays, and 1.5-2x for vector arithmetic and field access. With 10k events or more the kernels and NumPy dominate, and the gain is smaller. Compiling the unchanged code gave 1.3x.

## Open questions (answered, see the top)

1. Is one library with an import hook acceptable (section 8)? The alternative is separate modules, which add about 100 ms to every import.
2. May phase 3 convert the class definitions of all 12 contents and forms (section 11)?
3. Is it acceptable that attributes can no longer be set on layout, form and `Index` objects, and that replacing a method on their classes only affects calls through Python lookup (sections 2 and 3)?
4. May old pickles of bare typetracer layouts stop loading (section 6)?
5. May Pyodide wheels stay broken during the experiment (section 8)?
