# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

cimport cython
cimport numpy as cnp
from libc.string cimport memcmp

from awkward._extension_types cimport allow_patching, publish
from awkward._nplikes.typetracer cimport TypeTracerArray

import copy
import copyreg

import awkward as ak
from awkward._nplikes import to_nplike
from awkward._nplikes.array_like import ArrayLike, maybe_materialize
from awkward._nplikes.dispatch import nplike_of_obj
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyLike, NumpyMetadata
from awkward._nplikes.shape import ShapeItem
from awkward._nplikes.typetracer import TypeTracer
from awkward._nplikes.virtual import VirtualNDArray
from awkward._typing import Any, DType, Final, Self, cast

np: Final = NumpyMetadata.instance()
numpy: Final = Numpy.instance()
typetracer: Final = TypeTracer.instance()
# where `int64` is `longlong` (Windows, 32 bit) there is nothing to convert
_longlong_num: Final[int] = (
    -1
    if np.dtype(np.longlong).num == np.dtype(np.int64).num
    else np.dtype(np.longlong).num
)


_dtype_to_form: Final[dict[DType, str]] = {
    np.dtype(np.int8): "i8",
    np.dtype(np.uint8): "u8",
    np.dtype(np.int32): "i32",
    np.dtype(np.uint32): "u32",
    np.dtype(np.int64): "i64",
}

_form_to_dtype: Final[dict[str, DType]] = {v: k for k, v in _dtype_to_form.items()}


def _form_to_zero_length(form: str) -> Index:
    try:
        dtype = _form_to_dtype[form]
    except KeyError:
        raise AssertionError(f"unrecognized Index form: {form!r}") from None
    return Index(numpy.zeros(0, dtype=dtype))


cdef extern from "Python.h":
    void Py_SET_TYPE(object, type)


# by kind and width rather than by dtype, because `int64` and `longlong` compare
# (and hash) equal, and rather than by `dtype.num`, because the same width has
# different numbers across platforms (`int32` is NPY_INT or NPY_LONG)
cdef dict dtype_to_tag = {
    ("i", 1): INDEX8,
    ("u", 1): INDEXU8,
    ("i", 4): INDEX32,
    ("u", 4): INDEXU32,
    ("i", 8): INDEX64,
}


cdef int tag_of(object dtype) except -1:
    try:
        return dtype_to_tag[dtype.kind, dtype.itemsize]
    except KeyError:
        raise TypeError(
            "Index data must be int8, uint8, int32, uint32, int64, not " + repr(dtype)
        ) from None


cdef int tag_of_array(cnp.ndarray data) noexcept:
    """The tag of an array that needs no conversion to be the data of an Index, or 0."""
    if cnp.PyArray_NDIM(data) != 1 or not cnp.PyArray_ISCARRAY_RO(data):
        return 0
    cdef int num = cnp.PyArray_TYPE(data)
    if num == cnp.NPY_INT64:
        return INDEX64
    elif num == cnp.NPY_INT8:
        return INDEX8
    elif num == cnp.NPY_INT32:
        return INDEX32
    elif num == cnp.NPY_UINT32:
        return INDEXU32
    elif num == cnp.NPY_UINT8:
        return INDEXU8
    else:
        return 0


cdef int tag_of_tracer(TypeTracerArray data) except -1:
    """The same for a typetracer array"""
    if len(data._shape) != 1:
        return 0
    dtype = data._dtype
    if not dtype.isnative or dtype.num == _longlong_num:
        return 0
    return dtype_to_tag.get((dtype.kind, dtype.itemsize), 0)


cdef type class_of(int tag):
    if tag == INDEX64:
        return Index64
    elif tag == INDEX8:
        return Index8
    elif tag == INDEX32:
        return Index32
    elif tag == INDEXU32:
        return IndexU32
    else:
        return IndexU8


cdef Index new_index(object data, object nplike):
    """`Index(data, nplike=nplike)` for data that comes from an Index or a kernel."""
    cdef int tag = tag_of_array(<cnp.ndarray>data) if type(data) is cnp.ndarray else 0
    if tag == 0:
        return Index(data, nplike=nplike)
    cdef type cls = class_of(tag)
    cdef Index out = <Index>cls.__new__(cls)
    out._data = data
    out._nplike = nplike
    out.real = True
    return out


cdef Index64 empty_index64(object length, object nplike):
    """`Index64.empty(length, nplike)`"""
    cdef Index64 out
    cdef cnp.npy_intp size
    if nplike is numpy and type(length) is int:
        size = length
        out = <Index64>Index64.__new__(Index64)
        out._data = cnp.PyArray_EMPTY(1, &size, cnp.NPY_INT64, 0)
        out._nplike = nplike
        out.real = True
        return out
    return new_index(nplike.empty(length, dtype=np.int64), nplike)


cdef bint same_index(Index a, Index b) except -1:
    """Do two Indexes of the same nplike have equal values?"""
    if a is b or a._data is b._data:
        return True
    cdef cnp.ndarray x, y
    cdef int tag
    if a.real and b.real:
        x, y = a._data, b._data
        tag = tag_of_array(x)
        if tag != 0 and tag == tag_of_array(y):
            return (
                cnp.PyArray_NBYTES(x) == cnp.PyArray_NBYTES(y)
                and memcmp(
                    cnp.PyArray_DATA(x), cnp.PyArray_DATA(y), cnp.PyArray_NBYTES(x)
                )
                == 0
            )
    return a._nplike.array_equal(a._data, b._data)


cdef bint has_int64(Index self) except -1:
    """
    Can the data be read through a pointer to int64? The tag is not enough: users can
    give us memory that is not aligned, and change the dtype of their array later.
    """
    return self.real and tag_of_array(<cnp.ndarray>self._data) == INDEX64


cdef object first_of(Index self):
    """`self[0]`"""
    if has_int64(self) and cnp.PyArray_SIZE(<cnp.ndarray>self._data) > 0:
        return (<cnp.npy_int64*>cnp.PyArray_DATA(<cnp.ndarray>self._data))[0]
    return self[0]


cdef object last_of(Index self):
    """`self[-1]`"""
    cdef cnp.npy_intp length
    if has_int64(self):
        length = cnp.PyArray_SIZE(<cnp.ndarray>self._data)
        if length > 0:
            return (<cnp.npy_int64*>cnp.PyArray_DATA(<cnp.ndarray>self._data))[
                length - 1
            ]
    return self[-1]


cdef Index new_like(Index self, object data):
    """An Index of the same type, for a contiguous part of the data."""
    cls = type(self)
    if (
        # a Python subclass can have an `__init__`
        cls is not class_of(self.tag)
        # the array may have been given another shape or dtype
        or tag_of_array(<cnp.ndarray>data) != self.tag
    ):
        return cls(data, metadata=self._metadata, nplike=self._nplike)
    cdef Index out = <Index>cls.__new__(cls)
    out._data = data
    out._nplike = self._nplike
    out._metadata = self._metadata
    out.real = True
    return out


cdef class Index:
    """Index(data, *, metadata=None, nplike=None)
--

    """

    _expected_dtype = None

    def __init__(
        self,
        data,
        *,
        metadata: dict | None = None,
        nplike: NumpyLike | None = None,
    ):
        assert not isinstance(data, Index)
        cdef int tag = 0
        cdef bint native = True
        if nplike is None:
            self._nplike = cast(
                "NumpyLike[ArrayLike]", nplike_of_obj(data, default=numpy)
            )
        else:
            self._nplike = nplike

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Index metadata must be None or a dict")
        self._metadata = metadata

        if type(data) is cnp.ndarray and self._nplike is numpy:
            tag = tag_of_array(<cnp.ndarray>data)
        elif type(data) is TypeTracerArray and self._nplike is typetracer:
            tag = tag_of_tracer(<TypeTracerArray>data)
        self.real = False
        if tag != 0 and (
            self.tag == tag
            or (type(self) is Index or self._expected_dtype is None)
            and self.tag == 0
        ):
            if type(data) is cnp.ndarray:
                self._data = data
                self.real = True
            else:
                # Not the same object: its form key and report can be changed
                (<TypeTracerArray>data).mark_shape()
                self._data = (<TypeTracerArray>data).with_shape(
                    (<TypeTracerArray>data)._shape
                )
        else:
            # We don't care about F, C (it's one dimensional), but we do need
            # the array to be contiguous. This should _not_ return a copy if already
            data = self._nplike.ascontiguousarray(
                self._nplike.asarray(data, dtype=self._expected_dtype)
            )

            if data.ndim != 1:
                raise TypeError("Index data must be one-dimensional")

            if data.dtype.num == _longlong_num and data.dtype.isnative:
                assert np.dtype(np.longlong).itemsize == 8, (
                    "longlong is always 64-bit, right?"
                )
                data = data.view(np.int64)

            self._data = data
            native = data.dtype.isnative
            self.real = native and type(data) is cnp.ndarray
            tag = tag_of(data.dtype)
            if self.tag != 0 and self.tag != tag:
                raise NotImplementedError(
                    "while developing, we want to catch these errors"
                )

        if type(self) is Index:
            # Index(data) is an Index64, Index32, etc. The subclasses have no
            # fields of their own, so only the type of the object has to change.
            Py_SET_TYPE(self, class_of(tag))
        # Contents refuse an Index without a tag: kernels would misread its data
        self.tag = tag if native else 0

    @classmethod
    def zeros(
        cls, length: ShapeItem, nplike: NumpyLike, dtype: DType | None = None
    ) -> Index:
        if dtype is None:
            dtype = cls._expected_dtype
        return new_index(nplike.zeros(length, dtype=dtype), nplike)

    @classmethod
    def empty(
        cls, length: ShapeItem, nplike: NumpyLike, dtype: DType | None = None
    ) -> Index:
        if cls is Index64 and (dtype is None or dtype is np.int64):
            return empty_index64(length, nplike)
        if dtype is None:
            dtype = cls._expected_dtype
        return new_index(nplike.empty(length, dtype=dtype), nplike)

    @property
    def data(self) -> ArrayLike:
        return self._data

    @property
    def nplike(self) -> NumpyLike:
        return self._nplike

    @property
    def dtype(self) -> DType:
        return self._data.dtype

    @property
    def metadata(self) -> dict:
        if self._metadata is None:
            metadata = {}
            with cython.critical_section(self):
                if self._metadata is None:
                    publish()
                    self._metadata = metadata
        return self._metadata

    @property
    def ptr(self):
        return self._nplike.memory_ptr(self._data)

    cdef object length_(self):
        cdef TypeTracerArray data
        if self.real:
            return first_dimension(<cnp.ndarray>self._data)
        elif isinstance(self._data, TypeTracerArray):
            data = <TypeTracerArray>self._data
            data.mark_shape()
            return data._shape[0]
        else:
            return self._data.shape[0]

    cdef object maybe_length(self):
        return self.length_() if self.real else ak._util.maybe_shape_of(self._data)[0]

    def _maybe_length(self):
        return self.maybe_length()

    @property
    def length(self) -> ShapeItem:
        return self.length_()

    def forget_length(self) -> Self:
        tt = TypeTracer.instance()
        if isinstance(self._nplike, type(tt)):
            data = self._data
        else:
            data = self.raw(tt)

        assert hasattr(data, "forget_length")
        return type(self)(data.forget_length(), metadata=self._metadata, nplike=tt)

    def raw(self, nplike: NumpyLike) -> ArrayLike:
        return to_nplike(self.data, nplike, from_nplike=self._nplike)

    def materialize(self, type_) -> Index:
        (out,) = maybe_materialize(self._data, type_=type_)
        return Index(out, metadata=self.metadata, nplike=self._nplike)

    @property
    def is_all_materialized(self) -> bool:
        buffer = self._data
        if isinstance(buffer, VirtualNDArray):
            return buffer.is_materialized
        return True

    @property
    def is_any_materialized(self) -> bool:
        buffer = self._data
        if isinstance(buffer, VirtualNDArray):
            return buffer.is_materialized
        return True

    def __len__(self) -> int:
        return int(self.length_())

    @property
    def __array_interface__(self):
        return self._data.__array_interface__  # type: ignore[attr-defined]

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._data.__dlpack_device__()  # type: ignore[attr-defined]

    def __dlpack__(self, stream: Any = None) -> Any:
        if stream is None:
            return self._data.__dlpack__()  # type: ignore[attr-defined]
        else:
            return self._data.__dlpack__(stream=stream)  # type: ignore[attr-defined]

    def __repr__(self) -> str:
        return self._repr("", "", "")

    def _repr(self, indent: str, pre: str, post: str) -> str:
        out = [indent, pre, "<Index dtype="]
        out.append(repr(str(self.dtype)))
        out.append(" len=")
        out.append(repr(str(ak._util.maybe_length_of(self))))

        arraystr_lines = self._nplike.array_str(self._data, max_line_width=30).split(
            "\n"
        )

        if len(arraystr_lines) > 1 or self._metadata is not None:
            arraystr_lines = self._nplike.array_str(
                self._data, max_line_width=max(80 - len(indent) - 4, 40)
            ).split("\n")
            if len(arraystr_lines) > 5:
                arraystr_lines = [*arraystr_lines[:2], " ...", *arraystr_lines[-2:]]
            out.append(">\n" + indent + "    ")
            if self._metadata is not None:
                for k, v in self._metadata.items():
                    out.append(
                        f"<metadata key={k!r}>{v!r}</metadata>\n" + indent + "    "
                    )
            out.append(("\n" + indent + "    ").join(arraystr_lines))
            out.append("\n" + indent + "</Index>")
        else:
            if len(arraystr_lines) > 5:
                arraystr_lines = [*arraystr_lines[:2], " ...", *arraystr_lines[-2:]]
            out.append(">")
            out.append(arraystr_lines[0])
            out.append("</Index>")

        out.append(post)
        return "".join(out)

    @property
    def form(self) -> str:
        return _dtype_to_form[self._data.dtype]

    cdef Index range_(self, object start, object stop):
        return self[start:stop]

    def __getitem__(self, where):
        if isinstance(where, slice):
            if self.real and where.step is None:
                return new_like(self, (<cnp.ndarray>self._data)[where])
            elif self._nplike.known_data:
                # in non-typetracer mode (and if all lengths are known) we can check if the slice is a no-op
                # (i.e. slicing the full array) and shortcut to avoid noticeable python overhead
                if (
                    where.step == 1
                    and where.start == 0
                    and where.stop == self._data.shape[0]
                ):
                    return self
            else:
                where = ak._slicing.normalize_slice(where, self._nplike)

        out = self._data[where]

        if hasattr(out, "shape") and len(out.shape) != 0:
            # indexing never changes the dtype, so the concrete subclass is known
            return type(self)(out, metadata=self._metadata, nplike=self._nplike)
        else:
            return out

    def __setitem__(self, where, what):
        (data, where, what) = maybe_materialize(self._data, where, what)
        data[where] = what

    def to64(self) -> Index:
        return Index(self._nplike.astype(self._data, dtype=np.int64, copy=False))

    def __copy__(self) -> Self:
        return type(self)(self._data, metadata=self._metadata, nplike=self._nplike)

    def __deepcopy__(self, memo: dict) -> Self:
        return type(self)(
            copy.deepcopy(self._data, memo),
            metadata=copy.deepcopy(self._metadata, memo),
            nplike=self._nplike,
        )

    def __reduce__(self):
        state = {
            "_nplike": self._nplike,
            "_metadata": self._metadata,
            "_data": self._data,
        }
        state.update(getattr(self, "__dict__", {}))
        return copyreg.__newobj__, (type(self),), state

    def __setstate__(self, state):
        state = dict(state)
        data = state.pop("_data")
        metadata = state.pop("_metadata")
        nplike = state.pop("_nplike")
        if (
            type(data) is TypeTracerArray
            and self.tag != 0
            and self.tag == tag_of_tracer(<TypeTracerArray>data)
        ):
            # the constructor would touch the shape
            self._data = data
            self._nplike = nplike
            self._metadata = metadata
        else:
            Index.__init__(self, data, metadata=metadata, nplike=nplike)
        if state:
            self.__dict__.update(state)

    def _nbytes_part(self) -> ShapeItem:
        return self.data.nbytes

    def to_nplike(self, nplike: NumpyLike) -> Self:
        return type(self)(self.raw(nplike), metadata=self.metadata, nplike=nplike)

    def is_equal_to(
        self, other: Any, index_dtype: bool = True, numpyarray: bool = True
    ) -> bool:
        if index_dtype:
            return (
                not self._nplike.known_data
                or self._nplike.array_equal(self.data, other.data)
            ) and self._data.dtype == other.data.dtype

        else:
            return self._nplike.array_equal(self.data, other.data)

    def _touch_data(self):
        if hasattr(self._data, "touch_data"):
            self._data.touch_data()

    def _touch_shape(self):
        if hasattr(self._data, "touch_shape"):
            self._data.touch_shape()


cdef class Index8(Index):
    """Index8(data, *, metadata=None, nplike=None)
--

    """

    _expected_dtype = np.dtype(np.int8)

    def __cinit__(self):
        self.tag = INDEX8


cdef class IndexU8(Index):
    """IndexU8(data, *, metadata=None, nplike=None)
--

    """

    _expected_dtype = np.dtype(np.uint8)

    def __cinit__(self):
        self.tag = INDEXU8


cdef class Index32(Index):
    """Index32(data, *, metadata=None, nplike=None)
--

    """

    _expected_dtype = np.dtype(np.int32)

    def __cinit__(self):
        self.tag = INDEX32


cdef class IndexU32(Index):
    """IndexU32(data, *, metadata=None, nplike=None)
--

    """

    _expected_dtype = np.dtype(np.uint32)

    def __cinit__(self):
        self.tag = INDEXU32


cdef class Index64(Index):
    """Index64(data, *, metadata=None, nplike=None)
--

    """

    _expected_dtype = np.dtype(np.int64)

    def __cinit__(self):
        self.tag = INDEX64


for _cls in (Index, Index8, IndexU8, Index32, IndexU32, Index64):
    allow_patching(_cls)
