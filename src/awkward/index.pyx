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
cdef object numpy = Numpy.instance()
cdef object typetracer = TypeTracer.instance()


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


cdef type class_of(object data, object nplike):
    """
    The subclass of Index for data that needs no conversion, or None. Look at the data
    again before using a pointer: users can change the shape and dtype of their arrays.
    """
    cdef int num
    if (
        nplike is numpy
        and type(data) is cnp.ndarray
        and cnp.PyArray_NDIM(<cnp.ndarray>data) == 1
        # contiguous, aligned and native
        and cnp.PyArray_ISCARRAY_RO(<cnp.ndarray>data)
    ):
        num = cnp.PyArray_TYPE(<cnp.ndarray>data)
    elif (
        nplike is typetracer
        and type(data) is TypeTracerArray
        and len((<TypeTracerArray>data)._shape) == 1
        and (<TypeTracerArray>data)._dtype.isnative
    ):
        num = (<TypeTracerArray>data)._dtype.num
    else:
        return None
    if num == cnp.NPY_INT64:
        return Index64
    elif num == cnp.NPY_INT8:
        return Index8
    elif num == cnp.NPY_INT32:
        return Index32
    elif num == cnp.NPY_UINT32:
        return IndexU32
    elif num == cnp.NPY_UINT8:
        return IndexU8
    else:
        return None


cdef bint same_index(Index a, Index b) except -1:
    """Do two Indexes of the same nplike have equal values?"""
    if a._data is b._data:
        return True
    cdef type cls = class_of(a._data, numpy)
    cdef cnp.ndarray x, y
    if cls is not None and cls is class_of(b._data, numpy):
        x, y = a._data, b._data
        return (
            cnp.PyArray_NBYTES(x) == cnp.PyArray_NBYTES(y)
            and memcmp(cnp.PyArray_DATA(x), cnp.PyArray_DATA(y), cnp.PyArray_NBYTES(x))
            == 0
        )
    return a._nplike.array_equal(a._data, b._data)


cdef object first_of(Index self):
    """`self[0]`, as a Python integer"""
    if class_of(self._data, numpy) is Index64 and self.length_() > 0:
        return (<cnp.npy_int64*>cnp.PyArray_DATA(<cnp.ndarray>self._data))[0]
    return self[0]


cdef object last_of(Index self):
    """`self[-1]`, as a Python integer"""
    cdef cnp.ndarray data
    if class_of(self._data, numpy) is Index64 and self.length_() > 0:
        data = <cnp.ndarray>self._data
        return (<cnp.npy_int64*>cnp.PyArray_DATA(data))[cnp.PyArray_DIM(data, 0) - 1]
    return self[-1]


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
        if nplike is None:
            self._nplike = cast(
                "NumpyLike[ArrayLike]", nplike_of_obj(data, default=numpy)
            )
        else:
            self._nplike = nplike

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Index metadata must be None or a dict")
        self._metadata = metadata

        cdef type cls = class_of(data, self._nplike)
        if cls is not None and (type(self) is cls or type(self) is Index):
            if type(data) is TypeTracerArray:
                # Not the same object: its form key and report can be changed
                (<TypeTracerArray>data).touch_shape()
                data = (<TypeTracerArray>data).with_shape(
                    (<TypeTracerArray>data)._shape
                )
            self._data = data
            if type(self) is Index:
                self.__class__ = cls
            return

        # We don't care about F, C (it's one dimensional), but we do need
        # the array to be contiguous. This should _not_ return a copy if already
        self._data = self._nplike.ascontiguousarray(
            self._nplike.asarray(data, dtype=self._expected_dtype)
        )

        if self._data.ndim != 1:
            raise TypeError("Index data must be one-dimensional")

        dtype = self._data.dtype
        if not dtype.isnative:
            # kernels would misread swapped bytes
            dtype = dtype.newbyteorder("=")
            self._data = self._nplike.asarray(self._data, dtype=dtype)

        if dtype.num == _longlong_num:
            assert np.dtype(np.longlong).itemsize == 8, (
                "longlong is always 64-bit, right?"
            )

            self._data = self._data.view(np.int64)
            dtype = self._data.dtype

        if self._expected_dtype is None:
            # This changes the type but not the C struct or the table of C methods, so the
            # subclasses can have no fields, and no C methods that are not static
            try:
                self.__class__ = _dtype_key_to_index_cls[dtype.kind, dtype.itemsize]
            except KeyError:
                raise TypeError(
                    "Index data must be int8, uint8, int32, uint32, int64, not "
                    + repr(dtype)
                ) from None
        else:
            if self._data.dtype != self._expected_dtype:
                # self._data = self._data.astype(self._expected_dtype)   # copy/convert
                raise NotImplementedError(
                    "while developing, we want to catch these errors"
                )

    @classmethod
    def zeros(
        cls, length: ShapeItem, nplike: NumpyLike, dtype: DType | None = None
    ) -> Index:
        if dtype is None:
            dtype = cls._expected_dtype
        return Index(nplike.zeros(length, dtype=dtype), nplike=nplike)

    @classmethod
    def empty(
        cls, length: ShapeItem, nplike: NumpyLike, dtype: DType | None = None
    ) -> Index:
        if dtype is None:
            dtype = cls._expected_dtype
        return Index(nplike.empty(length, dtype=dtype), nplike=nplike)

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
        if type(self._data) is cnp.ndarray:
            return first_dimension(<cnp.ndarray>self._data)
        else:
            return self._data.shape[0]

    cdef object maybe_length(self):
        if type(self._data) is cnp.ndarray:
            return self.length_()
        return ak._util.maybe_shape_of(self._data)[0]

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

    def __getitem__(self, where):
        if isinstance(where, slice):
            if type(self._data) is cnp.ndarray and where.step is None:
                out = (<cnp.ndarray>self._data)[where]
                return type(self)(out, metadata=self._metadata, nplike=self._nplike)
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
        if type(data) is TypeTracerArray and class_of(data, nplike) is type(self):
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


cdef class IndexU8(Index):
    """IndexU8(data, *, metadata=None, nplike=None)
--

    """

    _expected_dtype = np.dtype(np.uint8)


cdef class Index32(Index):
    """Index32(data, *, metadata=None, nplike=None)
--

    """

    _expected_dtype = np.dtype(np.int32)


cdef class IndexU32(Index):
    """IndexU32(data, *, metadata=None, nplike=None)
--

    """

    _expected_dtype = np.dtype(np.uint32)


cdef class Index64(Index):
    """Index64(data, *, metadata=None, nplike=None)
--

    """

    _expected_dtype = np.dtype(np.int64)

    # Code that cimports Index64 calls these instead of the class methods of Index

    @staticmethod
    cdef Index64 zeros(object length, object nplike, object dtype=None):
        assert dtype is None or dtype is np.int64
        return Index64(nplike.zeros(length, dtype=np.int64), nplike=nplike)

    @staticmethod
    cdef Index64 empty(object length, object nplike, object dtype=None):
        assert dtype is None or dtype is np.int64
        cdef Index64 out
        cdef cnp.npy_intp size
        if nplike is not numpy or type(length) is not int:
            return Index64(nplike.empty(length, dtype=np.int64), nplike=nplike)
        # the same without the overhead of `numpy.empty`
        size = length
        out = Index64.__new__(Index64)
        out._data = cnp.PyArray_EMPTY(1, &size, cnp.NPY_INT64, 0)
        out._nplike = nplike
        return out


_longlong_num: Final[int] = np.dtype(np.longlong).num
# keyed by kind and width rather than by dtype, because `int64` and `longlong`
# compare (and hash) equal, and rather than by `dtype.num`, because the same width
# has different numbers across platforms (`int32` is NPY_INT or NPY_LONG)
_dtype_key_to_index_cls: Final[dict[tuple[str, int], type[Index]]] = {
    (cls._expected_dtype.kind, cls._expected_dtype.itemsize): cls
    for cls in (Index8, IndexU8, Index32, IndexU32, Index64)
}

for _cls in (Index, Index8, IndexU8, Index32, IndexU32, Index64):
    allow_patching(_cls)
