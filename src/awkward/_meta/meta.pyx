# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

cimport cython

import copyreg
from collections import Counter

from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._parameters import type_parameters_equal
from awkward._regularize import is_integer
from awkward._typing import JSONMapping, JSONSerializable, Literal, Self
from awkward._util import UNSET, Sentinel
from awkward.errors import FieldNotFoundError

np = NumpyMetadata.instance()
numpy = Numpy.instance()


cdef extern from "<atomic>" namespace "std" nogil:
    cdef enum memory_order "std::memory_order":
        memory_order_release "std::memory_order_release"
    void atomic_thread_fence(memory_order)


cdef extern from *:
    """
    static void awkward_allow_patching(PyObject* cls) {
        ((PyTypeObject*)cls)->tp_flags &= ~Py_TPFLAGS_IMMUTABLETYPE;
        PyType_Modified((PyTypeObject*)cls);
    }
    """
    void awkward_allow_patching(object)


cdef void allow_patching(object cls) noexcept:
    """
    Let Python code replace methods of an extension type, as it can those of a Python
    class (vector's tests do). Only calls through Python lookup see the new method.
    """
    awkward_allow_patching(cls)


cdef void publish() noexcept:
    """
    Without the GIL, a field may be read while another thread sets it. That is safe
    if the field changes only once, from None, in a critical section, and this is
    called right before: the reader sees None or a complete object.
    """
    atomic_thread_fence(memory_order_release)


cdef object cached(Meta self, str key):
    return None if self._cache is None else self._cache.get(key)


cdef object remember(Meta self, str key, object value):
    if self._cache is None:
        cache = {}
        with cython.critical_section(self):
            if self._cache is None:
                publish()
                self._cache = cache
    return self._cache.setdefault(key, value)


cdef class Meta:
    """
    The structure that a layout (Content) and its Form have in common, and what can
    be said about it without looking at the data.
    """

    is_numpy = False
    is_unknown = False
    is_list = False
    is_regular = False
    is_option = False
    is_indexed = False
    is_record = False
    is_union = False
    is_leaf = False
    is_unmasked = False

    # the attributes in a pickle, and what they are called in the constructor
    _state_names = {}

    cdef Meta child(self):
        raise NotImplementedError

    cdef list children(self):
        raise NotImplementedError

    cdef list field_list(self):
        raise NotImplementedError

    cdef Py_ssize_t leaf_ndim(self) except -1:
        raise NotImplementedError

    cdef object leaf_dtype(self):
        raise NotImplementedError

    @property
    def parameters(self) -> JSONMapping:
        """
        Free-form parameters associated with every array node as a dict from parameter
        name to its JSON-like value. Some parameters are special and are used to assign
        behaviors to the data.

        Note that the dict returned by this property is a *view* of the array node's
        parameters. *Changing the dict will change the array!*

        See #ak.behavior.
        """
        if self._parameters is None:
            parameters = {}
            with cython.critical_section(self):
                if self._parameters is None:
                    publish()
                    self._parameters = parameters
        return self._parameters

    cdef object get_parameter(self, object key):
        cdef object parameters = self._parameters
        if parameters is None:
            return None
        elif type(parameters) is dict:
            return (<dict>parameters).get(key)
        else:
            return parameters.get(key)

    def parameter(self, key: str) -> JSONSerializable:
        """
        Returns a parameter's value or None.

        (No distinction is ever made between unset parameters and parameters set to None.)
        """
        return self.get_parameter(key)

    cdef bint is_string_like(self) except -1:
        """Is this a string or bytestring?"""
        if self._parameters is None or not self.flags & IS_LIST:
            return False
        return self.get_parameter("__array__") in ("string", "bytestring")

    cdef object outer_parameters(self, tuple keys):
        if self._parameters is not None:
            for key in keys:
                if key in self._parameters:
                    return self._parameters[key]

        if self.flags & IS_UNION:
            contents = self.children()
            for key in keys:
                out = (<Meta>contents[0]).outer_parameters((key,))
                for content in contents[1:]:
                    if out != (<Meta>content).outer_parameters((key,)):
                        out = None
                        break
                if out is not None:
                    return out
            return None
        elif self.flags & (IS_NUMPY | IS_UNKNOWN | IS_RECORD):
            return None
        else:
            return self.child().outer_parameters(keys)

    def purelist_parameter(self, key: str) -> JSONSerializable:
        """
        Return the value of the outermost parameter matching `key` in a sequence
        of nested lists, stopping at the first record or tuple layer.

        If a layer has #ak.types.UnionType, the value is only returned if all
        possibilities have the same value.
        """
        return self.outer_parameters((key,))

    def purelist_parameters(self, *keys: str) -> JSONSerializable:
        """
        Return the value of the outermost parameter matching one of `keys` in a sequence
        of nested lists, stopping at the first record or tuple layer.

        If a layer has #ak.types.UnionType, the value is only returned if all
        possibilities have the same value.
        """
        return self.outer_parameters(keys)

    cdef bint identity_like(self) except -1:
        if self.flags & IS_UNKNOWN:
            return True
        elif self.flags & IS_UNMASKED or (
            self.flags & IS_OPTION and self.flags & IS_INDEXED
        ):
            return self.child().identity_like()
        else:
            return False

    @property
    def is_identity_like(self) -> bool:
        return self.identity_like()

    cdef bint all_regular(self) except -1:
        if self.flags & (IS_NUMPY | IS_UNKNOWN | IS_RECORD):
            return True
        elif self.flags & IS_UNION:
            for content in self.children():
                if not (<Meta>content).all_regular():
                    return False
            return True
        elif self.flags & IS_LIST and not self.flags & IS_REGULAR:
            return False
        else:
            return self.child().all_regular()

    @property
    def purelist_isregular(self) -> bool:
        """
        Returns True if all dimensions down to the first record or tuple layer have
        #ak.types.RegularType; False otherwise.
        """
        return self.all_regular()

    cdef Py_ssize_t depth(self) except? -2:
        cdef Py_ssize_t out, other
        if self.flags & IS_NUMPY:
            return self.leaf_ndim()
        elif self.flags & (IS_UNKNOWN | IS_RECORD):
            return 1
        elif self.flags & IS_UNION:
            contents = self.children()
            assert len(contents) != 0
            out = (<Meta>contents[0]).depth()
            for content in contents[1:]:
                if out != (<Meta>content).depth():
                    return -1
            return out
        elif self.flags & IS_LIST:
            if self.is_string_like():
                return 1
            out = self.child().depth()
            return -1 if out == -1 else out + 1
        else:
            return self.child().depth()

    @property
    def purelist_depth(self) -> int:
        """
        Number of dimensions of nested lists, not counting anything deeper than the
        first record or tuple layer, if any. The depth of a one-dimensional array is
        `1`.

        If the array contains #ak.types.UnionType data and its contents have
        equal depths, the return value is that depth. If they do not have equal
        depths, the return value is `-1`.
        """
        return self.depth()

    cdef tuple depth_range(self):
        if self.flags & IS_NUMPY:
            depth = self.leaf_ndim()
            return (depth, depth)
        elif self.flags & IS_UNKNOWN:
            return (1, 1)
        elif self.flags & (IS_RECORD | IS_UNION):
            out = cached(self, "minmax_depth")
            if out is not None:
                return out
            contents = self.children()
            if len(contents) == 0:
                return (1, 1) if self.flags & IS_RECORD else (0, 0)
            mindepth, maxdepth = (<Meta>contents[0]).depth_range()
            for content in contents[1:]:
                mindepth_, maxdepth_ = (<Meta>content).depth_range()
                if mindepth_ < mindepth:
                    mindepth = mindepth_
                if maxdepth_ > maxdepth:
                    maxdepth = maxdepth_
            return remember(self, "minmax_depth", (mindepth, maxdepth))
        elif self.flags & IS_LIST:
            if self.is_string_like():
                return (1, 1)
            mindepth, maxdepth = self.child().depth_range()
            return (mindepth + 1, maxdepth + 1)
        else:
            return self.child().depth_range()

    @property
    def minmax_depth(self) -> tuple[int, int]:
        return self.depth_range()

    cdef tuple depth_branch(self):
        if self.flags & IS_NUMPY:
            return (False, self.leaf_ndim())
        elif self.flags & IS_UNKNOWN:
            return (False, 1)
        elif self.flags & (IS_RECORD | IS_UNION):
            out = cached(self, "branch_depth")
            if out is not None:
                return out
            contents = self.children()
            if len(contents) == 0:
                return (False, 1)
            any_branch = False
            min_depth = None
            for content in contents:
                branch, depth = (<Meta>content).depth_branch()
                if min_depth is None:
                    min_depth = depth
                if branch or min_depth != depth:
                    any_branch = True
                if min_depth > depth:
                    min_depth = depth
            return remember(self, "branch_depth", (any_branch, min_depth))
        elif self.flags & IS_LIST:
            if self.is_string_like():
                return (False, 1)
            branch, depth = self.child().depth_branch()
            return (branch, depth + 1)
        else:
            return self.child().depth_branch()

    @property
    def branch_depth(self) -> tuple[bool, int]:
        return self.depth_branch()

    cdef list field_names(self):
        if self.flags & IS_RECORD:
            fields = self.field_list()
            if fields is not None:
                return fields
            out = cached(self, "fields")
            if out is not None:
                return out
            return remember(
                self, "fields", [str(i) for i in range(len(self.children()))]
            )
        elif self.flags & (IS_NUMPY | IS_UNKNOWN):
            return []
        elif self.flags & IS_UNION:
            out = cached(self, "fields")
            if out is not None:
                return out
            contents = self.children()
            field_counts = Counter(
                [f for c in contents for f in (<Meta>c).field_names()]
            )
            return remember(
                self, "fields", [f for f, n in field_counts.items() if n == len(contents)]
            )
        else:
            return self.child().field_names()

    @property
    def fields(self) -> list[str]:
        return self.field_names()

    cdef bint tuple_like(self) except -1:
        if self.flags & IS_RECORD:
            return self.field_list() is None
        elif self.flags & (IS_NUMPY | IS_UNKNOWN):
            return False
        elif self.flags & IS_UNION:
            contents = self.children()
            for content in contents:
                if not (<Meta>content).tuple_like():
                    return False
            return len(contents) > 0
        else:
            return self.child().tuple_like()

    @property
    def is_tuple(self) -> bool:
        return self.tuple_like()

    cdef bint option_dimension(self) except -1:
        if self.flags & IS_OPTION:
            return True
        elif self.flags & IS_UNION:
            for content in self.children():
                if (<Meta>content).option_dimension():
                    return True
        return False

    @property
    def dimension_optiontype(self) -> bool:
        return self.option_dimension()

    def _mergeable_next(
        self,
        Meta other,
        mergebool: bool,
        mergecastable: Literal["same_kind", "equiv", "family"],
    ) -> bool:
        """Compare metadata without reading, allocating, or merging data buffers."""
        return mergeable_next(self, other, mergebool, mergecastable)

    def copy(self, *, parameters: JSONMapping | Sentinel | None = UNSET) -> Self:
        raise NotImplementedError

    def __reduce_ex__(self, protocol):
        state = {name: getattr(self, name) for name in self._state_names}
        # Python subclasses have a __dict__
        state.update(getattr(self, "__dict__", {}))
        return copyreg.__newobj__, (type(self),), state

    def __setstate__(self, state):
        names = self._state_names
        for cls in type(self).__mro__:
            if "_state_names" in cls.__dict__:
                break
        cls.__init__(self, **{names[k]: v for k, v in state.items() if k in names})
        if hasattr(self, "__dict__"):
            self.__dict__.update({k: v for k, v in state.items() if k not in names})


cdef Meta numpy_as_regular(Meta self):
    # Mergeability ignores regular-list sizes. Use unit dimensions so that
    # even an unknown virtual shape never needs to be resolved.
    from awkward.forms.form import NumpyForm
    from awkward.types.numpytype import dtype_to_primitive

    return NumpyForm(
        dtype_to_primitive(self.leaf_dtype()),
        (1,) * (self.leaf_ndim() - 1),
        parameters=self._parameters,
    ).to_RegularForm()


cdef bint mergeable_next(
    Meta self, Meta other, bint mergebool, object mergecastable
) except -1:
    if self.flags & (IS_UNKNOWN | IS_UNION):
        return True
    if other.flags & IS_UNION or other.identity_like():
        return True
    if self.flags & (IS_INDEXED | IS_OPTION):
        if other.flags & (IS_INDEXED | IS_OPTION):
            other = other.child()
        return mergeable_next(self.child(), other, mergebool, mergecastable)
    if other.flags & (IS_INDEXED | IS_OPTION):
        return mergeable_next(self, other.child(), mergebool, mergecastable)
    if not (
        self._parameters is None and other._parameters is None
    ) and not type_parameters_equal(self._parameters, other._parameters):
        return False
    if self.flags & IS_LIST:
        if other.flags & IS_LIST:
            return mergeable_next(
                self.child(), other.child(), mergebool, mergecastable
            )
        if other.flags & IS_NUMPY and other.leaf_ndim() > 1:
            return mergeable_next(
                self, numpy_as_regular(other), mergebool, mergecastable
            )
        return False
    elif self.flags & IS_RECORD:
        return other.flags & IS_RECORD and mergeable_records(
            self, other, mergebool, mergecastable
        )
    else:
        if self.leaf_ndim() > 1:
            return mergeable_next(
                numpy_as_regular(self), other, mergebool, mergecastable
            )
        if not other.flags & IS_NUMPY or other.leaf_ndim() > 1:
            return False
        return mergeable_dtypes(
            self.leaf_dtype(), other.leaf_dtype(), mergebool, mergecastable
        )


cdef bint mergeable_dtypes(
    object left, object right, bint mergebool, object mergecastable
) except -1:
    if left == right:
        return True
    if (np.issubdtype(left, np.bool_) and np.issubdtype(right, np.number)) or (
        np.issubdtype(left, np.number) and np.issubdtype(right, np.bool_)
    ):
        return mergebool
    for dtype in (left, right):
        if np.issubdtype(dtype, np.datetime64) or np.issubdtype(dtype, np.timedelta64):
            return False
    if mergecastable == "family":
        for family in (np.integer, np.floating, np.complexfloating):
            if np.issubdtype(left, family) and np.issubdtype(right, family):
                return True
        return False
    if mergecastable in ("same_kind", "equiv"):
        # Casting compares dtype descriptors, never device buffers. Use the
        # same NumPy rule for forms, layouts and mixed-backend metadata.
        return numpy.can_cast(left, right, casting=mergecastable) or numpy.can_cast(
            right, left, casting=mergecastable
        )
    raise TypeError(f"unrecognized mergecastable option: {mergecastable}")


cdef bint mergeable_records(
    Meta self, Meta other, bint mergebool, object mergecastable
) except -1:
    cdef list left_fields = self.field_list(), right_fields = other.field_list()
    cdef list left_contents = self.children(), right_contents = other.children()
    if left_fields is None:
        if right_fields is not None or len(left_contents) != len(right_contents):
            return False
    elif right_fields is None:
        return False
    # Named merging resolves duplicate names to the first matching field.
    if left_fields == right_fields and (
        left_fields is None
        or (
            left_fields[0] != left_fields[1]
            if len(left_fields) == 2
            else len(set(left_fields)) == len(left_fields)
        )
    ):
        # Compare stored metadata directly: no generated tuple names,
        # length resolution, field slicing, or generator allocation.
        for left, right in zip(left_contents, right_contents, strict=True):
            if not mergeable_next(left, right, mergebool, mergecastable):
                return False
        return True
    # Resolve reordered names once. Reverse traversal preserves the first
    # matching field when duplicate names are present.
    assert left_fields is not None and right_fields is not None
    if (
        len(left_fields) == len(right_fields) == 2
        and left_fields[0] != left_fields[1]
        and left_fields[0] == right_fields[1]
        and left_fields[1] == right_fields[0]
    ):
        return mergeable_next(
            left_contents[0], right_contents[1], mergebool, mergecastable
        ) and mergeable_next(
            left_contents[1], right_contents[0], mergebool, mergecastable
        )
    other_contents = dict(
        zip(reversed(right_fields), reversed(right_contents), strict=True)
    )
    if other_contents.keys() != set(left_fields):
        return False
    for field, content in zip(left_fields, left_contents, strict=True):
        if not mergeable_next(
            content, other_contents[field], mergebool, mergecastable
        ):
            return False
    return True


cdef object index_to_field(Meta self, object index):
    cdef list contents = self.children(), fields = self.field_list()
    if 0 <= index < len(contents):
        return str(index) if fields is None else fields[index]
    else:
        raise IndexError(f"no index {index} in record with {len(contents)} fields")


cdef Py_ssize_t field_to_index(Meta self, object field) except -1:
    cdef list contents = self.children(), fields = self.field_list()
    if fields is None:
        try:
            i = int(field)
        except ValueError:
            pass
        else:
            if 0 <= i < len(contents):
                return i
    else:
        try:
            return fields.index(field)
        except ValueError:
            pass
    raise FieldNotFoundError(f"no field {field!r} in record with {len(contents)} fields")


cdef bint has_field(Meta self, object field) except -1:
    cdef list fields = self.field_list()
    if fields is None:
        try:
            i = int(field)
        except ValueError:
            return False
        else:
            return 0 <= i < len(self.children())
    else:
        return field in fields


cdef object select_content(Meta self, object index_or_field):
    if is_integer(index_or_field):
        index = index_or_field
    elif isinstance(index_or_field, str):
        index = field_to_index(self, index_or_field)
    else:
        raise TypeError(
            f"index_or_field must be an integer (index) or string (field), not {index_or_field!r}"
        )
    return self.children()[index]
