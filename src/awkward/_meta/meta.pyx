# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

cimport cython

from awkward._extension_types cimport MAX_NESTING, publish

import copyreg
from collections import Counter

from awkward._nplikes.numpy import Numpy
from awkward._parameters import type_parameters_equal
from awkward._regularize import is_integer
from awkward._typing import JSONMapping, JSONSerializable, Self
from awkward._util import UNSET, Sentinel
from awkward.errors import FieldNotFoundError

numpy = Numpy.instance()


cdef object cached(Meta self, str key):
    """With `remember`, this is what `functools.cached_property` was in Python."""
    return None if self._cache is None else self._cache.get(key)


cdef object remember(Meta self, str key, object value):
    if self._cache is None:
        cache = {}
        with cython.critical_section(self):
            if self._cache is None:
                publish()
                self._cache = cache
    return self._cache.setdefault(key, value)


cdef int check_nesting_again(Meta node, int depth) except -1:
    if depth > MAX_NESTING:
        raise RecursionError(
            f"{type(node).__name__} is nested more than {MAX_NESTING} levels deep"
        )
    if node.flags & (IS_RECORD | IS_UNION):
        for content in node.contents_():
            check_nesting_again(<Meta?>content, depth + 1)
    elif node.flags & (IS_LIST | IS_INDEXED | IS_OPTION):
        check_nesting_again(node.content_(), depth + 1)
    return 0


cdef list contents_to_visit(Meta self):
    """
    The contents, for functions that call themselves for each of them. That needs a limit,
    which is checked when a node is made, but its list of contents can be changed later.
    """
    cdef list contents = self.contents_()
    for content in contents:
        if (<Meta?>content).nesting >= self.nesting:
            check_nesting_again(self, 0)
            break
    return contents


cdef class Meta:
    """
    The structure that a layout (Content) and its Form have in common, and what can
    be said about it without looking at the data.

    Upstream has one mixin for every type of node, in `_meta/listmeta.py` and so on.
    Extension types cannot have mixins, so each property has a branch for each of them:
    `IS_LIST` is for ListMeta, ListOffsetMeta and RegularMeta, `IS_RECORD` for
    RecordMeta, and the last `else` for the nodes that are an option or indexed.

    Compiled code calls the C method that has the name of the property and an
    underscore, such as `purelist_depth_()`.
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

    # the attributes in a pickle
    _state_names = ()

    cdef Meta content_(self):
        raise NotImplementedError

    cdef list contents_(self):
        raise NotImplementedError

    cdef list field_list(self):
        raise NotImplementedError

    cdef Py_ssize_t _mergeable_ndim(self) except -1:
        raise NotImplementedError

    cdef object _mergeable_dtype(self):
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

    cdef int count_nesting(self) except -1:
        cdef Meta content
        cdef int nesting = 0
        if self.flags & (IS_RECORD | IS_UNION):
            for content in self.contents_():
                nesting = max(nesting, content.nesting)
        elif self.flags & (IS_LIST | IS_INDEXED | IS_OPTION):
            nesting = self.content_().nesting
        else:
            return 0
        if nesting >= MAX_NESTING:
            raise RecursionError(
                f"{type(self).__name__} is nested more than {MAX_NESTING} levels deep"
            )
        self.nesting = nesting + 1
        return 0

    cpdef object parameter(self, object key):
        """
        Returns a parameter's value or None.

        (No distinction is ever made between unset parameters and parameters set to None.)
        """
        cdef object parameters = self._parameters
        if parameters is None:
            return None
        elif type(parameters) is dict:
            return (<dict>parameters).get(key)
        else:
            return parameters.get(key)

    cdef bint is_string_like(self) except -1:
        """Is this a string or bytestring?"""
        if self._parameters is None or not self.flags & IS_LIST:
            return False
        return self.parameter("__array__") in ("string", "bytestring")

    cdef object purelist_parameters_(self, tuple keys):
        if self._parameters is not None:
            for key in keys:
                if key in self._parameters:
                    return self._parameters[key]

        if self.flags & IS_UNION:
            contents = contents_to_visit(self)
            for key in keys:
                out = (<Meta?>contents[0]).purelist_parameters_((key,))
                for content in contents[1:]:
                    if out != (<Meta?>content).purelist_parameters_((key,)):
                        out = None
                        break
                if out is not None:
                    return out
            return None
        elif self.flags & (IS_NUMPY | IS_UNKNOWN | IS_RECORD):
            return None
        else:
            return self.content_().purelist_parameters_(keys)

    def purelist_parameter(self, key: str) -> JSONSerializable:
        """
        Return the value of the outermost parameter matching `key` in a sequence
        of nested lists, stopping at the first record or tuple layer.

        If a layer has #ak.types.UnionType, the value is only returned if all
        possibilities have the same value.
        """
        return self.purelist_parameters_((key,))

    def purelist_parameters(self, *keys: str) -> JSONSerializable:
        """
        Return the value of the outermost parameter matching one of `keys` in a sequence
        of nested lists, stopping at the first record or tuple layer.

        If a layer has #ak.types.UnionType, the value is only returned if all
        possibilities have the same value.
        """
        return self.purelist_parameters_(keys)

    cdef bint is_identity_like_(self) except -1:
        if self.flags & IS_UNKNOWN:
            return True
        elif self.flags & IS_UNMASKED or (
            self.flags & IS_OPTION and self.flags & IS_INDEXED
        ):
            return self.content_().is_identity_like_()
        else:
            return False

    @property
    def is_identity_like(self) -> bool:
        return self.is_identity_like_()

    cdef bint purelist_isregular_(self) except -1:
        if self.flags & (IS_NUMPY | IS_UNKNOWN | IS_RECORD):
            return True
        elif self.flags & IS_UNION:
            for content in contents_to_visit(self):
                if not (<Meta?>content).purelist_isregular_():
                    return False
            return True
        elif self.flags & IS_LIST and not self.flags & IS_REGULAR:
            # strings are items and not lists, as in `purelist_depth`
            return self.is_string_like()
        else:
            return self.content_().purelist_isregular_()

    @property
    def purelist_isregular(self) -> bool:
        """
        Returns True if all dimensions down to the first record or tuple layer have
        #ak.types.RegularType; False otherwise.
        """
        return self.purelist_isregular_()

    cdef Py_ssize_t purelist_depth_(self) except? -2:
        cdef Py_ssize_t out
        if self.flags & IS_NUMPY:
            return self._mergeable_ndim()
        elif self.flags & (IS_UNKNOWN | IS_RECORD):
            return 1
        elif self.flags & IS_UNION:
            contents = contents_to_visit(self)
            assert len(contents) != 0
            out = (<Meta?>contents[0]).purelist_depth_()
            for content in contents[1:]:
                if out != (<Meta?>content).purelist_depth_():
                    return -1
            return out
        elif self.flags & IS_LIST:
            if self.is_string_like():
                return 1
            out = self.content_().purelist_depth_()
            return -1 if out == -1 else out + 1
        else:
            return self.content_().purelist_depth_()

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
        return self.purelist_depth_()

    cdef tuple minmax_depth_(self):
        if self.flags & IS_NUMPY:
            depth = self._mergeable_ndim()
            return (depth, depth)
        elif self.flags & IS_UNKNOWN:
            return (1, 1)
        elif self.flags & (IS_RECORD | IS_UNION):
            out = cached(self, "minmax_depth")
            if out is not None:
                return out
            contents = contents_to_visit(self)
            if len(contents) == 0:
                return (1, 1) if self.flags & IS_RECORD else (0, 0)
            mindepth, maxdepth = (<Meta?>contents[0]).minmax_depth_()
            for content in contents[1:]:
                mindepth_, maxdepth_ = (<Meta?>content).minmax_depth_()
                if mindepth_ < mindepth:
                    mindepth = mindepth_
                if maxdepth_ > maxdepth:
                    maxdepth = maxdepth_
            return remember(self, "minmax_depth", (mindepth, maxdepth))
        elif self.flags & IS_LIST:
            if self.is_string_like():
                return (1, 1)
            mindepth, maxdepth = self.content_().minmax_depth_()
            return (mindepth + 1, maxdepth + 1)
        else:
            return self.content_().minmax_depth_()

    @property
    def minmax_depth(self) -> tuple[int, int]:
        return self.minmax_depth_()

    cdef tuple branch_depth_(self):
        if self.flags & IS_NUMPY:
            return (False, self._mergeable_ndim())
        elif self.flags & IS_UNKNOWN:
            return (False, 1)
        elif self.flags & (IS_RECORD | IS_UNION):
            out = cached(self, "branch_depth")
            if out is not None:
                return out
            contents = contents_to_visit(self)
            if len(contents) == 0:
                return (False, 1)
            any_branch = False
            min_depth = None
            for content in contents:
                branch, depth = (<Meta?>content).branch_depth_()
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
            branch, depth = self.content_().branch_depth_()
            return (branch, depth + 1)
        else:
            return self.content_().branch_depth_()

    @property
    def branch_depth(self) -> tuple[bool, int]:
        return self.branch_depth_()

    cdef list fields_(self):
        if self.flags & IS_RECORD:
            fields = self.field_list()
            if fields is None:
                return [str(i) for i in range(len(self.contents_()))]
            else:
                return fields
        elif self.flags & (IS_NUMPY | IS_UNKNOWN):
            return []
        elif self.flags & IS_UNION:
            out = cached(self, "fields")
            if out is not None:
                return out
            contents = contents_to_visit(self)
            field_counts = Counter(
                [f for c in contents for f in (<Meta?>c).fields_()]
            )
            return remember(
                self, "fields", [f for f, n in field_counts.items() if n == len(contents)]
            )
        else:
            return self.content_().fields_()

    @property
    def fields(self) -> list[str]:
        return self.fields_()

    cdef bint is_tuple_(self) except -1:
        if self.flags & IS_RECORD:
            return self.field_list() is None
        elif self.flags & (IS_NUMPY | IS_UNKNOWN):
            return False
        elif self.flags & IS_UNION:
            contents = contents_to_visit(self)
            for content in contents:
                if not (<Meta?>content).is_tuple_():
                    return False
            return len(contents) > 0
        else:
            return self.content_().is_tuple_()

    @property
    def is_tuple(self) -> bool:
        return self.is_tuple_()

    @property
    def dimension_optiontype(self) -> bool:
        if self.flags & IS_OPTION:
            return True
        elif self.flags & IS_UNION:
            for content in contents_to_visit(self):
                if content.dimension_optiontype:
                    return True
        return False

    cpdef bint _mergeable_next(
        self, Meta other, bint mergebool, object mergecastable
    ) except -1:
        """Compare metadata without reading, allocating, or merging data buffers."""
        if self.flags & (IS_UNKNOWN | IS_UNION):
            return True
        elif self.flags & (IS_INDEXED | IS_OPTION):
            return mergeable_wrapper(self, other, mergebool, mergecastable)
        elif self.flags & IS_LIST:
            return mergeable_list(self, other, mergebool, mergecastable)
        elif self.flags & IS_RECORD:
            return mergeable_record(self, other, mergebool, mergecastable)
        else:
            return mergeable_numpy(self, other, mergebool, mergecastable)

    def copy(self, *, parameters: JSONMapping | Sentinel | None = UNSET) -> Self:
        raise NotImplementedError

    def __reduce__(self):
        state = {name: getattr(self, name) for name in self._state_names}
        # Python subclasses have a __dict__
        state.update(getattr(self, "__dict__", {}))
        return copyreg.__newobj__, (type(self),), state

    cdef int set_state(self, dict state) except -1:
        self._parameters = state["_parameters"]
        self.count_nesting()
        return 0

    def __setstate__(self, state):
        # The constructor would touch the shapes of typetracers, and refuse parameters
        # that were changed later.
        self.set_state(state)
        # Python subclasses have a __dict__
        if hasattr(self, "__dict__"):
            names = self._state_names
            self.__dict__.update({k: v for k, v in state.items() if k not in names})


cdef Meta _mergeable_regular(Meta self):
    # Mergeability ignores regular-list sizes. Use unit dimensions so that
    # even an unknown virtual shape never needs to be resolved.
    from awkward.forms.numpyform import NumpyForm
    from awkward.types.numpytype import dtype_to_primitive

    return NumpyForm(
        dtype_to_primitive(self._mergeable_dtype()),
        (1,) * (self._mergeable_ndim() - 1),
        parameters=self._parameters,
    ).to_RegularForm()


cdef bint mergeable_list(
    Meta self, Meta other, bint mergebool, object mergecastable
) except -1:
    if other.is_identity_like_() or other.flags & IS_UNION:
        return True
    if other.flags & (IS_INDEXED | IS_OPTION):
        return self._mergeable_next(other.content_(), mergebool, mergecastable)
    if not type_parameters_equal(self._parameters, other._parameters):
        return False
    if other.flags & IS_LIST:
        return self.content_()._mergeable_next(other.content_(), mergebool, mergecastable)
    if other.flags & IS_NUMPY and other._mergeable_ndim() > 1:
        return self._mergeable_next(_mergeable_regular(other), mergebool, mergecastable)
    return False


cdef bint mergeable_wrapper(
    Meta self, Meta other, bint mergebool, object mergecastable
) except -1:
    if other.is_identity_like_() or other.flags & IS_UNION:
        return True
    if other.flags & (IS_INDEXED | IS_OPTION):
        return self.content_()._mergeable_next(other.content_(), mergebool, mergecastable)
    return self.content_()._mergeable_next(other, mergebool, mergecastable)


cdef bint mergeable_numpy(
    Meta self, Meta other, bint mergebool, object mergecastable
) except -1:
    if other.is_identity_like_() or other.flags & IS_UNION:
        return True
    if other.flags & (IS_INDEXED | IS_OPTION):
        return self._mergeable_next(other.content_(), mergebool, mergecastable)
    if not type_parameters_equal(self._parameters, other._parameters):
        return False
    if self._mergeable_ndim() > 1:
        return _mergeable_regular(self)._mergeable_next(other, mergebool, mergecastable)
    if not other.flags & IS_NUMPY or other._mergeable_ndim() > 1:
        return False
    left = self._mergeable_dtype()
    right = other._mergeable_dtype()
    if left == right:
        return True
    # What `np.issubdtype` says, but ten times faster. NumPy's timedelta64 ("m") is a
    # signed integer.
    if (left.kind == "b" and right.kind in "iufcm") or (
        left.kind in "iufcm" and right.kind == "b"
    ):
        return mergebool
    if left.kind in "mM" or right.kind in "mM":
        return False
    if mergecastable == "family":
        for family in ("iu", "f", "c"):
            if left.kind in family and right.kind in family:
                return True
        return False
    if mergecastable in ("same_kind", "equiv"):
        # Casting compares dtype descriptors, never device buffers. Use the
        # same NumPy rule for forms, layouts and mixed-backend metadata.
        return numpy.can_cast(left, right, casting=mergecastable) or numpy.can_cast(
            right, left, casting=mergecastable
        )
    raise TypeError(f"unrecognized mergecastable option: {mergecastable}")


cdef bint mergeable_record(
    Meta self, Meta other, bint mergebool, object mergecastable
) except -1:
    if other.is_identity_like_() or other.flags & IS_UNION:
        return True
    if other.flags & (IS_INDEXED | IS_OPTION):
        return self._mergeable_next(other.content_(), mergebool, mergecastable)
    if not type_parameters_equal(self._parameters, other._parameters):
        return False
    if not other.flags & IS_RECORD:
        return False
    cdef list left_fields = self.field_list(), right_fields = other.field_list()
    cdef list left_contents = contents_to_visit(self)
    cdef list right_contents = contents_to_visit(other)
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
            if not (<Meta?>left)._mergeable_next(right, mergebool, mergecastable):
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
        return (<Meta?>left_contents[0])._mergeable_next(
            right_contents[1], mergebool, mergecastable
        ) and (<Meta?>left_contents[1])._mergeable_next(
            right_contents[0], mergebool, mergecastable
        )
    other_contents = dict(
        zip(reversed(right_fields), reversed(right_contents), strict=True)
    )
    if other_contents.keys() != set(left_fields):
        return False
    for field, content in zip(left_fields, left_contents, strict=True):
        if not (<Meta?>content)._mergeable_next(
            other_contents[field], mergebool, mergecastable
        ):
            return False
    return True


cdef object index_to_field(Meta self, object index):
    cdef list contents = self.contents_(), fields = self.field_list()
    if 0 <= index < len(contents):
        return str(index) if fields is None else fields[index]
    else:
        raise IndexError(f"no index {index} in record with {len(contents)} fields")


cdef Py_ssize_t field_to_index(Meta self, object field) except -1:
    cdef list contents = self.contents_(), fields = self.field_list()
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
            return 0 <= i < len(self.contents_())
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
    return self.contents_()[index]
