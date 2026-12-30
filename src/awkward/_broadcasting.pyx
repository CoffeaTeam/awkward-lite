# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

cimport cython

from awkward._backends.backend cimport Backend
from awkward._meta.meta cimport (
    IS_INDEXED,
    IS_LIST,
    IS_NUMPY,
    IS_OPTION,
    IS_RECORD,
    IS_REGULAR,
    IS_UNION,
    IS_UNKNOWN,
    IS_UNMASKED,
)
from awkward.contents.bytemaskedarray cimport ByteMaskedArray
from awkward.contents.content cimport Content, copy_context, first
from awkward.contents.indexedoptionarray cimport IndexedOptionArray
from awkward.contents.listarray cimport ListArray
from awkward.contents.listoffsetarray cimport ListOffsetArray, new_listoffsetarray
from awkward.contents.numpyarray cimport NumpyArray
from awkward.contents.recordarray cimport RecordArray
from awkward.contents.regulararray cimport RegularArray, new_regulararray
from awkward.contents.unionarray cimport UnionArray
from awkward.contents.unmaskedarray cimport UnmaskedArray
from awkward.index cimport Index, Index8, Index64, last_of, same_index

import enum
import functools
import itertools
from collections.abc import Sequence

import awkward as ak
from awkward._backends.dispatch import backend_of
from awkward._namedaxis import (
    NAMED_AXIS_KEY,
    NamedAxesWithDims,
    _add_named_axis,
    _unify_named_axis,
)
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._nplikes.shape import ShapeItem, unknown_length
from awkward._parameters import (
    parameters_are_empty,
    parameters_are_equal,
    parameters_intersect,
)
from awkward._typing import Any, JSONMapping
from awkward._util import Sentinel
from awkward.forms import ByteMaskedForm
from awkward.record import Record

np = NumpyMetadata.instance()
numpy = Numpy.instance()


cdef object length_of_broadcast(object inputs):
    max_length = None
    cdef bint has_seen_unknown_length = False
    for x in inputs:
        if not isinstance(x, Content):
            continue
        length = (<Content>x).length_()
        if length is unknown_length:
            has_seen_unknown_length = True
        elif max_length is None:
            max_length = length
        else:
            max_length = max(max_length, length)

    if has_seen_unknown_length:
        if max_length is None:
            return unknown_length
        else:
            return max_length
    elif max_length is None:
        return 1
    else:
        return max_length


cpdef list broadcast_pack(object inputs, list isscalar):
    maxlen = length_of_broadcast(inputs)
    cdef list nextinputs = []

    for x in inputs:
        if isinstance(x, Record):
            index = x.backend.nplike.full(maxlen, x.at, dtype=np.int64)
            nextinputs.append(RegularArray(x.array[index], maxlen, 1))
            isscalar.append(True)
        elif isinstance(x, Content):
            nextinputs.append(new_regulararray(x, (<Content>x).length_(), 1, None))
            isscalar.append(False)
        else:
            nextinputs.append(x)
            isscalar.append(True)

    return nextinputs


cpdef object broadcast_unpack(Content x, list isscalar):
    length = x.length_()
    cdef bint is_empty = length is not unknown_length and length == 0
    if all(isscalar):
        if is_empty:
            return x._getitem_nothing()._getitem_nothing()
        else:
            return x[0][0]
    else:
        if is_empty:
            return x._getitem_nothing()
        elif x._backend.known_data:
            return x._getitem_at(0)
        else:
            return x[0]


cdef str in_function(Options options):
    if options.function_name is None:
        return ""
    else:
        return " in " + options.function_name


cdef object ensure_common_length(list contents, Options options):
    cdef Content content = None, x
    length = unknown_length
    for x in contents:
        x_length = x.length_()
        if x_length is unknown_length:
            continue
        elif content is None:
            content, length = x, x_length
        elif x_length != length:
            raise ValueError(
                f"cannot broadcast {type(content).__name__} of length {length} with {type(x).__name__} of length {x_length}{in_function(options)}"
            )
    return length


cdef int offset_source_rank(Content list_content) except -1:
    if isinstance(list_content, ListOffsetArray):
        return 0
    elif isinstance(list_content, ListArray):
        return 1
    else:
        raise AssertionError


NO_PARAMETERS = Sentinel("NO_PARAMETERS", __name__)


class BroadcastParameterRule(enum.StrEnum):
    """Behaviour for parameter coalescence during broadcasting."""

    INTERSECT = "intersect"
    ONE_TO_ONE = "one_to_one"
    ALL_OR_NOTHING = "all_or_nothing"
    NONE = "none"


def parameters_of(obj: Any, default: Any = NO_PARAMETERS) -> JSONMapping | None:
    """
    Args:
        obj: #ak.contents.Content that holds parameters, or object
        default: value to return if obj is not an #ak.contents.Content

    Return the parameters of an object if it is a #ak.contents.Content;
    otherwise, return a default value.
    """
    if isinstance(obj, Content):
        return obj._parameters
    else:
        return default


def all_or_nothing_parameters_factory(
    parameters: Sequence[JSONMapping | None], n_outputs: int
) -> list[JSONMapping | None]:
    """
    Args:
        parameters: sequence of #ak.contents.Content or other objects
        n_outputs: required number of outputs

    Return a callable that creates an appropriately sized list of parameter objects.
    The parameter objects within this list are built using an "all or nothing rule":

    If the parameters of all the given contents are equal, then the first content's
    parameters are repeated, i.e. `[parameters, parameters, ...]`. Otherwise, a list
    of Nones is returned, i.e. `[None, None, ...]`.
    """
    input_parameters = [p for p in parameters if p is not NO_PARAMETERS]

    result = None
    if len(input_parameters) > 0:
        # All parameters must match this first layout's parameters
        first_parameters = input_parameters[0]
        # Ensure all parameters match, or set parameters to None
        for other_parameters in input_parameters[1:]:
            if not parameters_are_equal(first_parameters, other_parameters):
                break
        else:
            result = first_parameters

    # NB: we don't make unique copies here, so let's hope everyone
    # is well-behaved downstream!
    return [result] * n_outputs


def intersection_parameters_factory(
    parameters: Sequence[JSONMapping | None],
    n_outputs: int,
) -> list[JSONMapping | None]:
    """
    Args:
        parameters: sequence of #ak.contents.Content or other objects
        n_outputs: required number of outputs

    Return a callable that creates an appropriately sized list of parameter objects.
    The parameter objects within this list are built using an "intersection rule":

    The intersection of `content._parameters.items()` for each content is computed.
    If any parameter dictionaries are None, then a list of Nones is returned, i.e.
    `[None, None, ...]`; otherwise, the computed parameter dictionary is repeated,
    i.e. `[parameters, parameters, ...]`.
    """
    input_parameters = [p for p in parameters if p is not NO_PARAMETERS]

    intersected_parameters = None
    parameters_to_intersect = []
    # Build a list of set-like dict.items() views.
    # If we encounter None-parameters, then we stop early
    # as there can be no intersection.
    for params in input_parameters:
        if parameters_are_empty(params):
            break
        else:
            parameters_to_intersect.append(params)
    # Otherwise, build the intersected parameter dict
    else:
        if parameters_to_intersect:
            intersected_parameters = functools.reduce(
                parameters_intersect, parameters_to_intersect
            )
        else:
            intersected_parameters = None

    # NB: we don't make unique copies here, so let's hope everyone
    # is well-behaved downstream!
    return [intersected_parameters] * n_outputs


def one_to_one_parameters_factory(
    parameters: Sequence[JSONMapping | None],
    n_outputs: int,
) -> list[JSONMapping | None]:
    """
    Args:
        parameters: sequence of #ak.contents.Content or other objects
        n_outputs: required number of outputs

    Return a callable that creates an appropriately sized list of parameter objects.
    The parameter objects within this list are built using a "one-to-one rule":

    The requested number of outputs is compared against the length of the given
    `inputs`. If the two values match, then a list of parameter objects is returned,
    where each element of the returned list corresponds to the parameters of the
    content at the same position in the `inputs` sequence. If the length of the
    given contents does not match the requested list length, the intersection of the parameters
    is returned instead.
    """
    if n_outputs == len(parameters):
        return [p if p is not NO_PARAMETERS else None for p in parameters]
    else:
        return intersection_parameters_factory(parameters, n_outputs)


def none_parameters_factory(
    parameters: Sequence[JSONMapping | None],
    n_outputs: int,
) -> list[JSONMapping | None]:
    """
    Args:
        parameters: sequence of #ak.contents.Content or other objects
        n_outputs: required number of outputs

    Return a callable that creates an appropriately sized list of parameter objects.
    The parameter objects within this list are built using an "all or nothing rule":

    A list of Nones is returned, with a length corresponding to the requested number of
    outputs, i.e. `[None, None, ...]`.
    """

    return [None] * n_outputs


cpdef bint is_string_like(object obj) except -1:
    return isinstance(obj, Content) and (<Content>obj).is_string_like()


# Mapping from rule enum values to factory implementations
BROADCAST_RULE_TO_FACTORY_IMPL = {
    BroadcastParameterRule.INTERSECT: intersection_parameters_factory,
    BroadcastParameterRule.ALL_OR_NOTHING: all_or_nothing_parameters_factory,
    BroadcastParameterRule.ONE_TO_ONE: one_to_one_parameters_factory,
    BroadcastParameterRule.NONE: none_parameters_factory,
}


cdef object broadcast_regular_dim_size(list contents):
    # Find known size out of our contents
    cdef list sizes = [
        (<RegularArray>c)._size
        for c in contents
        if (<Content>c).flags & IS_REGULAR and not (<Content>c).is_string_like()
    ]
    # We should only be without known sizes if we didn't find any regular arrays with known lengths;
    # there is guaranteed to be at least one non-string list
    dim_size = unknown_length
    for size in sizes:
        # Any unknown lengths can't be compared
        if size is unknown_length:
            continue
        # Any zero-length column triggers zero broadcasting
        if size == 0:
            return size
        elif dim_size is unknown_length:
            dim_size = size
        else:
            dim_size = max(dim_size, size)
    return dim_size


cdef Content broadcast_to_offsets_avoiding_carry(Content list_content, Index offsets):
    nplike = list_content._backend.nplike
    cdef ListArray listarray
    cdef RegularArray regulararray

    # Without known data, we can't perform these optimisations
    if not list_content._backend.known_data:
        return list_content._broadcast_tooffsets64(offsets).content

    elif isinstance(list_content, ListOffsetArray):
        if same_index(offsets, (<ListOffsetArray>list_content)._offsets):
            next_length = nplike.index_as_shape_item(last_of(offsets))
            return first((<ListOffsetArray>list_content)._content, next_length)
        else:
            return list_content._broadcast_tooffsets64(offsets).content

    elif isinstance(list_content, ListArray):
        listarray = <ListArray>list_content
        # Is this list contiguous?
        if nplike.array_equal(
            listarray._starts._data[1:], listarray._stops._data[:-1]
        ):
            # Does this list match the offsets?
            if nplike.array_equal(
                offsets._data[:-1], listarray._starts._data
            ) and not (
                listarray._stops._data.shape[0] != 0
                and offsets[-1] != listarray._stops[-1]
            ):
                next_length = nplike.index_as_shape_item(offsets[-1])
                return first(listarray._content, next_length)
            else:
                return list_content._broadcast_tooffsets64(offsets).content
        else:
            return list_content._broadcast_tooffsets64(offsets).content

    elif isinstance(list_content, RegularArray):
        regulararray = <RegularArray>list_content
        my_offsets = regulararray._compact_offsets64(True)
        if same_index(offsets, my_offsets):
            return first(
                regulararray._content, regulararray._size * regulararray.length_()
            )
        else:
            return list_content._broadcast_tooffsets64(offsets).content

    else:
        raise AssertionError


cdef class Options:
    def __init__(
        self,
        allow_records,
        left_broadcast,
        right_broadcast,
        numpy_to_regular,
        regular_to_jagged,
        function_name,
        broadcast_parameters_rule,
        mapping=None,
    ):
        self.allow_records = allow_records
        self.left_broadcast = left_broadcast
        self.right_broadcast = right_broadcast
        self.numpy_to_regular = numpy_to_regular
        self.regular_to_jagged = regular_to_jagged
        self.function_name = function_name
        # Load the parameter broadcasting rule implementation
        try:
            self.parameters_factory = BROADCAST_RULE_TO_FACTORY_IMPL[
                broadcast_parameters_rule
            ]
        except KeyError:
            raise ValueError(
                f"`broadcast_parameters_rule` should be one of {[str(x) for x in BroadcastParameterRule]}, "
                f"but this routine received `{broadcast_parameters_rule}`"
            ) from None
        if mapping is None:
            mapping = {
                "allow_records": allow_records,
                "left_broadcast": left_broadcast,
                "right_broadcast": right_broadcast,
                "numpy_to_regular": numpy_to_regular,
                "regular_to_jagged": regular_to_jagged,
                "function_name": function_name,
                "broadcast_parameters_rule": broadcast_parameters_rule,
            }
        self.mapping = mapping

    cdef int read(self) except -1:
        """Python actions get the mapping and can change it."""
        mapping = self.mapping
        self.allow_records = mapping.get("allow_records", self.allow_records)
        self.left_broadcast = mapping.get("left_broadcast", self.left_broadcast)
        self.right_broadcast = mapping.get("right_broadcast", self.right_broadcast)
        self.numpy_to_regular = mapping.get("numpy_to_regular", self.numpy_to_regular)
        self.regular_to_jagged = mapping.get(
            "regular_to_jagged", self.regular_to_jagged
        )
        return 0


@cython.freelist(8)
cdef class Step:
    def __call__(self):
        return broadcast_any(self)

    # Python does not copy functions either
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


cdef class Action:
    cdef tuple run(self, Step step):
        raise NotImplementedError


def apply_step(
    backend: Backend,
    inputs: Sequence,
    action,
    depth: int,
    depth_context,
    lateral_context,
    options: dict,
):
    return apply_action(
        backend,
        list(inputs),
        action,
        depth,
        depth_context,
        lateral_context,
        # `ak.transform` has options of its own, too
        Options(
            options["allow_records"],
            options["left_broadcast"],
            options["right_broadcast"],
            options["numpy_to_regular"],
            options["regular_to_jagged"],
            options["function_name"],
            options["broadcast_parameters_rule"],
            options,
        ),
    )


cdef tuple descend(Step step, list inputs, int depth):
    """Apply the action to the contents of the inputs of this step."""
    return apply_action(
        step.backend,
        inputs,
        step.action,
        depth,
        copy_context(step.depth_context),
        step.lateral_context,
        step.options,
    )


cdef tuple apply_action(
    Backend backend,
    list inputs,
    object action,
    int depth,
    object depth_context,
    object lateral_context,
    Options options,
):
    cdef int flags = 0
    cdef Content content
    # This happens when descending anyway, but setting the option does it before action.
    if options.numpy_to_regular:
        inputs = numpy_to_regular(inputs)

    # Rare that any function would want this, but some do.
    if options.regular_to_jagged:
        inputs = [
            x.to_ListOffsetArray64(False) if isinstance(x, RegularArray) else x
            for x in inputs
        ]

    cdef list contents = [x for x in inputs if isinstance(x, Content)]
    for content in contents:
        flags |= content.flags

    # Handle implicit right-broadcasting (NumPy-like broadcasting).
    cdef list nextinputs = None
    if options.right_broadcast and flags & IS_LIST:
        nextinputs = right_broadcast(
            inputs, contents, depth, depth_context, lateral_context
        )
        # Did a broadcast take place?
        if nextinputs is not None:
            return apply_action(
                backend,
                nextinputs,
                action,
                depth,
                depth_context,
                lateral_context,
                options,
            )

    cdef Step step = Step.__new__(Step)
    step.backend = backend
    step.inputs = inputs
    step.contents = contents
    # Now all lengths must agree
    step.length = ensure_common_length(contents, options)
    step.action = action
    step.depth = depth
    step.depth_context = depth_context
    step.lateral_context = lateral_context
    step.options = options

    if isinstance(action, Action):
        result = (<Action>action).run(step)
    else:
        result = action(
            inputs,
            depth=depth,
            depth_context=depth_context,
            lateral_context=lateral_context,
            continuation=step,
            backend=backend,
            options=options.mapping,
        )

    if result is None:
        return broadcast_any(step)

    if not isinstance(result, tuple):
        raise AssertionError(result)
    for x in result:
        if not isinstance(x, Content):
            raise AssertionError(result)
    for content in result:
        if content._backend is not backend:
            raise ValueError(
                "broadcasting action returned layouts with different backends: ",
                ", ".join([content.backend.name for content in result]),
            )
    # it can be a subclass, such as a namedtuple
    return tuple(result)


cdef list numpy_to_regular(list inputs):
    cdef Content x
    for content in inputs:
        if isinstance(content, Content):
            x = <Content>content
            if x.flags & IS_NUMPY and x._mergeable_ndim() != 1:
                # (`x` is typed, and so it would be in this list comprehension)
                return [
                    y.to_RegularArray() if isinstance(y, NumpyArray) else y
                    for y in inputs
                ]
    return inputs


cdef list right_broadcast(
    list inputs,
    list contents,
    int depth,
    object depth_context,
    object lateral_context,
):
    """The inputs with new dimensions that make their depths equal, or None if they are."""
    cdef Content content
    cdef Py_ssize_t content_depth, max_depth = 0
    cdef bint equal = True
    for content in contents:
        if not content.purelist_isregular_():
            return None
    for i, content in enumerate(contents):
        content_depth = content.purelist_depth_()
        if content_depth == -1:
            return None
        if i > 0 and content_depth != max_depth:
            equal = False
        max_depth = max(max_depth, content_depth)
    if equal:
        return None

    cdef list nextinputs = []
    named_axes_with_ndims = depth_context[NAMED_AXIS_KEY]
    seen_named_axes = lateral_context[NAMED_AXIS_KEY]
    for i, ((named_axis, ndim), o) in enumerate(
        zip(named_axes_with_ndims, inputs, strict=True)
    ):
        if isinstance(o, Content):
            # rightbroadcast
            for _ in range((<Content>o).purelist_depth_(), max_depth):
                o = new_regulararray(o, 1, (<Content>o).length_(), None)
                # track new dimensions for named axis
                # rightbroadcasting adds a new first(!) dimension at depth
                seen_named_axis, _seen_ndim = seen_named_axes[i]
                named_axis = _add_named_axis(named_axis, depth, ndim)
                named_axes_with_ndims[i] = (
                    _unify_named_axis(named_axis, seen_named_axis),
                    ndim + 1 if ndim is not None else ndim,
                )
                # mirror into the lateral context (independent storage
                # now; this used to rely on the two contexts sharing it)
                seen_named_axes[i] = named_axes_with_ndims[i]
        nextinputs.append(o)
    return nextinputs


cdef int add_dimension(Step step, Py_ssize_t i, int axis) except -1:
    """Track a new dimension of one of the inputs for its named axes."""
    named_axes = step.depth_context[NAMED_AXIS_KEY]
    named_axis, ndim = named_axes[i]
    named_axes[i] = (
        _add_named_axis(named_axis, axis, ndim),
        ndim + 1 if ndim is not None else ndim,
    )
    # mirror into the lateral context (independent storage)
    step.lateral_context[NAMED_AXIS_KEY][i] = named_axes[i]
    return 0


# This is one big switch statement.
cdef tuple broadcast_any(Step step):
    cdef int flags = 0, all_flags = ~0
    cdef bint any_nd_numpy = False, any_list = False, any_indexed = False
    cdef bint only_unmasked = True
    cdef Content x
    if not isinstance(step.action, Action):
        step.options.read()
    for x in step.contents:
        flags |= x.flags
        if x.flags & IS_NUMPY:
            any_nd_numpy = any_nd_numpy or x._mergeable_ndim() != 1
        elif x.flags & IS_LIST:
            any_list = any_list or not x.is_string_like()
        elif x.flags & IS_OPTION:
            only_unmasked = only_unmasked and x.flags & IS_UNMASKED
        elif x.flags & IS_INDEXED:
            any_indexed = True

    # Any EmptyArrays?
    if flags & IS_UNKNOWN:
        return broadcast_any_unknown(step)

    # Any NumpyArrays with ndim != 1?
    elif any_nd_numpy:
        return broadcast_any_nd_numpy(step)

    # Any IndexedArrays?
    elif any_indexed:
        return broadcast_any_indexed(step)

    # Any UnionArrays?
    elif flags & IS_UNION:
        return broadcast_any_union(step)

    # Any option-types?
    elif flags & IS_OPTION:
        if only_unmasked:
            return broadcast_any_option_all_UnmaskedArray(step)
        elif step.options.function_name == "ak.where":
            return broadcast_any_option_akwhere(step)
        else:
            return broadcast_any_option(step)

    # Any non-string list-types?
    elif any_list:
        return broadcast_any_list(step)

    # Any RecordArrays?
    elif flags & IS_RECORD:
        return broadcast_any_record(step)

    else:
        raise ValueError(
            "cannot broadcast: {}{}".format(
                ", ".join([repr(type(y)) for y in step.inputs]),
                in_function(step.options),
            )
        )


cdef tuple broadcast_any_record(Step step):
    cdef Options options = step.options
    cdef Content x
    cdef list contents = step.contents
    if not options.allow_records:
        raise ValueError(f"cannot broadcast records{in_function(options)}")

    cdef RecordArray first_record = None
    frozen_record_fields = None
    cdef list nextparameters = []

    for x in contents:
        if x.flags & IS_RECORD:
            nextparameters.append(x._parameters)
            if first_record is None:
                first_record = <RecordArray>x

            # Ensure all records are tuples, or all records are records
            if x.is_tuple_() != first_record.is_tuple_():
                raise TypeError(
                    f"cannot broadcast a tuple against a record{in_function(options)}"
                )

            # Check fields match for records
            if not x.is_tuple_() and x is not first_record:
                if frozen_record_fields is None:
                    frozen_record_fields = frozenset(first_record.fields_())
                if frozen_record_fields != frozenset(x.fields_()):
                    raise ValueError(
                        "cannot broadcast records because fields don't "
                        "match{}:\n    {}\n    {}".format(
                            in_function(options),
                            ", ".join(sorted(first_record.fields)),
                            ", ".join(sorted(x.fields)),
                        )
                    )
        else:
            nextparameters.append(NO_PARAMETERS)

    numoutputs = None
    cdef list outcontents = []
    for field in first_record.fields_():
        outcontent = descend(
            step,
            [
                y.content(field) if isinstance(y, RecordArray) else y
                for y in step.inputs
            ],
            step.depth,
        )
        outcontents.append(outcontent)
        if numoutputs is None:
            numoutputs = len(outcontent)
        else:
            assert numoutputs == len(outcontent)

    # With zero fields the loop above never runs, so no recursion tells us
    # the output count; default to a single RecordArray.
    if numoutputs is None:
        numoutputs = 1

    parameters = options.parameters_factory(nextparameters, numoutputs)

    return tuple(
        [
            RecordArray(
                [y[i] for y in outcontents],
                # Explicitly set fields to None if this is a tuple
                None if first_record.is_tuple_() else first_record.fields_(),
                step.length,
                parameters=p,
                # records without fields have no contents to take it from
                backend=step.backend,
            )
            for i, p in enumerate(parameters)
        ]
    )


cdef tuple broadcast_any_list(Step step):
    cdef Content x
    # Under the category of "is_list", we have both strings and non-strings
    # The strings should behave like non-lists within these routines.

    # Are the non-string list types exclusively regular?
    for x in step.contents:
        if x.flags & IS_LIST and not x.flags & IS_REGULAR and not x.is_string_like():
            return broadcast_any_list_offsets(step)
    return broadcast_any_list_regular(step)


cdef tuple broadcast_any_list_regular(Step step):
    nplike = step.backend.nplike
    cdef Options options = step.options
    cdef list inputs = step.inputs
    cdef Content x
    length = step.length

    # Compute the expected dim size
    dim_size = broadcast_regular_dim_size(step.contents)
    cdef bint dimsize_maybe_broadcastable = dim_size is unknown_length or dim_size > 1
    cdef bint dimsize_is_zero = dim_size is not unknown_length and dim_size == 0

    # Build a broadcast index for size=1 contents, if there are any
    size_one_carry_index = None
    if dimsize_maybe_broadcastable:
        for x in step.contents:
            if (
                # Strings don't count as lists in this context
                not x.is_string_like()
                # Is this layout known to be size==1?
                and x.flags & IS_REGULAR
                and (<RegularArray>x)._size is not unknown_length
                and (<RegularArray>x)._size == 1
            ) or (
                # Will this non-list be left-broadcast?
                options.left_broadcast and not x.flags & IS_LIST
            ):
                # For any (N, 1) array or non-list, we know we'll broadcast to (N, M) where M is maxsize
                size_one_carry_index = Index64(
                    nplike.repeat(
                        nplike.arange(
                            nplike.shape_item_as_index(length),
                            dtype=np.int64,
                        ),
                        nplike.shape_item_as_index(dim_size),
                    ),
                    nplike=nplike,
                )
                break

    # W.r.t broadcasting against other lists, we have three possibilities
    # a. any (exactly) size-0 content broadcasts all other regular dimensions to 0
    # b. any (exactly) size-1 content broadcasts to the `size_one_carry_index``
    # c. otherwise, the list size should equal the dimension; recurse into the content as-is

    # Non-lists are left-broadcast to the dimension size, as in the general case below.
    # Strings are appended as-is.
    cdef list nextinputs = [], nextparameters = []
    for i, y in enumerate(inputs):
        if isinstance(y, RegularArray) and not (<Content>y).is_string_like():
            x = <Content>y
            size = (<RegularArray>x)._size
            # If dimsize is known to be exactly zero, all contents are zero length
            if dimsize_is_zero:
                nextinputs.append((<RegularArray>x)._content[:0])
            # If we have a known size=1 content, then broadcast it to the dimension size
            elif (
                dimsize_maybe_broadcastable and size is not unknown_length and size == 1
            ):
                nextinputs.append(
                    first((<RegularArray>x)._content, x.length_() * size)._carry(
                        size_one_carry_index, allow_lazy=False
                    )
                )
                # rightbroadcasting adds a new first(!) dimension as depth
                add_dimension(step, i, step.depth)
            # Any unknown values or sizes are assumed to be correct as-is
            elif (
                dim_size is unknown_length
                or size is unknown_length
                or size == dim_size
            ):
                nextinputs.append(
                    first((<RegularArray>x)._content, x.length_() * size)
                )
            else:
                raise ValueError(
                    "cannot broadcast RegularArray of size "
                    f"{size} with RegularArray of size {dim_size}{in_function(options)}"
                )
            nextparameters.append(x._parameters)
        # Handle implicit left-broadcasting (non-NumPy-like broadcasting).
        elif (
            options.left_broadcast
            and isinstance(y, Content)
            and not (<Content>y).flags & IS_LIST
        ):
            if dimsize_is_zero:
                nextinputs.append(y[:0])
            elif dimsize_maybe_broadcastable:
                nextinputs.append(y._carry(size_one_carry_index, allow_lazy=False))
            else:
                nextinputs.append(y)
            nextparameters.append(NO_PARAMETERS)
            # leftbroadcasting adds a new last dimension at depth + 1
            add_dimension(step, i, step.depth + 1)
        else:
            nextinputs.append(y)
            nextparameters.append(NO_PARAMETERS)

    cdef tuple outcontent = descend(step, nextinputs, step.depth + 1)
    parameters = options.parameters_factory(nextparameters, len(outcontent))

    return tuple(
        [
            new_regulararray(<Content>y, dim_size, length, p)
            for y, p in zip(outcontent, parameters, strict=True)
        ]
    )


# General list-handling case: the offsets of each list may be different.
cdef tuple broadcast_any_list_offsets(Step step):
    cdef Options options = step.options
    cdef Content x, offsets_content = None

    # Find the offsets to broadcast to, taking the "best" list
    for x in step.contents:
        if (
            x.flags & IS_LIST
            and not x.flags & IS_REGULAR
            and not x.is_string_like()
            and (
                offsets_content is None
                or offset_source_rank(x) < offset_source_rank(offsets_content)
            )
        ):
            offsets_content = x

    # Build the offsets of the lowest-ranking source
    cdef Index offsets
    if isinstance(offsets_content, ListOffsetArray):
        offsets = (<ListOffsetArray>offsets_content).compact_offsets(True)
    else:
        offsets = offsets_content._compact_offsets64(True)

    cdef list nextinputs = [], nextparameters = []
    for i, y in enumerate(step.inputs):
        if not isinstance(y, Content):
            nextinputs.append(y)
            nextparameters.append(NO_PARAMETERS)
            continue
        x = <Content>y
        if x.flags & IS_LIST and not x.is_string_like():
            nextinputs.append(broadcast_to_offsets_avoiding_carry(x, offsets))
            nextparameters.append(x._parameters)
        # Handle implicit left-broadcasting (non-NumPy-like broadcasting).
        elif options.left_broadcast:
            nextinputs.append(
                new_regulararray(x, 1, x.length_(), None)
                ._broadcast_tooffsets64(offsets)
                .content
            )
            nextparameters.append(NO_PARAMETERS)
            # leftbroadcasting adds a new last dimension at depth + 1
            add_dimension(step, i, step.depth + 1)
        else:
            nextinputs.append(x)
            nextparameters.append(NO_PARAMETERS)

    cdef tuple outcontent = descend(step, nextinputs, step.depth + 1)
    parameters = options.parameters_factory(nextparameters, len(outcontent))

    return tuple(
        [
            new_listoffsetarray(offsets, <Content>y, p)
            for y, p in zip(outcontent, parameters, strict=True)
        ]
    )


cdef tuple broadcast_any_option_all_UnmaskedArray(Step step):
    cdef list nextinputs = [], nextparameters = []
    for x in step.inputs:
        if isinstance(x, UnmaskedArray):
            nextinputs.append(x.content)
            nextparameters.append(x._parameters)
        elif isinstance(x, Content):
            nextinputs.append(x)
            nextparameters.append(x._parameters)
        else:
            nextinputs.append(x)
            nextparameters.append(NO_PARAMETERS)

    outcontent = descend(step, nextinputs, step.depth)
    parameters = step.options.parameters_factory(nextparameters, len(outcontent))

    return tuple(
        [
            UnmaskedArray(x, parameters=p)
            for x, p in zip(outcontent, parameters, strict=True)
        ]
    )


cdef tuple broadcast_any_option(Step step):
    nplike = step.backend.nplike
    mask = None
    for x in step.contents:
        if x.is_option:
            m = x.mask_as_bool(valid_when=False)
            if mask is None:
                mask = m
            else:
                mask = nplike.logical_or(mask, m, maybe_out=mask)

    nextmask = Index8(mask.view(np.int8))
    # `mask` folds in every option input's own missing entries, so each input's projection
    # under it is a gather at the positions where the mask is clear. One `nonzero` finds those
    # positions; every input is then an integer take and the rebuilt option index an integer
    # scatter. That replaces three kernel dispatches per input (mask overlay, null count,
    # next carry) and boolean-mask gathers that cost O(length) per input rather than O(valid).
    valid_positions = nplike.nonzero(nplike.logical_not(mask))[0]
    valid_count = nplike.shape_item_as_index(valid_positions.shape[0])
    index = nplike.full(mask.shape[0], np.int64(-1), dtype=np.int64)
    index[valid_positions] = nplike.arange(valid_count, dtype=np.int64)
    index = Index64(index)
    valid_positions = Index64(valid_positions)

    cdef list nextinputs = [], nextparameters = []
    for x in step.inputs:
        if isinstance(x, IndexedOptionArray):
            carry = Index64(x.index.raw(nplike)[valid_positions.data])
            nextinputs.append(x.content._carry(carry, True))
            nextparameters.append(x._parameters)
        elif isinstance(x, Content) and x.is_option:
            nextinputs.append(x.project(nextmask))
            nextparameters.append(x._parameters)
        elif isinstance(x, Content):
            nextinputs.append(x._carry(valid_positions, True))
            nextparameters.append(x._parameters)
        else:
            nextinputs.append(x)
            nextparameters.append(NO_PARAMETERS)

    outcontent = descend(step, nextinputs, step.depth)
    parameters = step.options.parameters_factory(nextparameters, len(outcontent))

    return tuple(
        [
            IndexedOptionArray.simplified(index, x, parameters=p)
            for x, p in zip(outcontent, parameters, strict=True)
        ]
    )


cdef class LogicalOr(Action):
    cdef tuple run(self, Step step):
        # Return None when condition is None or selected element is None
        m1, m2 = step.inputs
        if isinstance(m1, NumpyArray) and isinstance(m2, NumpyArray):
            return (
                NumpyArray(step.backend.nplike.logical_or(m1.data, m2.data)),
            )
        return None


cdef class ApplyMask(Action):
    cdef tuple run(self, Step step):
        for x in step.inputs:
            if not (
                x.is_leaf or (x.branch_depth == (False, 1) and is_string_like(x))
            ):
                return None
        content, mask = step.inputs
        if hasattr(mask, "content"):
            mask_as_idx = Index8(mask.content.data)
        else:
            mask_as_idx = Index8(mask.data)
        return (ByteMaskedArray(mask_as_idx, content, valid_when=False),)


cdef tuple broadcast_any_option_akwhere(Step step):
    """
    ak_where is a bit like the ternary operator. Due to asymmetries in the three
    inputs (their roles are distinct), special handling is required for option-types.
    """
    nplike = step.backend.nplike
    cdef list unmasked = []  # Contents of inputs-as-ByteMaskedArrays or non-Content-type
    cdef list masks = []
    # Here we choose the convention that elements are masked when mask==1
    # And byte masks (not bits) so we can pass them as (x,y) to ak_where's action()
    for xyc in step.inputs:  # from ak_where, inputs are (x, y, condition)
        if not isinstance(xyc, Content):
            unmasked.append(xyc)
            masks.append(
                NumpyArray(nplike.zeros(step.inputs[2].length, dtype=np.int8))
            )
        elif not xyc.is_option:
            unmasked.append(xyc)
            masks.append(NumpyArray(nplike.zeros(xyc.length, dtype=np.int8)))
        elif xyc.is_indexed:
            # Indexed arrays have no array elements where None, which is a problem for us.
            # We don't care what the element's value is when masked. Just that there *is* a value.
            if xyc.content.is_unknown:
                # Unknown arrays cannot use to_ByteMaskedArray.
                # Create a stand-in array of similar shape and any dtype (we use bool here)
                unmasked.append(NumpyArray(nplike.zeros(xyc.length, dtype=np.bool_)))
                masks.append(NumpyArray(nplike.ones(xyc.length, dtype=np.int8)))
            else:
                xyc_as_masked = xyc.to_ByteMaskedArray(valid_when=False)
                unmasked.append(xyc_as_masked.content)
                masks.append(NumpyArray(xyc_as_masked.mask.data))
        elif not isinstance(xyc.form, ByteMaskedForm) or xyc.form.valid_when:
            # Must make existing mask conform to our convention
            xyc_as_bytemasked = xyc.to_ByteMaskedArray(valid_when=False)
            unmasked.append(xyc_as_bytemasked.content)
            masks.append(NumpyArray(xyc_as_bytemasked.mask.data))
        else:
            unmasked.append(xyc.content)
            masks.append(NumpyArray(xyc.mask.data))

    # (1) Apply ak_where action to unmasked inputs
    outcontent = descend(step, unmasked, step.depth)
    assert len(outcontent) == 1
    xy_unmasked = outcontent[0]

    # (2) Now apply ak_where action to unmasked condition and mask arrays for x and y
    which_mask = [
        masks[0],  # Now x is the x-mask
        masks[1],  # y-mask
        unmasked[2],  # But same condition as previous
    ]
    outmasks = descend(step, which_mask, step.depth)
    assert len(outmasks) == 1
    xy_mask = outmasks[0]

    simple_options = Options(
        allow_records=True,
        left_broadcast=True,
        right_broadcast=True,
        numpy_to_regular=True,
        regular_to_jagged=False,
        function_name=None,
        broadcast_parameters_rule=BroadcastParameterRule.INTERSECT,
    )

    # (3) Since condition may be tree-like, use apply_step to OR condition and result masks
    cond_mask = masks[2]
    # Build fresh contexts sized to these two inputs: the outer contexts have
    # one entry per original input (x, y, cond), but the named-axis bookkeeping
    # zips contexts against inputs, so a 3-entry context here would mismatch.
    or_depth_context, or_lateral_context = NamedAxesWithDims.prepare_contexts(
        [xy_mask, cond_mask]
    )
    mask = apply_action(
        step.backend,
        [xy_mask, cond_mask],
        LogicalOr(),
        0,
        or_depth_context,
        or_lateral_context,
        simple_options,
    )[0]

    # (4) Apply mask to unmasked selection results, recursively
    # fresh contexts sized to these two inputs (as above)
    mask_depth_context, mask_lateral_context = NamedAxesWithDims.prepare_contexts(
        [xy_unmasked, mask]
    )
    return apply_action(
        step.backend,
        [xy_unmasked, mask],
        ApplyMask(),
        0,
        mask_depth_context,
        mask_lateral_context,
        simple_options,
    )


cdef tuple broadcast_any_union(Step step):
    nplike = step.backend.nplike
    cdef list nextparameters = [
        x._parameters if isinstance(x, UnionArray) else NO_PARAMETERS
        for x in step.inputs
    ]

    union_tags, union_num_contents, length = [], [], unknown_length
    for x in step.contents:
        if x.is_union:
            tags = x.tags.raw(nplike)
            union_tags.append(tags)
            union_num_contents.append(len(x.contents))

            if length is unknown_length:
                length = tags.shape[0]
            elif tags.shape[0] is unknown_length:
                continue
            elif length != tags.shape[0]:
                raise ValueError(
                    f"cannot broadcast UnionArray of length {length} "
                    f"with UnionArray of length {tags.shape[0]}{in_function(step.options)}"
                )

    tags = nplike.empty(length, dtype=np.int8)
    index = nplike.empty(length, dtype=np.int64)

    # Stack all union tags
    combos = nplike.stack(union_tags, axis=-1)

    # Build array of indices (c1, c2, c3, ..., cn) of contents in
    # (union 1, union 2, union 3, ..., union n)
    all_combos = list(itertools.product(*[range(x) for x in union_num_contents]))

    numoutputs = None
    cdef list outcontents = []

    for tag, j_contents in enumerate(all_combos):
        combo = nplike.asarray(j_contents, dtype=np.int64)
        mask = nplike.all(combos == combo, axis=-1)
        tags[mask] = tag
        index[mask] = nplike.arange(nplike.count_nonzero(mask), dtype=np.int64)
        nextinputs = []
        it_j_contents = iter(j_contents)
        for x in step.inputs:
            if isinstance(x, UnionArray):
                nextinputs.append(x[mask].project(next(it_j_contents)))
            elif isinstance(x, Content):
                nextinputs.append(x[mask])
            else:
                nextinputs.append(x)
        outcontent = descend(step, nextinputs, step.depth)
        outcontents.append(outcontent)
        if numoutputs is None:
            numoutputs = len(outcontent)
        else:
            assert numoutputs == len(outcontent)

    assert numoutputs is not None

    parameters = step.options.parameters_factory(nextparameters, numoutputs)

    return tuple(
        [
            UnionArray.simplified(
                Index8(tags),
                Index64(index),
                [x[i] for x in outcontents],
                parameters=p,
            )
            for i, p in enumerate(parameters)
        ]
    )


cdef tuple broadcast_any_indexed(Step step):
    # The `apply` function may exit at the level of a `RecordArray`. We can avoid projection
    # of the record array in such cases, in favour of a deferred carry. This can be done by
    # "pushing" the `IndexedArray` _into_ the record (i.e., wrapping each `content`).
    nextinputs = [
        x._push_inside_record_or_project()
        if isinstance(x, Content) and x.is_indexed and not x.is_option
        else x
        for x in step.inputs
    ]
    return descend(step, nextinputs, step.depth)


cdef tuple broadcast_any_nd_numpy(Step step):
    nextinputs = [
        x.to_RegularArray() if isinstance(x, NumpyArray) else x for x in step.inputs
    ]
    return descend(step, nextinputs, step.depth)


cdef tuple broadcast_any_unknown(Step step):
    nextinputs = [
        x.to_NumpyArray(np.float64, step.backend)
        if isinstance(x, Content) and x.is_unknown
        else x
        for x in step.inputs
    ]
    return descend(step, nextinputs, step.depth)


cpdef tuple broadcast_and_apply(
    object inputs,
    object action,
    object depth_context=None,
    object lateral_context=None,
    bint allow_records=True,
    bint left_broadcast=True,
    bint right_broadcast=True,
    bint numpy_to_regular=False,
    bint regular_to_jagged=False,
    object function_name=None,
    object broadcast_parameters_rule=BroadcastParameterRule.INTERSECT,
):
    # Expect arrays to already have common backend
    backend = backend_of(*inputs, coerce_to_common=False)
    cdef list isscalar = []
    out = apply_action(
        backend,
        broadcast_pack(inputs, isscalar),
        action,
        0,
        depth_context,
        lateral_context,
        Options(
            allow_records,
            left_broadcast,
            right_broadcast,
            numpy_to_regular,
            regular_to_jagged,
            function_name,
            broadcast_parameters_rule,
        ),
    )
    return tuple([broadcast_unpack(x, isscalar) for x in out])
