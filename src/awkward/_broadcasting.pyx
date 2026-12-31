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
    check_nesting_again,
    contents_to_visit,
)
from awkward.contents.bytemaskedarray cimport ByteMaskedArray
from awkward.contents.content cimport Content, copy_context, first
from awkward.contents.emptyarray cimport EmptyArray
from awkward.contents.indexedarray cimport IndexedArray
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
from awkward._nplikes.shape import unknown_length
from awkward._parameters import (
    parameters_are_empty,
    parameters_are_equal,
    parameters_intersect,
)
from awkward._typing import Any, JSONMapping, TypedDict
from awkward._util import UNSET, Sentinel
from awkward.forms import ByteMaskedForm
from awkward.record import Record

np = NumpyMetadata.instance()
numpy = Numpy.instance()


class BroadcastOptions(TypedDict):
    allow_records: bool
    left_broadcast: bool
    right_broadcast: bool
    numpy_to_regular: bool
    regular_to_jagged: bool
    function_name: str | None
    broadcast_parameters_rule: BroadcastParameterRule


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
    if all(isscalar):
        if x.length_() is not unknown_length and x.length_() == 0:
            return x._getitem_nothing()._getitem_nothing()
        else:
            return x[0][0]
    else:
        if x.length_() is not unknown_length and x.length_() == 0:
            return x._getitem_nothing()
        else:
            return x._getitem_at(0)


cdef str in_function(dict options):
    if options["function_name"] is None:
        return ""
    else:
        return " in " + options["function_name"]


cdef object ensure_common_length(list inputs, dict options):
    cdef Content content = None, other_content
    it = iter(inputs)
    length = unknown_length
    for content in it:
        if content.length_() is not unknown_length:
            length = content.length_()
            break

    for other_content in it:
        other_length = other_content.length_()
        if other_length is unknown_length:
            continue
        if other_length != length:
            raise ValueError(
                f"cannot broadcast {type(content).__name__} of length {length} with {type(other_content).__name__} of length {other_length}{in_function(options)}"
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
    cdef Content c
    cdef RegularArray x
    it_non_string_regular_contents = iter(
        [c for c in contents if c.flags & IS_REGULAR and not c.is_string_like()]
    )
    for x in it_non_string_regular_contents:
        if x._size is not unknown_length:
            dim_size = x._size
            break
    else:
        # We should only be here if we didn't find any regular arrays with known lengths;
        # there is guaranteed to be at least one non-string list
        dim_size = unknown_length
    # Now we know that we have at least one layout with concrete size, let's check the remainder
    # dim_size=0 should win, though, so we require that dim_size != 0
    if dim_size is not unknown_length and dim_size > 0:
        for x in it_non_string_regular_contents:
            # Any unknown lengths can't be compared
            if x._size is unknown_length:
                continue
            # Any zero-length column triggers zero broadcasting
            if x._size == 0:
                return 0
            else:
                dim_size = max(dim_size, x._size)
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


cdef object _option_parameters(object parameters):
    """
    The parameters of an option-type node that takes the place of other nodes. It is
    not a string or categorical itself, even if they are.
    """
    if parameters is None or "__array__" not in parameters:
        return parameters
    else:
        return {k: v for k, v in parameters.items() if k != "__array__"}


cdef class Action:
    cdef tuple run(self, list inputs, list contents, Backend backend):
        raise NotImplementedError


cpdef tuple apply_step(
    Backend backend,
    list inputs,
    object action,
    int depth,
    object depth_context,
    object lateral_context,
    dict options,
):
    cdef Content x
    # This happens when descending anyway, but setting the option does it before action.
    if options["numpy_to_regular"] and any(
        [isinstance(o, NumpyArray) and o.data.ndim != 1 for o in inputs]
    ):
        inputs = [
            o.to_RegularArray() if isinstance(o, NumpyArray) else o for o in inputs
        ]

    # Rare that any function would want this, but some do.
    if options["regular_to_jagged"]:
        inputs = [
            o.to_ListOffsetArray64(False) if isinstance(o, RegularArray) else o
            for o in inputs
        ]

    cdef list contents = [o for o in inputs if isinstance(o, Content)]

    # Handle implicit right-broadcasting (NumPy-like broadcasting).
    cdef bint any_list = False, same_depth = True
    cdef Py_ssize_t max_depth = 0
    if options["right_broadcast"]:
        for x in contents:
            any_list = any_list or x.flags & IS_LIST
            same_depth = same_depth and x.purelist_depth_() == (<Content>contents[0]).purelist_depth_()
            max_depth = max(max_depth, x.purelist_depth_())

    # Does a broadcast take place?
    if any_list and not same_depth:
        if (
            max_depth > 0
            and all([x.purelist_isregular_() for x in contents])
            and all([x.purelist_depth_() != -1 for x in contents])
        ):
            nextinputs = []

            named_axes_with_ndims = depth_context[NAMED_AXIS_KEY]
            seen_named_axes = lateral_context[NAMED_AXIS_KEY]
            for i, ((named_axis, ndim), o) in enumerate(
                zip(named_axes_with_ndims, inputs, strict=True)
            ):
                if isinstance(o, Content):
                    # rightbroadcast
                    for _ in range(o.purelist_depth, max_depth):
                        o = RegularArray(o, 1, o.length)
                        # track new dimensions for named axis
                        # rightbroadcasting adds a new first(!) dimension at depth
                        seen_named_axis, _seen_ndim = seen_named_axes[i]
                        named_axis = _add_named_axis(named_axis, depth, ndim)
                        depth_context[NAMED_AXIS_KEY][i] = (
                            _unify_named_axis(named_axis, seen_named_axis),
                            ndim + 1 if ndim is not None else ndim,
                        )
                        # mirror into the lateral context (independent storage
                        # now; this used to rely on the two contexts sharing it)
                        lateral_context[NAMED_AXIS_KEY][i] = depth_context[
                            NAMED_AXIS_KEY
                        ][i]
                    nextinputs.append(o)
                else:
                    nextinputs.append(o)
            return apply_step(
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
    step.action = action
    step.depth = depth
    step.depth_context = depth_context
    step.lateral_context = lateral_context
    step.options = options

    # Now all lengths must agree
    step.length = ensure_common_length(contents, options)

    # Load the parameter broadcasting rule implementation
    rule = options["broadcast_parameters_rule"]
    try:
        step.parameters_factory = BROADCAST_RULE_TO_FACTORY_IMPL[rule]
    except KeyError:
        raise ValueError(
            f"`broadcast_parameters_rule` should be one of {[str(o) for o in BroadcastParameterRule]}, "
            f"but this routine received `{rule}`"
        ) from None

    if isinstance(action, Action):
        result = (<Action>action).run(inputs, contents, backend)
    else:
        result = action(
            inputs,
            depth=depth,
            depth_context=depth_context,
            lateral_context=lateral_context,
            continuation=step,
            backend=backend,
            options=options,
        )

    if isinstance(result, tuple) and all([isinstance(o, Content) for o in result]):
        if any([x._backend is not backend for x in result]):
            raise ValueError(
                "broadcasting action returned layouts with different backends: ",
                ", ".join([o.backend.name for o in result]),
            )
        # it can be a subclass, such as a namedtuple
        return tuple(result)
    elif result is None:
        return step.continuation()
    else:
        raise AssertionError(result)


@cython.final
@cython.freelist(8)
cdef class Step:
    """
    The variables of one call of `apply_step`, and what would be the functions inside of
    it: those would have to be created in every call, and would refer to each other, a
    reference cycle that keeps the arrays alive.

    This is the `continuation` that actions get.
    """

    cdef Backend backend
    cdef list inputs
    cdef list contents
    cdef object action
    cdef int depth
    cdef object depth_context
    cdef object lateral_context
    cdef dict options
    cdef object length
    cdef object parameters_factory

    # This whole class is one big switch statement.
    cdef tuple broadcast_any_record(self):
        cdef Content x
        if not self.options["allow_records"]:
            raise ValueError(f"cannot broadcast records{in_function(self.options)}")

        frozen_record_fields = UNSET
        cdef RecordArray first_record = [
            x for x in self.contents if x.flags & IS_RECORD
        ][0]
        nextparameters = []

        for x in self.contents:
            if x.flags & IS_RECORD:
                contents_to_visit(x)
                nextparameters.append(x._parameters)

                # Ensure all records are tuples, or all records are records
                if x.is_tuple_() != first_record.is_tuple_():
                    raise TypeError(
                        f"cannot broadcast a tuple against a record{in_function(self.options)}"
                    )

                # Check fields match for records
                if not x.is_tuple_():
                    if frozen_record_fields is UNSET:
                        frozen_record_fields = frozenset(x.fields_())
                    elif frozen_record_fields != frozenset(x.fields_()):
                        raise ValueError(
                            "cannot broadcast records because fields don't "
                            "match{}:\n    {}\n    {}".format(
                                in_function(self.options),
                                ", ".join(sorted(first_record.fields)),
                                ", ".join(sorted(x.fields)),
                            )
                        )
            else:
                nextparameters.append(NO_PARAMETERS)

        numoutputs = None
        outcontents = []
        for field in first_record.fields_():
            outcontents.append(
                apply_step(
                    self.backend,
                    [
                        o.content(field) if isinstance(o, RecordArray) else o
                        for o in self.inputs
                    ],
                    self.action,
                    self.depth,
                    copy_context(self.depth_context),
                    self.lateral_context,
                    self.options,
                )
            )
            if numoutputs is None:
                numoutputs = len(outcontents[-1])
            else:
                assert numoutputs == len(outcontents[-1])

        # With zero fields the loop above never runs, so no recursion tells us
        # the output count; default to a single RecordArray.
        if numoutputs is None:
            numoutputs = 1

        parameters = self.parameters_factory(nextparameters, numoutputs)

        return tuple(
            [
                RecordArray(
                    [o[i] for o in outcontents],
                    # Explicitly set fields to None if this is a tuple
                    None if first_record.is_tuple_() else first_record.fields_(),
                    self.length,
                    parameters=p,
                    # records without fields have no contents to take it from
                    backend=self.backend,
                )
                for i, p in enumerate(parameters)
            ]
        )

    cdef tuple broadcast_any_list(self):
        cdef Content x, offsets_content
        cdef RegularArray regular
        cdef Index offsets
        cdef bint dimsize_maybe_broadcastable, dimsize_is_zero, content_size_maybe_one
        cdef bint all_regular = True
        cdef dict options = self.options
        nplike = self.backend.nplike
        # Under the category of "is_list", we have both strings and non-strings
        # The strings should behave like non-lists within these routines.

        named_axes_with_ndims = self.depth_context[NAMED_AXIS_KEY]
        # Are the non-string list types exclusively regular?
        for x in self.contents:
            all_regular = all_regular and (
                x.flags & IS_REGULAR or (x.is_string_like() or not x.flags & IS_LIST)
            )
        if all_regular:
            # Compute the expected dim size
            dim_size = broadcast_regular_dim_size(self.contents)
            dimsize_maybe_broadcastable = dim_size is unknown_length or dim_size > 1
            dimsize_is_zero = dim_size is not unknown_length and dim_size == 0

            # Build a broadcast index for size=1 contents
            size_one_carry_index = None
            for x in self.contents:
                if (
                    (
                        # Strings don't count as lists in this context
                        not x.is_string_like()
                        # Is this layout known to be size==1?
                        and x.flags & IS_REGULAR
                        and (<RegularArray>x)._size is not unknown_length
                        and (<RegularArray>x)._size == 1
                    )
                    # Will this non-list be left-broadcast?
                    or (
                        options["left_broadcast"]
                        and (x.is_string_like() or not x.flags & IS_LIST)
                    )
                ) and (
                    # Does the computed dim_size support broadcasting
                    dimsize_maybe_broadcastable and size_one_carry_index is None
                ):
                    # For any (N, 1) array or non-list, we know we'll broadcast to (N, M) where M is maxsize
                    size_one_carry_index = Index64(
                        nplike.repeat(
                            nplike.arange(
                                nplike.shape_item_as_index(self.length),
                                dtype=np.int64,
                            ),
                            nplike.shape_item_as_index(dim_size),
                        ),
                        nplike=nplike,
                    )

            # W.r.t broadcasting against other lists, we have three possibilities
            # a. any (exactly) size-0 content broadcasts all other regular dimensions to 0
            # b. any (exactly) size-1 content broadcasts to the `size_one_carry_index``
            # c. otherwise, the list size should equal the dimension; recurse into the content as-is

            # Non-lists and strings are left-broadcast to the dimension size, as in the
            # general case below.
            nextinputs = []
            nextparameters = []
            for i, o in enumerate(self.inputs):
                if isinstance(o, RegularArray) and not is_string_like(o):
                    regular = <RegularArray>o
                    size = regular._size
                    content_size_maybe_one = size is not unknown_length and size == 1
                    # If dimsize is known to be exactly zero, all contents are zero length
                    if dimsize_is_zero:
                        nextinputs.append(regular._content[:0])
                        nextparameters.append(regular._parameters)
                    # If we have a known size=1 content, then broadcast it to the dimension size
                    elif dimsize_maybe_broadcastable and content_size_maybe_one:
                        nextinputs.append(
                            first(regular._content, regular.length_() * size)._carry(
                                size_one_carry_index, allow_lazy=False
                            )
                        )
                        nextparameters.append(regular._parameters)
                        # track new dimensions for named axis
                        # rightbroadcasting adds a new first(!) dimension as depth
                        named_axis, ndim = named_axes_with_ndims[i]
                        self.depth_context[NAMED_AXIS_KEY][i] = (
                            _add_named_axis(named_axis, self.depth, ndim),
                            ndim + 1 if ndim is not None else ndim,
                        )
                        # mirror into the lateral context (independent storage)
                        self.lateral_context[NAMED_AXIS_KEY][i] = self.depth_context[
                            NAMED_AXIS_KEY
                        ][i]
                    # Any unknown values or sizes are assumed to be correct as-is
                    elif (
                        dim_size is unknown_length
                        or size is unknown_length
                        or size == dim_size
                    ):
                        nextinputs.append(
                            first(regular._content, regular.length_() * size)
                        )
                        nextparameters.append(regular._parameters)
                    else:
                        raise ValueError(
                            "cannot broadcast RegularArray of size "
                            f"{size} with RegularArray of size {dim_size}{in_function(options)}"
                        )
                # Handle implicit left-broadcasting (non-NumPy-like broadcasting).
                elif (
                    options["left_broadcast"]
                    and isinstance(o, Content)
                    and (is_string_like(o) or not (<Content>o).flags & IS_LIST)
                ):
                    if dimsize_is_zero:
                        nextinputs.append(o[:0])
                    elif dimsize_maybe_broadcastable:
                        nextinputs.append(
                            o._carry(size_one_carry_index, allow_lazy=False)
                        )
                    else:
                        nextinputs.append(o)
                    nextparameters.append(NO_PARAMETERS)
                    # track new dimensions for named axis
                    # leftbroadcasting adds a new last dimension at depth + 1
                    named_axis, ndim = named_axes_with_ndims[i]
                    self.depth_context[NAMED_AXIS_KEY][i] = (
                        _add_named_axis(named_axis, self.depth + 1, ndim),
                        ndim + 1 if ndim is not None else ndim,
                    )
                    # mirror into the lateral context (independent storage)
                    self.lateral_context[NAMED_AXIS_KEY][i] = self.depth_context[
                        NAMED_AXIS_KEY
                    ][i]
                else:
                    nextinputs.append(o)
                    nextparameters.append(NO_PARAMETERS)

            outcontent = apply_step(
                self.backend,
                nextinputs,
                self.action,
                self.depth + 1,
                copy_context(self.depth_context),
                self.lateral_context,
                options,
            )
            parameters = self.parameters_factory(nextparameters, len(outcontent))

            return tuple(
                [
                    new_regulararray(o, dim_size, self.length, p)
                    for o, p in zip(outcontent, parameters, strict=True)
                ]
            )
        # General list-handling case: the offsets of each list may be different.
        else:
            offsets_content = None

            # Find the offsets to broadcast to, taking the "best" list
            for x in self.contents:
                if (
                    x.flags & IS_LIST
                    and not x.flags & IS_REGULAR
                    and not x.is_string_like()
                    and (
                        offsets_content is None
                        or (
                            offset_source_rank(x) < offset_source_rank(offsets_content)
                        )
                    )
                ):
                    offsets_content = x

            # Build the offsets of the lowest-ranking source
            offsets = offsets_content._compact_offsets64(True)

            nextinputs = []
            nextparameters = []
            for i, o in enumerate(self.inputs):
                if (
                    isinstance(o, Content)
                    and (<Content>o).flags & IS_LIST
                    and not is_string_like(o)
                ):
                    next_content = broadcast_to_offsets_avoiding_carry(o, offsets)
                    nextinputs.append(next_content)
                    nextparameters.append((<Content>o)._parameters)
                # Handle implicit left-broadcasting (non-NumPy-like broadcasting).
                elif options["left_broadcast"] and isinstance(o, Content):
                    nextinputs.append(
                        new_regulararray(o, 1, (<Content>o).length_(), None)
                        ._broadcast_tooffsets64(offsets)
                        .content
                    )
                    nextparameters.append(NO_PARAMETERS)
                    # track new dimensions for named axis
                    # leftbroadcasting adds a new last dimension at depth + 1
                    named_axis, ndim = named_axes_with_ndims[i]
                    self.depth_context[NAMED_AXIS_KEY][i] = (
                        _add_named_axis(named_axis, self.depth + 1, ndim),
                        ndim + 1 if ndim is not None else ndim,
                    )
                    # mirror into the lateral context (independent storage)
                    self.lateral_context[NAMED_AXIS_KEY][i] = self.depth_context[
                        NAMED_AXIS_KEY
                    ][i]
                else:
                    nextinputs.append(o)
                    nextparameters.append(NO_PARAMETERS)

            outcontent = apply_step(
                self.backend,
                nextinputs,
                self.action,
                self.depth + 1,
                copy_context(self.depth_context),
                self.lateral_context,
                options,
            )
            parameters = self.parameters_factory(nextparameters, len(outcontent))

            return tuple(
                [
                    new_listoffsetarray(offsets, o, p)
                    for o, p in zip(outcontent, parameters, strict=True)
                ]
            )

    # `only` is the one input whose missing values count, or None for all of them
    cdef tuple broadcast_any_option_all_UnmaskedArray(self, Content only=None):
        nextinputs = []
        nextparameters = []
        for x in self.inputs:
            if isinstance(x, UnmaskedArray) and (only is None or x is only):
                nextinputs.append(x.content)
                nextparameters.append(x._parameters)
            elif isinstance(x, Content):
                nextinputs.append(x)
                nextparameters.append(x._parameters)
            else:
                nextinputs.append(x)
                nextparameters.append(NO_PARAMETERS)

        outcontent = apply_step(
            self.backend,
            nextinputs,
            self.action,
            self.depth,
            copy_context(self.depth_context),
            self.lateral_context,
            self.options,
        )
        parameters = self.parameters_factory(nextparameters, len(outcontent))

        return tuple(
            [
                UnmaskedArray.simplified(x, parameters=_option_parameters(p))
                for x, p in zip(outcontent, parameters, strict=True)
            ]
        )

    cdef tuple broadcast_any_option(self, Content only=None):
        nplike = self.backend.nplike
        mask = None
        for x in self.contents:
            if x.is_option and (only is None or x is only):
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

        nextinputs = []
        nextparameters = []
        for x in self.inputs:
            if isinstance(x, IndexedOptionArray) and (only is None or x is only):
                carry = Index64(x.index.raw(nplike)[valid_positions.data])
                nextinputs.append(x.content._carry(carry, True))
                nextparameters.append(x._parameters)
            elif (
                isinstance(x, Content)
                and x.is_option
                and (only is None or x is only)
            ):
                nextinputs.append(x.project(nextmask))
                nextparameters.append(x._parameters)
            elif isinstance(x, Content):
                nextinputs.append(x._carry(valid_positions, True))
                nextparameters.append(x._parameters)
            else:
                nextinputs.append(x)
                nextparameters.append(NO_PARAMETERS)

        outcontent = apply_step(
            self.backend,
            nextinputs,
            self.action,
            self.depth,
            copy_context(self.depth_context),
            self.lateral_context,
            self.options,
        )
        parameters = self.parameters_factory(nextparameters, len(outcontent))

        return tuple(
            [
                IndexedOptionArray.simplified(
                    index, x, parameters=_option_parameters(p)
                )
                for x, p in zip(outcontent, parameters, strict=True)
            ]
        )

    def broadcast_any_option_akwhere(self):
        """
        ak_where is a bit like the ternary operator. Due to asymmetries in the three
        inputs (their roles are distinct), special handling is required for option-types.
        """
        nplike = self.backend.nplike
        unmasked = []  # Contents of inputs-as-ByteMaskedArrays or non-Content-type
        masks = []
        # Here we choose the convention that elements are masked when mask==1
        # And byte masks (not bits) so we can pass them as (x,y) to ak_where's action()
        for xyc in self.inputs:  # from ak_where, inputs are (x, y, condition)
            if not isinstance(xyc, Content):
                unmasked.append(xyc)
                masks.append(
                    NumpyArray(nplike.zeros(self.inputs[2].length, dtype=np.int8))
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
                    unused_unmasked = NumpyArray(
                        nplike.zeros(xyc.length, dtype=np.bool_)
                    )
                    unmasked.append(unused_unmasked)
                    all_masked = NumpyArray(nplike.ones(xyc.length, dtype=np.int8))
                    masks.append(all_masked)
                else:
                    xyc_as_masked = xyc.to_ByteMaskedArray(valid_when=False)
                    unmasked.append(xyc_as_masked.content)
                    masks.append(NumpyArray(xyc_as_masked.mask.data))
            elif not isinstance(xyc.form, ByteMaskedForm) or xyc.form.valid_when:
                # Must make existing mask conform to our convention
                xyc_as_bytemasked = xyc.to_ByteMaskedArray(valid_when=False)
                unmasked.append(xyc_as_bytemasked.content[: xyc.length])
                masks.append(NumpyArray(xyc_as_bytemasked.mask.data))
            else:
                unmasked.append(xyc.content[: xyc.length])
                masks.append(NumpyArray(xyc.mask.data))

        # (1) Apply ak_where action to unmasked inputs
        outcontent = apply_step(
            self.backend,
            unmasked,
            self.action,
            self.depth,
            copy_context(self.depth_context),
            self.lateral_context,
            self.options,
        )
        assert len(outcontent) == 1
        xy_unmasked = outcontent[0]

        # (2) Now apply ak_where action to unmasked condition and mask arrays for x and y
        which_mask = [
            masks[0],  # Now x is the x-mask
            masks[1],  # y-mask
            unmasked[2],  # But same condition as previous
        ]
        outmasks = apply_step(
            self.backend,
            which_mask,
            self.action,
            self.depth,
            copy_context(self.depth_context),
            self.lateral_context,
            self.options,
        )
        assert len(outmasks) == 1
        xy_mask = outmasks[0]

        simple_options = BroadcastOptions(
            allow_records=True,
            left_broadcast=True,
            right_broadcast=True,
            numpy_to_regular=True,
            regular_to_jagged=False,
            function_name=None,
            broadcast_parameters_rule=BroadcastParameterRule.INTERSECT,
        )

        # (3) Since condition may be tree-like, use apply_step to OR condition and result masks
        def action_logical_or(inputs, backend, **kwargs):
            # Return None when condition is None or selected element is None
            m1, m2 = inputs
            if all([isinstance(x, NumpyArray) for x in inputs]):
                out = NumpyArray(backend.nplike.logical_or(m1.data, m2.data))
                return (out,)

        cond_mask = masks[2]
        # Build fresh contexts sized to these two inputs: the outer contexts have
        # one entry per original input (x, y, cond), but the named-axis bookkeeping
        # zips contexts against inputs, so a 3-entry context here would mismatch.
        or_depth_context, or_lateral_context = NamedAxesWithDims.prepare_contexts(
            [xy_mask, cond_mask]
        )
        mask = apply_step(
            self.backend,
            [xy_mask, cond_mask],
            action_logical_or,
            0,
            or_depth_context,
            or_lateral_context,
            simple_options,
        )[0]

        # (4) Apply mask to unmasked selection results, recursively
        def apply_mask_action(inputs, backend, **kwargs):
            content, mask = inputs
            if mask.is_numpy:
                out = ByteMaskedArray.simplified(
                    Index8(mask.data),
                    content,
                    valid_when=False,
                )
                return (out,)

        # fresh contexts sized to these two inputs (as above)
        mask_depth_context, mask_lateral_context = NamedAxesWithDims.prepare_contexts(
            [xy_unmasked, mask]
        )
        masked = apply_step(
            self.backend,
            [xy_unmasked, mask],
            apply_mask_action,
            0,
            mask_depth_context,
            mask_lateral_context,
            simple_options,
        )
        return masked

    cdef object list_lengths(self, Content x):
        """
        The lengths of the lists of an input, and 1 for its missing lists if they do not
        have a fixed size. None if they are broadcast to the lists of the other inputs.
        """
        nplike = self.backend.nplike
        lists = x.content if x.is_option else x
        if lists.is_numpy:
            lists = lists.to_RegularArray()

        if lists.is_regular:
            if lists.size is not unknown_length and lists.size == 1:
                return None
            size = nplike.shape_item_as_index(lists.size)
            return nplike.full(x.length_(), size, dtype=np.int64)
        elif x.is_option:
            lists = x.project()
            lengths = nplike.ones(x.length_(), dtype=np.int64)
            valid = nplike.nonzero(x.mask_as_bool())[0]
            lengths[valid] = lists.stops.data - lists.starts.data
            return lengths
        else:
            return lists.stops.data - lists.starts.data

    cdef tuple broadcast_missing_lists(self, int i, Content main):
        """
        The missing lists of input `i` become lists of missing values, as long as the
        lists of the other inputs. This does not touch the contents of these inputs.
        """
        nplike = self.backend.nplike

        option = self.inputs[i]
        lists = option.content
        if lists.is_numpy:
            lists = lists.to_RegularArray()
        if (
            self.options["function_name"] == "ak.where"
            and lists.content.is_indexed
            and not lists.content.is_option
            and lists.content.parameter("__array__") == "categorical"
        ):
            # categorical arrays of option-type cannot be merged
            lists = lists.copy(content=lists.content.project())
        option = option.copy(content=lists)

        if isinstance(option, UnmaskedArray):
            lists = lists.copy(content=UnmaskedArray.simplified(lists.content))
        elif lists.is_regular and (
            main.flags & IS_REGULAR
            or (lists.size is not unknown_length and lists.size == 1)
        ):
            size = nplike.shape_item_as_index(lists.size)
            index = option.to_IndexedOptionArray64().index.data
            index = nplike.repeat(index, size)
            local = nplike.arange(index.shape[0], dtype=np.int64) % size
            nextindex = index * size + local
            nextindex[index < 0] = -1
            lists = RegularArray(
                IndexedOptionArray.simplified(Index64(nextindex), lists.content),
                lists.size,
                option.length,
                parameters=lists._parameters,
            )
        else:
            is_missing = option.mask_as_bool(valid_when=False)
            missing = nplike.nonzero(is_missing)[0]
            valid = nplike.nonzero(nplike.logical_not(is_missing))[0]
            lists = option.project()

            # The lists of missing values are after the end of the content
            size = nplike.shape_item_as_index(lists.content.length)
            lengths = self.list_lengths(main)
            for x in self.inputs:
                if lengths is None and isinstance(x, Content) and x.purelist_depth != 1:
                    lengths = None if x is self.inputs[i] else self.list_lengths(x)
            if lengths is None:
                lengths = nplike.ones(is_missing.shape[0], dtype=np.int64)
            counts = lengths[missing]
            total = nplike.index_as_shape_item(nplike.sum(counts))
            index = nplike.concat(
                [
                    nplike.arange(size, dtype=np.int64),
                    nplike.full(total, -1, dtype=np.int64),
                ]
            )
            starts = nplike.empty(is_missing.shape[0], dtype=np.int64)
            stops = nplike.empty(is_missing.shape[0], dtype=np.int64)
            starts[valid] = lists.starts.data
            stops[valid] = lists.stops.data
            starts[missing] = size
            stops[missing] = size + counts
            lists = ListArray(
                Index64(starts),
                Index64(stops),
                IndexedOptionArray.simplified(Index64(index), lists.content),
                parameters=lists._parameters,
            )

        nextinputs = list(self.inputs)
        nextinputs[i] = lists
        return apply_step(
            self.backend,
            nextinputs,
            self.action,
            self.depth,
            copy_context(self.depth_context),
            self.lateral_context,
            self.options,
        )

    cdef tuple broadcast_any_union(self):
        nplike = self.backend.nplike
        nextparameters = []

        for x in self.inputs:
            if isinstance(x, UnionArray):
                nextparameters.append(x._parameters)
            else:
                nextparameters.append(NO_PARAMETERS)

        union_tags, union_num_contents, length = [], [], unknown_length
        for x in self.contents:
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
                        f"with UnionArray of length {tags.shape[0]}{in_function(self.options)}"
                    )

        tags = nplike.empty(length, dtype=np.int8)
        index = nplike.empty(length, dtype=np.int64)

        # Stack all union tags
        combos = nplike.stack(union_tags, axis=-1)

        # Build array of indices (c1, c2, c3, ..., cn) of contents in
        # (union 1, union 2, union 3, ..., union n)
        all_combos = list(itertools.product(*[range(x) for x in union_num_contents]))

        numoutputs = None
        outcontents = []

        for tag, j_contents in enumerate(all_combos):
            combo = nplike.asarray(j_contents, dtype=np.int64)
            mask = nplike.all(combos == combo, axis=-1)
            tags[mask] = tag
            index[mask] = nplike.arange(nplike.count_nonzero(mask), dtype=np.int64)
            nextinputs = []
            it_j_contents = iter(j_contents)
            for x in self.inputs:
                if isinstance(x, UnionArray):
                    nextinputs.append(x[mask].project(next(it_j_contents)))
                elif isinstance(x, Content):
                    nextinputs.append(x[mask])
                else:
                    nextinputs.append(x)
            outcontents.append(
                apply_step(
                    self.backend,
                    nextinputs,
                    self.action,
                    self.depth,
                    copy_context(self.depth_context),
                    self.lateral_context,
                    self.options,
                )
            )
            if numoutputs is None:
                numoutputs = len(outcontents[-1])
            else:
                assert numoutputs == len(outcontents[-1])

        assert numoutputs is not None

        parameters = self.parameters_factory(nextparameters, numoutputs)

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

    cdef tuple broadcast_any_indexed(self):
        # The `apply` function may exit at the level of a `RecordArray`. We can avoid projection
        # of the record array in such cases, in favour of a deferred carry. This can be done by
        # "pushing" the `IndexedArray` _into_ the record (i.e., wrapping each `content`).
        nextinputs = [
            x._push_inside_record_or_project() if isinstance(x, IndexedArray) else x
            for x in self.inputs
        ]
        return apply_step(
            self.backend,
            nextinputs,
            self.action,
            self.depth,
            copy_context(self.depth_context),
            self.lateral_context,
            self.options,
        )

    cdef tuple broadcast_any_nd_numpy(self):
        nextinputs = [
            x.to_RegularArray() if isinstance(x, NumpyArray) else x for x in self.inputs
        ]
        return apply_step(
            self.backend,
            nextinputs,
            self.action,
            self.depth,
            copy_context(self.depth_context),
            self.lateral_context,
            self.options,
        )

    cdef tuple broadcast_any_unknown(self):
        nextinputs = [
            x.to_NumpyArray(np.float64, self.backend)
            if isinstance(x, EmptyArray)
            else x
            for x in self.inputs
        ]
        return apply_step(
            self.backend,
            nextinputs,
            self.action,
            self.depth,
            copy_context(self.depth_context),
            self.lateral_context,
            self.options,
        )

    cdef tuple continuation(self):
        cdef Content x, main = None
        # One loop for all questions is faster than `any(...)` for each of them
        cdef int flags = 0
        cdef bint any_nd_numpy = False, any_indexed = False, any_list = False
        cdef bint all_unmasked = True
        for x in self.contents:
            flags |= x.flags
            if x.flags & IS_NUMPY:
                any_nd_numpy = any_nd_numpy or x.purelist_depth_() != 1
            elif x.flags & IS_OPTION:
                all_unmasked = all_unmasked and x.flags & IS_UNMASKED
            elif x.flags & IS_INDEXED:
                any_indexed = True
            elif x.flags & IS_LIST:
                any_list = any_list or not x.is_string_like()

        # Any EmptyArrays?
        if flags & IS_UNKNOWN:
            return self.broadcast_any_unknown()

        # Any NumpyArrays with ndim != 1?
        elif any_nd_numpy:
            return self.broadcast_any_nd_numpy()

        # Any IndexedArrays?
        elif any_indexed:
            return self.broadcast_any_indexed()

        # Any UnionArrays?
        elif flags & IS_UNION:
            return self.broadcast_any_union()

        # Any option-types?
        elif flags & IS_OPTION:
            # ak.where selects the elements at the innermost level of the condition.
            # Above that level, only a missing list of the condition is missing in
            # the output. Missing values of x and y are broadcast to the elements.
            # In the same way, only the records of ak.with_field are missing in the
            # output, and missing values of the new field are broadcast to them.
            function_name = self.options["function_name"]
            if function_name == "ak.where":
                main = self.inputs[2]
                if main.purelist_depth_() == 1:
                    main = None
            elif function_name == "ak.with_field":
                main = self.inputs[0]

            if main is not None:
                if main.flags & IS_UNMASKED:
                    return self.broadcast_any_option_all_UnmaskedArray(main)
                elif main.flags & IS_OPTION:
                    return self.broadcast_any_option(main)
                for i, o in enumerate(self.inputs):
                    if isinstance(o, Content):
                        x = o
                        if x.flags & IS_OPTION and x.purelist_depth_() != 1:
                            return self.broadcast_missing_lists(i, main)
                return self.broadcast_any_list()
            elif all_unmasked:
                return self.broadcast_any_option_all_UnmaskedArray()
            elif function_name == "ak.where":
                return self.broadcast_any_option_akwhere()
            else:
                return self.broadcast_any_option()

        # Any non-string list-types?
        elif any_list:
            return self.broadcast_any_list()

        # Any RecordArrays?
        elif flags & IS_RECORD:
            return self.broadcast_any_record()

        else:
            raise ValueError(
                "cannot broadcast: {}{}".format(
                    ", ".join([repr(type(o)) for o in self.inputs]),
                    in_function(self.options),
                )
            )

    def __call__(self):
        return self.continuation()

    # Python does not copy functions either
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def broadcast_and_apply(
    inputs,
    action,
    *,
    depth_context: dict[str, Any] | None = None,
    lateral_context: dict[str, Any] | None = None,
    allow_records: bool = True,
    left_broadcast: bool = True,
    right_broadcast: bool = True,
    numpy_to_regular: bool = False,
    regular_to_jagged: bool = False,
    function_name: str | None = None,
    broadcast_parameters_rule=BroadcastParameterRule.INTERSECT,
):
    # Expect arrays to already have common backend
    backend = backend_of(*inputs, coerce_to_common=False)
    isscalar = []
    for x in inputs:
        if isinstance(x, Content):
            check_nesting_again(<Content>x, 0)
    out = apply_step(
        backend,
        broadcast_pack(inputs, isscalar),
        action,
        0,
        depth_context,
        lateral_context,
        {
            "allow_records": allow_records,
            "left_broadcast": left_broadcast,
            "right_broadcast": right_broadcast,
            "numpy_to_regular": numpy_to_regular,
            "regular_to_jagged": regular_to_jagged,
            "function_name": function_name,
            "broadcast_parameters_rule": broadcast_parameters_rule,
        },
    )
    return tuple([broadcast_unpack(x, isscalar) for x in out])


def broadcast_missing_values(*layouts: Content | None) -> tuple[Content | None, ...]:
    """
    Broadcasts the layouts, of which some may be None. Where a value is missing in one
    of them, it is missing in all of them.
    """

    def may_change(x):
        is_multidimensional = x.is_numpy and len(x.inner_shape) != 0
        return x.is_option or x.is_union or x.is_regular or is_multidimensional

    present = [x for x in layouts if x is not None]
    if len({(x.length, x.minmax_depth) for x in present}) == 1 and not any(
        [ak._do.any_node(x, may_change) for x in present]
    ):
        return layouts

    out = iter(ak.operations.broadcast_arrays(*present, highlevel=False))
    return tuple([None if x is None else next(out) for x in layouts])
