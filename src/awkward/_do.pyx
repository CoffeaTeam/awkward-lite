# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

from __future__ import annotations

from awkward._meta.meta cimport contents_to_visit
from awkward.contents.content cimport Content
from awkward.contents.emptyarray cimport EmptyArray
from awkward.index cimport Index, Index64

import copy
from collections.abc import Callable, Mapping, MutableMapping
from numbers import Integral

import awkward as ak
from awkward._backends.backend import Backend
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._typing import Any, AxisMaybeNone, Literal
from awkward.contents.remove_structure import remove_structure
from awkward.errors import AxisError
from awkward.forms import form
from awkward.record import Record

np = NumpyMetadata.instance()


def recursively_apply(
    layout: Content | Record,
    action: ActionType,
    behavior: dict | None = None,
    depth_context: dict[str, Any] | None = None,
    lateral_context: dict[str, Any] | None = None,
    allow_records: bool = True,
    keep_parameters: bool = True,
    numpy_to_regular: bool = True,
    return_simplified: bool = True,
    return_array: bool = True,
    function_name: str | None = None,
    regular_to_jagged=False,
) -> Content | Record | None:
    if isinstance(layout, Content):
        return layout._recursively_apply(
            action,
            1,
            copy.copy(depth_context),
            lateral_context,
            {
                "allow_records": allow_records,
                "keep_parameters": keep_parameters,
                "numpy_to_regular": numpy_to_regular,
                "regular_to_jagged": regular_to_jagged,
                "return_simplified": return_simplified,
                "return_array": return_array,
                "function_name": function_name,
            },
        )

    elif isinstance(layout, Record):
        out = recursively_apply(
            layout._array,
            action,
            behavior,
            depth_context,
            lateral_context,
            allow_records,
            keep_parameters,
            numpy_to_regular,
            return_simplified,
            return_array,
            function_name,
            regular_to_jagged,
        )

        if return_array:
            return Record(out, layout.at)
        else:
            return None


def to_buffers(
    content: Content,
    container: MutableMapping[str, Any] | None = None,
    buffer_key="{form_key}-{attribute}",
    form_key: str | None = "node{id}",
    id_start: Integral = 0,
    backend: Backend | None = None,
    byteorder: Literal["<", ">"] = ak._util.native_byteorder,
) -> tuple[form.Form, int, Mapping[str, Any]]:
    if container is None:
        container = {}
    if backend is None:
        backend = content._backend
    if not backend.nplike.known_data:
        raise TypeError("cannot call 'to_buffers' on an array without concrete data")

    if isinstance(buffer_key, str):

        def getkey(layout, form, attribute):
            return buffer_key.format(form_key=form.form_key, attribute=attribute)

    elif callable(buffer_key):

        def getkey(layout, form, attribute):
            return buffer_key(
                form_key=form.form_key,
                attribute=attribute,
                layout=layout,
                form=form,
            )

    else:
        raise TypeError(
            f"buffer_key must be a string or a callable, not {type(buffer_key)}"
        )

    if form_key is None:
        raise TypeError(
            "a 'form_key' must be supplied, to match Form elements to buffers in the 'container'"
        )

    form = content.form_with_key(form_key=form_key, id_start=id_start)

    content._to_buffers(form, getkey, container, backend, byteorder)

    return form, len(content), container


def local_index(layout: Content, axis: Integral):
    return layout._local_index(axis, 1)


def combinations(
    layout: Content,
    n: Integral,
    replacement: bool = False,
    axis: Integral = 1,
    fields: list[str] | None = None,
    parameters: dict | None = None,
):
    if n < 1:
        raise ValueError("in combinations, 'n' must be at least 1")

    recordlookup = None
    if fields is not None:
        recordlookup = fields
        if len(recordlookup) != n:
            raise ValueError("if provided, the length of 'fields' must be 'n'")
    return layout._combinations(n, replacement, recordlookup, parameters, axis, 1)


def is_unique(layout, axis: Integral | None = None) -> bool:
    if not (axis == -1 or axis is None):
        raise AxisError(
            f"is_unique expects axis 'None' or '-1', got axis={axis} that is not supported yet"
        )
    negaxis = axis if axis is None else -axis
    starts = Index64.zeros(1, nplike=layout._backend.nplike)
    offsets = Index64([0, layout.length], nplike=layout.backend.nplike)
    return layout._is_unique(negaxis, starts, offsets, 1)


def unique(layout: Content, axis=None):
    if axis == -1 or axis is None:
        negaxis = axis if axis is None else -axis
        if negaxis is not None:
            branch, depth = layout.branch_depth
            if branch:
                if negaxis <= 0:
                    raise AxisError(
                        "cannot use non-negative axis on a nested list structure "
                        "of variable depth (negative axis counts from the leaves "
                        "of the tree; non-negative from the root)"
                    )
                if negaxis > depth:
                    raise AxisError(
                        f"cannot use axis={axis} on a nested list structure that splits into "
                        f"different depths, the minimum of which is depth={depth} from the leaves"
                    )
            else:
                if negaxis <= 0:
                    negaxis = negaxis + depth
                if not (0 < negaxis and negaxis <= depth):
                    raise AxisError(
                        f"axis={axis} exceeds the depth of this array ({depth})"
                    )

        starts = Index64.zeros(1, nplike=layout._backend.nplike)
        offsets = Index64([0, layout.length], nplike=layout.backend.nplike)

        return layout._unique(negaxis, starts, offsets, 1)

    raise AxisError(
        f"unique expects axis 'None' or '-1', got axis={axis} that is not supported yet"
    )


def pad_none(
    layout: Content, length: Integral, axis: Integral, clip: bool = False
) -> Content:
    return layout._pad_none(length, axis, 1, clip)


def flatten(layout: Content, axis: int = 1) -> Content:
    _offsets, flattened = layout._offsets_and_flattened(axis, 1)
    return flattened


def numbers_to_type(layout: Content, name: str, including_unknown: bool) -> Content:
    return layout._numbers_to_type(name, including_unknown)


def _number_dtypes(layout: Content):
    # dtypes of the NumpyArray leaves, not counting the characters of strings
    if layout.is_numpy:
        if layout.parameter("__array__") not in ("char", "byte"):
            yield layout.dtype
    elif layout.is_record or layout.is_union:
        for content in contents_to_visit(<Content?>layout):
            yield from _number_dtypes(content)
    elif not layout.is_unknown:
        yield from _number_dtypes(layout.content)


def integers_to_float64(layout: Content) -> Content:
    """
    Args:
        layout: The data to cast.

    Casts boolean and integer data to float64, as #ak.values_astype does, so
    that sums over the data do not overflow. NumPy's `mean`, `var`, and `std`
    do the same.

    All other data (floating point and complex numbers, date-times, and time
    differences) are returned as they are.
    """
    if all(dtype.kind in "biu" for dtype in _number_dtypes(layout)):
        return layout._numbers_to_type("float64", False)
    else:
        return layout


def real_numbers_to_float64(layout: Content) -> Content:
    """
    Args:
        layout: The data to cast.

    Casts boolean, integer, and floating point data to float64, as
    #ak.values_astype does. NumPy's `cov` and `corrcoef` do the same.

    Data that are not real numbers (complex numbers, date-times, and time
    differences) are returned as they are, because a cast to float64 would
    discard the imaginary part or the units. So are long double data where
    they are wider than float64, because the cast would discard digits.
    """
    if all(
        dtype.kind in "biu" or (dtype.kind == "f" and dtype.itemsize <= 8)
        for dtype in _number_dtypes(layout)
    ):
        return layout._numbers_to_type("float64", False)
    else:
        return layout


def fill_none(layout: Content, value: Content) -> Content:
    return layout._fill_none(value)


def num(layout, axis):
    return layout._num(axis, 0)


def any_node(layout: Content, predicate: Callable[[Content], bool]) -> bool:
    """True if `predicate` is true for the layout or for one of its contents"""
    if predicate(layout):
        return True
    elif layout.is_union or layout.is_record:
        return any([any_node(x, predicate) for x in contents_to_visit(layout)])
    elif layout.is_numpy or layout.is_unknown:
        return False
    else:
        return any_node(layout.content, predicate)


def recursively_apply_to_visible(
    layout: Content, action: ActionType, applies_to: Callable[[Content], bool]
) -> Content:
    """
    Args:
        layout: layout to recurse into
        action: function to apply, see #ak._do.recursively_apply
        applies_to: whether `action` replaces a layout, without its contents

    Like #ak._do.recursively_apply, for an `action` that raises ValueError for some
    values. It only raises if these values are visible to the user, and not if a
    missing value or an index hides them.
    """
    # Usually, no hidden value is a problem. This does not load virtual arrays that
    # the action does not need, and it does not copy.
    try:
        return recursively_apply(layout, action)
    except AxisError:
        raise
    except ValueError:
        pass

    def visible_action(
        layout, depth, depth_context, lateral_context, options, **kwargs
    ):
        if not any_node(layout, applies_to):
            return layout._recursively_apply(
                action, depth, copy.copy(depth_context), lateral_context, options
            )

        def descend(content):
            return content._recursively_apply(
                visible_action,
                depth,
                copy.copy(depth_context),
                lateral_context,
                options,
            )

        if layout.is_union:
            packed = layout.to_packed(recursive=False)
            return ak.contents.UnionArray.simplified(
                packed.tags,
                packed.index,
                [descend(x) for x in packed.contents],
                parameters=packed.parameters,
            )
        elif layout.is_indexed and layout.parameter("__array__") == "categorical":
            nplike = layout.backend.nplike
            index = layout.index.data
            visible = nplike.unique_values(index[index >= 0])
            nextindex = nplike.searchsorted(visible, index, side="left")
            nextindex[index < 0] = -1
            return layout.copy(
                index=Index64(nextindex),
                content=descend(layout.content._carry(Index(visible), False)),
            )
        elif layout.is_option:
            _, nextcarry, outindex = layout._nextcarry_outindex()
            return ak.contents.IndexedOptionArray.simplified(
                outindex,
                descend(layout.content._carry(nextcarry, True)),
                parameters=layout.parameters,
            )
        elif layout.is_indexed:
            return descend(layout._push_inside_record_or_project())
        elif isinstance(layout, ak.contents.ListArray):
            return descend(layout.to_packed(recursive=False))
        else:
            return action(
                layout,
                depth=depth,
                depth_context=depth_context,
                lateral_context=lateral_context,
                options=options,
                **kwargs,
            )

    return recursively_apply(layout, visible_action)


def mergeable(
    one: Content | form.Form,
    two: Content | form.Form,
    mergebool: bool = True,
    mergecastable: Literal["same_kind", "equiv", "family"] = "same_kind",
) -> bool:
    """Whether two layouts or forms can merge, under the requested casting policy.

    Compare metadata only, including for virtual layouts. This does not construct
    layouts or read buffers; data-dependent merging remains in Content.
    """
    return one._mergeable_next(two, mergebool=mergebool, mergecastable=mergecastable)


def mergemany(contents: list[Content]) -> Content:
    assert len(contents) != 0
    return contents[0]._mergemany(contents[1:])


def merge_leaves(contents: list[Content]) -> Content:
    """
    Merge the leaves of an array into a single flat array. Numbers and dates merge if
    NumPy can concatenate them, everything else if it is #mergeable.
    """
    if len(contents) == 1:
        return contents[0]
    # an unknown type merges with anything so it cannot be the reference
    known = [
        x
        for x in contents
        if not (x.is_unknown or (x.is_option and x.content.is_unknown))
    ]
    leaves = [x.content if x.is_option else x for x in known]
    nplike = contents[0].backend.nplike
    dtypes = [leaves[0].dtype] if leaves and leaves[0].is_numpy else []
    for leaf, content in zip(leaves[1:], known[1:], strict=True):
        if dtypes and leaf.is_numpy:
            if leaf.dtype in dtypes:
                continue
            dtypes.append(leaf.dtype)
            try:
                nplike.concat([nplike.empty(0, dtype=x) for x in dtypes])
                can_merge = True
            except (TypeError, OverflowError):
                can_merge = False
        else:
            can_merge = mergeable(leaves[0], leaf)
        if not can_merge:
            raise ValueError(
                f"cannot merge types {known[0].form.type} and {content.form.type} "
                "into a single flat array"
            )
    return mergemany(contents)


def reduce(
    layout: Content,
    reducer: ak._reducers.Reducer,
    axis: AxisMaybeNone = -1,
    mask: bool = True,
    keepdims: bool = False,
    behavior: dict | None = None,
):
    # store the original reducer for potential reuse later
    original_reducer = reducer
    reducer = layout.backend.prepare_reducer(reducer)

    if axis is None:
        del original_reducer  # not used below this point

        parts = remove_structure(
            layout,
            flatten_records=False,
            drop_nones=False,
            keepdims=keepdims,
            allow_records=True,
            list_to_regular=True,
        )

        if len(parts) > 1:
            # We know that `flatten_records` must fail, so the only other type
            # that can return multiple parts here is the union array
            raise ValueError(
                "cannot use axis=None on an array containing irreducible unions"
            )
        elif len(parts) == 0:
            layout = EmptyArray()
        else:
            (layout,) = parts

        # Check if we're running with concrete data and if the reducer has a axis=None specialization.
        # If both are true, we use the specialized reducer. This allows us to use optimized implementations
        # from e.g. NumPy, but also make use of potentially better algorithms, i.e. Kahan summation for sum.
        if (
            layout.backend.nplike.known_data
            and (specialization := reducer.axis_none_reducer()) is not None
        ):
            # overwrite reducer if it has an axis=None version
            reducer = specialization

        starts = Index64.zeros(1, layout.backend.nplike)
        offsets = Index64([0, layout.length], nplike=layout.backend.nplike)
        shifts = None
        next = layout._reduce_next(
            reducer,
            1,
            starts,
            shifts,
            offsets,
            1,
            mask,
            keepdims,
            behavior,
        )
        return next[0]
    else:
        negaxis = -axis
        branch, depth = layout.branch_depth

        if branch:
            if negaxis <= 0:
                raise ValueError(
                    "cannot use non-negative axis on a nested list structure "
                    "of variable depth (negative axis counts from the leaves of "
                    "the tree; non-negative from the root)"
                )
            if negaxis > depth:
                raise ValueError(
                    f"cannot use axis={axis} on a nested list structure that splits into "
                    f"different depths, the minimum of which is depth={depth} "
                    "from the leaves"
                )
        else:
            if negaxis <= 0:
                negaxis += depth
            if not 0 < negaxis <= depth:
                raise ValueError(
                    f"axis={axis} exceeds the depth of the nested list structure "
                    f"(which is {depth})"
                )

            # a flat array can be fully reduced with axis=None or axis=0 or axis=-1,
            # so we treat them as equivalent and recurse to the axis=None specialization
            if depth == negaxis == 1:
                return reduce(
                    layout=layout,
                    reducer=original_reducer,
                    axis=None,
                    mask=mask,
                    keepdims=keepdims,
                    behavior=behavior,
                )
            del original_reducer  # not used below this point

        starts = Index64.zeros(1, layout.backend.nplike)
        offsets = Index64([0, layout.length], nplike=layout.backend.nplike)

        shifts = None
        next = layout._reduce_next(
            reducer,
            negaxis,
            starts,
            shifts,
            offsets,
            1,
            mask,
            keepdims,
            behavior,
        )

        return next[0]


def validity_error(layout: Content, path: str = "layout") -> str:
    return layout._validity_error(path)


def argsort(
    layout: Content,
    axis: int = -1,
    ascending: bool = True,
    stable: bool = False,
) -> Content:
    negaxis = -axis
    branch, depth = layout.branch_depth
    if branch:
        if negaxis <= 0:
            raise ValueError(
                "cannot use non-negative axis on a nested list structure "
                "of variable depth (negative axis counts from the leaves "
                "of the tree; non-negative from the root)"
            )
        if negaxis > depth:
            raise ValueError(
                f"cannot use axis={axis} on a nested list structure that splits into "
                f"different depths, the minimum of which is depth={depth} from the leaves"
            )
    else:
        if negaxis <= 0:
            negaxis = negaxis + depth
        if not 0 < negaxis <= depth:
            raise ValueError(
                f"axis={axis} exceeds the depth of the nested list structure "
                f"(which is {depth})"
            )

    starts = Index64.zeros(1, nplike=layout.backend.nplike)
    offsets = Index64([0, layout.length], nplike=layout.backend.nplike)

    return layout._argsort_next(
        negaxis,
        starts,
        None,
        offsets,
        1,
        ascending,
        stable,
    )


def sort(
    layout: Content, axis: int = -1, ascending: bool = True, stable: bool = False
) -> Content:
    negaxis = -axis
    branch, depth = layout.branch_depth
    if branch:
        if negaxis <= 0:
            raise ValueError(
                "cannot use non-negative axis on a nested list structure "
                "of variable depth (negative axis counts from the leaves "
                "of the tree; non-negative from the root)"
            )
        if negaxis > depth:
            raise ValueError(
                f"cannot use axis={axis} on a nested list structure that splits into "
                f"different depths, the minimum of which is depth={depth} from the leaves"
            )
    else:
        if negaxis <= 0:
            negaxis = negaxis + depth
        if not 0 < negaxis <= depth:
            raise ValueError(
                f"axis={axis} exceeds the depth of the nested list structure "
                f"(which is {depth})"
            )

    starts = Index64.zeros(1, nplike=layout.backend.nplike)
    offsets = Index64([0, layout.length], nplike=layout.backend.nplike)

    return layout._sort_next(negaxis, starts, offsets, 1, ascending, stable)


def touch_data(layout: Content, recursive: bool = True):
    layout._touch_data(recursive)


def touch_shape(layout: Content, recursive: bool = True):
    layout._touch_shape(recursive)
