# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE


from functools import reduce

import awkward as ak
from awkward._dispatch import high_level_function
from awkward._layout import HighLevelContext, ensure_same_backend
from awkward._namedaxis import NAMED_AXIS_KEY, NamedAxesWithDims, _unify_named_axis
from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._parameters import parameters_intersect

__all__ = ("where",)

np = NumpyMetadata.instance()


@ak._connect.numpy.implements("where")
@high_level_function()
def where(condition, *args, mergebool=True, highlevel=True, behavior=None, attrs=None):
    """Selects elements from `x` or `y` by a condition, or finds where it is True.

    This function has a one-argument form, `condition` without `x` or `y`, and
    a three-argument form, `condition`, `x`, and `y`. In the one-argument form,
    it is completely equivalent to NumPy's
    [nonzero](https://docs.scipy.org/doc/numpy/reference/generated/numpy.nonzero.html)
    function.

    In the three-argument form, it acts as a vectorized ternary operator:
    `condition`, `x`, and `y` must all have the same length and::

        output[i] = x[i] if condition[i] else y[i]

    for all `i`. The structure of `x` and `y` do not need to be the same; if
    they are incompatible types, the output will have #ak.type.UnionType.

    A missing value (None) in `condition` gives None, and a missing value in `x`
    or `y` gives None only where it is selected. If `condition` has lists, they
    select the elements of the lists in `x` and `y`, and a missing list in `x` or
    `y` is like a list of missing values. For example,

        >>> ak.where([[True, True], [False, True], None], [[1, 2], None, [3]], 0)
        <Array [[1, 2], [0, None], None] type='3 * option[var * ?int64]'>

    Args:
        condition: Array-like data (anything #ak.to_layout recognizes) of booleans.
        x: Optional array-like data (anything #ak.to_layout recognizes) with the same
            length as `condition`.
        y: Optional array-like data (anything #ak.to_layout recognizes) with the same
            length as `condition`.
        mergebool (bool, default is True): If True, boolean and numeric data
            can be combined into the same buffer, losing information about
            False vs `0` and True vs `1`; otherwise, they are kept in separate
            buffers with distinct types (using an #ak.contents.UnionArray).
        highlevel (bool, default is True): If True, return an #ak.Array;
            otherwise, return a low-level #ak.contents.Content subclass.
        behavior (None or dict): Custom #ak.behavior for the output array, if
            high-level.
        attrs (None or dict): Custom attributes for the output array, if
            high-level.

    Returns:
        An array with elements taken from `x` where `condition` is true and from `y`
        otherwise (three-argument form), or the integer indices where `condition` is
        true (one-argument form).
    """
    # Dispatch
    yield (*args, condition)

    # Implementation
    if len(args) == 0:
        return _impl1(condition, mergebool, highlevel, behavior, attrs)

    elif len(args) == 1:
        raise ValueError("either both or neither of x and y should be given")

    elif len(args) == 2:
        x, y = args
        return _impl3(condition, x, y, mergebool, highlevel, behavior, attrs)

    else:
        raise TypeError(
            f"where() takes from 1 to 3 positional arguments but {len(args) + 1} were "
            "given"
        )


def _impl1(condition, mergebool, highlevel, behavior, attrs):
    with HighLevelContext(behavior=behavior, attrs=attrs) as ctx:
        layout = ctx.unwrap(condition, allow_record=False, primitive_policy="error")
    out = layout.backend.nplike.nonzero(layout.to_backend_array(allow_missing=True))

    return tuple(
        ctx.wrap(ak.contents.NumpyArray(x, backend=layout.backend), highlevel=highlevel)
        for x in out
    )


def _numeric_leaf(obj, backend):
    """The leaf layout of ``obj`` if it is a bare numeric leaf, else None."""
    if (
        isinstance(obj, ak.contents.IndexedArray)
        and obj.content.is_numpy
        and not obj.parameters
    ):
        # projected only once both sides qualify
        return obj if _numeric_leaf(obj.content, backend) is not None else None
    if isinstance(obj, ak.contents.NumpyArray):
        leaf, data = obj, obj.data
    elif isinstance(obj, (ak.contents.Content, str, bytes)):
        return None
    else:
        # a promoted scalar is 0-d, which `where` broadcasts
        data = backend.nplike.asarray(obj)
        leaf = None
    if data.ndim > 1 or not backend.nplike.is_own_array(data):
        return None
    if leaf is None:
        leaf = ak.contents.NumpyArray(
            data if data.ndim == 1 else backend.nplike.reshape(data, (1,)),
            backend=backend,
        )
    return leaf


def _without_option(obj):
    """The content of an option-type ``obj`` that has no parameters, or else ``obj``."""
    if (
        isinstance(obj, ak.contents.Content)
        and obj.is_option
        and not isinstance(obj, ak.contents.UnmaskedArray)
        and not obj.parameters
    ):
        return obj.content
    else:
        return obj


def _repeat_string(obj, length, backend):
    """A string (or bytestring) array of ``length`` copies of ``obj``."""
    layout = ak.operations.to_layout(obj, string_policy="promote").to_backend(backend)
    return layout._carry(
        ak.index.Index64.zeros(length, nplike=backend.nplike), allow_lazy=False
    )


def _impl3(condition, x, y, mergebool, highlevel, behavior, attrs):
    with HighLevelContext(behavior=behavior, attrs=attrs) as ctx:
        layouts = ensure_same_backend(
            ctx.unwrap(
                x,
                allow_record=False,
                primitive_policy="pass-through",
                string_policy="pass-through",
            ),
            ctx.unwrap(
                y,
                allow_record=False,
                primitive_policy="pass-through",
                string_policy="pass-through",
            ),
            ctx.unwrap(condition, allow_record=False, primitive_policy="error"),
        )

    def action(inputs, backend, **kwargs):
        x, y, condition = inputs
        if isinstance(condition, ak.contents.NumpyArray):
            npcondition = backend.nplike.asarray(condition.data)

            # Two plain numeric buffers merge to a single buffer whose dtype is
            # exactly NumPy's promotion of the two, so `where` can do the whole
            # job without building (and immediately simplifying) a UnionArray.
            # Missing values are selected in the same way, unless this loads virtual
            # arrays, which the UnionArray does not.
            x_content, y_content = _without_option(x), _without_option(y)
            has_missing = x_content is not x or y_content is not y
            x_leaf = _numeric_leaf(x_content, backend)
            y_leaf = None if x_leaf is None else _numeric_leaf(y_content, backend)
            if (
                x_leaf is not None
                and y_leaf is not None
                and ak._do.mergeable(x_leaf, y_leaf, mergebool=mergebool)
                and not (
                    has_missing
                    and not (x_leaf.is_all_materialized and y_leaf.is_all_materialized)
                )
            ):
                x_missing = y_missing = backend.nplike.asarray(False)
                if x_content is not x:
                    x = x.to_ByteMaskedArray(valid_when=False)
                    x_leaf = x.content[: x.length]
                    x_missing = x.mask_as_bool(valid_when=False)
                if y_content is not y:
                    y = y.to_ByteMaskedArray(valid_when=False)
                    y_leaf = y.content[: y.length]
                    y_missing = y.mask_as_bool(valid_when=False)
                # projecting gathers only the selected entries; the UnionArray path
                # below would merge the whole content
                if isinstance(x_leaf, ak.contents.IndexedArray):
                    x_leaf = x_leaf.project()
                if isinstance(y_leaf, ak.contents.IndexedArray):
                    y_leaf = y_leaf.project()
                out = ak.contents.NumpyArray(
                    backend.nplike.where(npcondition, x_leaf.data, y_leaf.data),
                    parameters=parameters_intersect(
                        x_leaf._parameters, y_leaf._parameters
                    ),
                    backend=backend,
                )
                if has_missing:
                    index = backend.nplike.arange(out.length, dtype=np.int64)
                    index[backend.nplike.where(npcondition, x_missing, y_missing)] = -1
                    out = ak.contents.IndexedOptionArray(
                        ak.index.Index64(index, nplike=backend.nplike), out
                    )
                return (out,)

            tags = ak.index.Index8((npcondition == 0).view(np.int8))
            index = ak.index.Index64(
                backend.nplike.arange(tags.length, dtype=np.int64),
                nplike=backend.nplike,
            )
            if isinstance(x, (str, bytes)):
                x = _repeat_string(x, tags.length, backend)
            elif not isinstance(x, ak.contents.Content):
                x = ak.contents.NumpyArray(
                    backend.nplike.repeat(
                        backend.nplike.asarray(x),
                        backend.nplike.shape_item_as_index(tags.length),
                    )
                )
            if isinstance(y, (str, bytes)):
                y = _repeat_string(y, tags.length, backend)
            elif not isinstance(y, ak.contents.Content):
                y = ak.contents.NumpyArray(
                    backend.nplike.repeat(
                        backend.nplike.asarray(y),
                        backend.nplike.shape_item_as_index(tags.length),
                    )
                )
            return (
                ak.contents.UnionArray.simplified(
                    tags,
                    index,
                    [x, y],
                    mergebool=mergebool,
                ),
            )
        else:
            return None

    depth_context, lateral_context = NamedAxesWithDims.prepare_contexts(
        [x, y, condition]
    )
    out = ak._broadcasting.broadcast_and_apply(
        layouts,
        action,
        depth_context=depth_context,
        lateral_context=lateral_context,
        numpy_to_regular=True,
        function_name="ak.where",
    )
    # Unify named axes propagated through the broadcast
    out_named_axis = reduce(
        _unify_named_axis, lateral_context[NAMED_AXIS_KEY].named_axis
    )
    wrapped_out = ctx.wrap(out[0], highlevel=highlevel)
    return ak.operations.ak_with_named_axis._impl(
        wrapped_out,
        named_axis=out_named_axis,
        highlevel=highlevel,
        behavior=ctx.behavior,
        attrs=ctx.attrs,
    )
