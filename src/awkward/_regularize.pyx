# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE


import numbers
import operator
import os
from collections.abc import Iterable, Sequence, Sized

from awkward._nplikes.numpy_like import NumpyMetadata
from awkward._typing import Any

np = NumpyMetadata.instance()


def is_file_path(x) -> bool:
    try:
        return os.path.isfile(x)
    except ValueError:
        return False


def is_sized_iterable(obj) -> bool:
    return isinstance(obj, Iterable) and isinstance(obj, Sized)


cpdef bint is_integer(object x) except -1:
    # `numbers.Integral` is an ABC, so check the common cases without it
    if type(x) is int:
        return True
    elif x is None:
        return False
    return isinstance(x, np.integer) or (
        isinstance(x, numbers.Integral) and not isinstance(x, bool)
    )


cpdef bint is_array_like(object x) except -1:
    return hasattr(x, "shape") and hasattr(x, "dtype") and hasattr(x, "T")


cpdef bint is_integer_like(object x) except -1:
    if type(x) is int:
        return True
    elif x is None or x is Ellipsis or type(x) in (slice, str, tuple, list):
        return False
    # Integral types
    if isinstance(x, numbers.Integral):
        return not isinstance(x, bool)
    # Scalar arrays
    elif is_array_like(x):
        return np.issubdtype(x.dtype, np.integer) and x.ndim == 0
    # Other things that support lossless integer conversion (__index__ protocol)
    else:
        return hasattr(x, "__index__")


def is_non_string_like_iterable(obj) -> bool:
    return not isinstance(obj, (str, bytes)) and isinstance(obj, Iterable)


def is_non_string_like_sequence(obj) -> bool:
    return not isinstance(obj, (str, bytes)) and isinstance(obj, Sequence)


def regularize_axis(axis: Any, none_allowed: bool = True) -> int | None:
    """
    This function's main purpose is to convert [np,cp,...].array(0) to 0.
    """
    if type(axis) is int:
        return axis
    if is_integer_like(axis):
        if is_array_like(axis):
            regularized_axis = int(axis)
        else:
            regularized_axis = operator.index(axis)
    else:
        regularized_axis = axis
    cond = is_integer(regularized_axis)
    msg = f"'axis' must be an integer, not {axis!r}"
    if none_allowed:
        cond = cond or regularized_axis is None
        msg = f"'axis' must be an integer or None, not {axis!r}"
    if not cond:
        raise TypeError(msg)
    return regularized_axis
