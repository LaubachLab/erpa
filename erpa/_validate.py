"""Argument checks shared across ERPA.

Error messages are part of the tested behavior, so each check takes the wording
its caller has always used. Booleans are never accepted as numbers.
"""
from __future__ import annotations

from numbers import Integral, Real

import numpy as np


def _is_bool(value):
    return isinstance(value, (bool, np.bool_))


def integer(value, name, minimum=1, *, exact_type=False, requirement=None):
    """Return ``value`` as an int of at least ``minimum``.

    By default an integer-valued real such as 3.0 is accepted. With
    ``exact_type=True`` only integer types are accepted.
    """
    message = f"{name} must be {requirement or f'an integer >= {minimum}'}."
    if _is_bool(value) or not isinstance(value, Integral if exact_type else Real):
        raise ValueError(message)
    try:
        result = int(value)
    except (OverflowError, ValueError):
        raise ValueError(message) from None
    if result != value or result < minimum:
        raise ValueError(message)
    return result


def _number(value, message, *, minimum=None, strict=False):
    numeric = isinstance(value, Real) or (isinstance(value, np.ndarray) and value.ndim == 0)
    if _is_bool(value) or not numeric:
        raise ValueError(message)
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not np.isfinite(result):
        raise ValueError(message)
    if minimum is not None and (result <= minimum if strict else result < minimum):
        raise ValueError(message)
    return result


def finite(value, name):
    """Return ``value`` as a finite float."""
    return _number(value, f"{name} must be finite.")


def nonnegative(value, name):
    """Return ``value`` as a finite float of at least zero."""
    return _number(value, f"{name} must be finite and nonnegative.", minimum=0)


def positive(value, name, requirement="finite and positive"):
    """Return ``value`` as a finite float greater than zero."""
    return _number(value, f"{name} must be {requirement}.", minimum=0, strict=True)


def boolean(value, name):
    """Return ``value`` as a bool; numbers are refused."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean.")
    return bool(value)
