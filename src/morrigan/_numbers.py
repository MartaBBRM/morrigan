"""Reading the numbers morrigan is given, at their exact value."""

from __future__ import annotations

import operator
from decimal import Decimal
from fractions import Fraction
from typing import Protocol, SupportsIndex, runtime_checkable

from morrigan._errors import InvalidNumberError


@runtime_checkable
class _Ratio(Protocol):
    def as_integer_ratio(self) -> tuple[int, int]: ...


Number = SupportsIndex | _Ratio
"""A number read at its exact value: an int, float, Fraction, Decimal or NumPy number."""


def whole(value: SupportsIndex, name: str) -> int:
    """Read a count that must be a whole number of zero or more.

    An int subclass is read through ``operator.index``, which gives its value as a plain
    int whatever the subclass claims, and a bool is refused: it is not a count.
    """
    if isinstance(value, bool):
        msg = f"{name} must be a whole number, not a bool"
        raise TypeError(msg)
    try:
        number = operator.index(value)
    except TypeError:
        msg = f"{name} must be a whole number, not {type(value).__name__}"
        raise TypeError(msg) from None
    if number < 0:
        msg = f"{name} must be zero or more, not {number}"
        raise InvalidNumberError(msg)
    return number


def exact(value: Number, name: str) -> Fraction:
    """Read any number at its exact value, as a Fraction.

    Ints, floats, Fractions and Decimals are read through their base type, so a subclass
    cannot pass for another number by overriding a method. Anything else is read through
    ``__index__`` if it has one, then through ``as_integer_ratio()``, which is how NumPy
    numbers are taken without depending on NumPy. NaN and infinity have no exact value
    and are refused.
    """
    if isinstance(value, bool):
        msg = f"{name} must be a number, not a bool"
        raise TypeError(msg)
    try:
        if isinstance(value, int):
            return Fraction(operator.index(value))
        if isinstance(value, float):
            return Fraction(*float.as_integer_ratio(value))
        if isinstance(value, Fraction):
            return Fraction(*Fraction.as_integer_ratio(value))
        if isinstance(value, Decimal):
            return Fraction(*Decimal.as_integer_ratio(value))
        if isinstance(value, SupportsIndex):
            try:
                return Fraction(operator.index(value))
            except TypeError:
                # Some objects, such as a NumPy array of several numbers, have __index__
                # but refuse it: they are not one number.
                pass
        if isinstance(value, _Ratio):
            return Fraction(*value.as_integer_ratio())
    except (ValueError, OverflowError):
        msg = f"{name} must be a finite number, not {value}"
        raise InvalidNumberError(msg) from None
    msg = f"{name} must be a number, not {type(value).__name__}"
    raise TypeError(msg)
