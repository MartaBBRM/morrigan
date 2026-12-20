"""Reading the numbers morrigan is given, at their exact value."""

from __future__ import annotations

import operator
from contextlib import suppress
from decimal import Decimal
from fractions import Fraction
from typing import Protocol, SupportsIndex, TypeGuard, TypeVar, runtime_checkable

from morrigan._errors import InvalidNumberError


@runtime_checkable
class _Ratio(Protocol):
    def as_integer_ratio(self) -> tuple[int, int]: ...


_Kind = TypeVar("_Kind")

Number = SupportsIndex | _Ratio
"""A number read at its exact value: an int, float, Fraction, Decimal or NumPy number."""


def integer(value: SupportsIndex, name: str) -> int:
    """Read a whole number, of any sign.

    An int subclass is read through ``operator.index``, which gives its value as a plain
    int whatever the subclass claims, and a bool is refused: it is not a count. Anything
    that only says it is a bool is refused too, which is the safe side to err on.
    """
    if isinstance(value, bool):
        msg = f"{name} must be a whole number, not a bool"
        raise TypeError(msg)
    try:
        return operator.index(value)
    except TypeError:
        msg = f"{name} must be a whole number, not {type(value).__name__}"
        raise TypeError(msg) from None


def whole(value: SupportsIndex, name: str) -> int:
    """Read a count that must be a whole number of zero or more."""
    number = integer(value, name)
    if number < 0:
        msg = f"{name} must be zero or more, not {number}"
        raise InvalidNumberError(msg)
    return number


def exact(value: Number, name: str) -> Fraction:
    """Read any number at its exact value, as a Fraction.

    The real type decides, not __class__, which a subclass or a proxy can change. Ints,
    floats, Fractions and Decimals are read through their base type, so a subclass cannot
    pass for another number by overriding a method. Anything else, a proxy included, is
    read through its own ``__index__`` if it has one that works, then through
    ``as_integer_ratio()``, which is how NumPy numbers are taken without depending on
    NumPy. NaN and infinity have no exact value and are refused.
    """
    # isinstance is enough for bools: something that only says it is one is refused too.
    if isinstance(value, bool):
        msg = f"{name} must be a number, not a bool"
        raise TypeError(msg)
    try:
        standard = _standard(value)
        if standard is not None:
            return standard
        if isinstance(value, SupportsIndex):
            # Some objects have __index__ but refuse it, such as a NumPy array of several
            # numbers: they are not one whole number.
            with suppress(TypeError):
                return Fraction(operator.index(value))
        # Looked up on the object itself, not through isinstance, which would believe
        # an object that only says its class has the method.
        as_integer_ratio = getattr(value, "as_integer_ratio", None)
        if callable(as_integer_ratio):
            return Fraction(*as_integer_ratio())
    except (ValueError, OverflowError):
        msg = f"{name} must be a finite number, not {value}"
        raise InvalidNumberError(msg) from None
    msg = f"{name} must be a number, not {type(value).__name__}"
    raise TypeError(msg)


def _standard(value: object) -> Fraction | None:
    """Return a standard number at its exact value, or None if it is not one.

    A subclass is read through its base type, never through methods it may override.
    """
    if is_really(value, int):
        # Only for speed: without this branch an int would still be read correctly, as
        # operator.index returns a plain int and ignores the __index__ of an int subclass.
        return Fraction(int.__index__(value))
    if is_really(value, float):
        return Fraction(*float.as_integer_ratio(value))
    if is_really(value, Fraction):
        return Fraction(*Fraction.as_integer_ratio(value))
    if is_really(value, Decimal):
        return Fraction(*Decimal.as_integer_ratio(value))
    return None


def is_really(value: object, kind: type[_Kind]) -> TypeGuard[_Kind]:
    """Tell whether the real type of `value` is `kind` or a subclass of it."""
    return issubclass(type(value), kind)
