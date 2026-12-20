"""Reading the numbers morrigan is given, at their exact value."""

from __future__ import annotations

import operator
from contextlib import suppress
from decimal import Decimal
from fractions import Fraction
from typing import Protocol, SupportsIndex, TypeGuard, TypeVar, runtime_checkable

from morrigan._errors import InvalidNumberError
from morrigan._words import number, written


@runtime_checkable
class _Ratio(Protocol):
    def as_integer_ratio(self) -> tuple[int, int]: ...


_Kind = TypeVar("_Kind")

# The most digits a Decimal may take, its own and its exponent's, to be read exactly: far
# more than any count or cost needs, and read in milliseconds. A Decimal is the one number
# that can be written short and still take billions of digits, as 1E+999999999.
_MOST_DECIMAL_DIGITS = 100_000

Number = SupportsIndex | _Ratio
"""A number read at its exact value: an int, float, Fraction, Decimal or NumPy number."""


def whole(value: SupportsIndex, name: str) -> int:
    """Read a count that must be a whole number of zero or more.

    An int subclass is read through ``operator.index``, which gives its value as a plain
    int whatever the subclass claims, and a bool is refused: it is not a count. Anything
    that only says it is a bool is refused too, which is the safe side to err on.
    """
    if isinstance(value, bool):
        msg = f"{name} must be a whole number, not a bool"
        raise TypeError(msg)
    try:
        count = operator.index(value)
    except TypeError:
        msg = f"{name} must be a whole number, not {type(value).__name__}"
        raise TypeError(msg) from None
    if count < 0:
        msg = f"{name} must be zero or more, not {number(count)}"
        raise InvalidNumberError(msg)
    return count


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
    if _too_many_digits(value):
        msg = f"{name} is {written(value)}, which takes too many digits to read exactly"
        raise InvalidNumberError(msg)
    try:
        standard = _standard(value)
        if standard is not None:
            return standard
        if isinstance(value, SupportsIndex):
            # Some objects have __index__ but refuse it, such as a NumPy array of several
            # numbers: they are not one whole number, and may still give a ratio.
            with suppress(TypeError, ValueError):
                return Fraction(operator.index(value))
        # Looked up on the object itself, not through isinstance, which would believe
        # an object that only says its class has the method.
        as_integer_ratio = getattr(value, "as_integer_ratio", None)
        if callable(as_integer_ratio):
            ratio = as_integer_ratio()
            if not _whole_ratio(ratio):
                msg = f"{name} must be a number, not {type(value).__name__}"
                raise TypeError(msg)
            return Fraction(*ratio)
    except (ValueError, OverflowError, ZeroDivisionError):
        # A ratio with a denominator of zero is no finite number either.
        msg = f"{name} must be a finite number, not {written(value)}"
        raise InvalidNumberError(msg) from None
    msg = f"{name} must be a number, not {type(value).__name__}"
    raise TypeError(msg)


def _too_many_digits(value: object) -> bool:
    """Tell whether a Decimal takes more digits than may be read, its own and its exponent's.

    isinstance is enough here, as this only refuses more: it lets in a proxy of a Decimal,
    which is read through its own methods, while a real Decimal or a subclass is read
    through Decimal's. Trailing zeros are moved into the exponent first, so that equal
    values, as 1E-5 and 1.000E-5, take the same digits.
    """
    if not isinstance(value, Decimal):
        return False
    try:
        if is_really(value, Decimal):
            finite = Decimal.is_finite(value)
            _, digits, exponent = Decimal.as_tuple(value)
        else:
            finite = value.is_finite()
            _, digits, exponent = value.as_tuple()
    except (AttributeError, TypeError, ValueError):
        # Not a Decimal after all, whatever it says: read, or refused, as any other.
        return False
    if not finite:
        return False
    significant = len(digits)
    while significant and not digits[significant - 1]:
        significant -= 1
    shift = len(digits) - significant
    return significant + abs(int(exponent) + shift) > _MOST_DECIMAL_DIGITS if significant else False


def _whole_ratio(ratio: object) -> bool:
    """Tell whether `ratio` is a pair of whole numbers, neither of them a bool."""
    return (
        is_really(ratio, tuple)
        and len(ratio) == 2  # noqa: PLR2004
        and all(is_really(part, int) and not is_really(part, bool) for part in ratio)
    )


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
