"""Words for messages."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fractions import Fraction

# A whole number of more digits than this is shown by its first and last few, and how many
# digits it has: Python will not write out more than 4300, and a message stays short.
_MOST_DIGITS = 20
_KEPT = 8
# Anything the caller gave is written as given up to this length, and another way past it.
_LONGEST_AS_GIVEN = 40
# log10(2), for a first guess at the number of digits from the number of bits.
_DIGITS_A_BIT = 0.30102999566398120


def number(value: int | Fraction) -> str:
    """Write a whole number or a fraction for a message, however many digits it has.

    A long whole number keeps its first and last digits and says how many it has, as
    12345678…12345678 (5001 digits); a fraction is written part by part, so that its
    bar never goes missing in the middle of a cut.
    """
    if value.denominator != 1:
        return f"{number(value.numerator)}/{number(value.denominator)}"
    sign = "-" if value < 0 else ""
    size = abs(int(value))
    if size < 10**_MOST_DIGITS:
        return f"{sign}{size}"
    # The guess is the number of digits or one less.
    digits = int(size.bit_length() * _DIGITS_A_BIT)
    if size >= 10**digits:
        digits += 1
    first = size // 10 ** (digits - _KEPT)
    last = size % 10**_KEPT
    return f"{sign}{first}…{last:0{_KEPT}d} ({digits} digits)"


def written(value: object, read: Fraction | None = None) -> str:
    """Write anything the caller gave for a message, short.

    It is written as given while that takes at most 40 characters, as 0.5 or 1E+5000.
    Otherwise a number whose exact value is known, `read`, is written by that value, so a
    fraction keeps its bar; anything else keeps the ends of its text and says how long it
    is, or, if it cannot be written at all, as an int of more than 4300 digits cannot, is
    named by its type.
    """
    try:
        text: str | None = str(value)
    except (TypeError, ValueError):
        text = None
    if text is not None and len(text) <= _LONGEST_AS_GIVEN:
        return text
    if read is not None:
        return number(read)
    if text is None:
        return f"a {written(type(value).__name__)} that cannot be written"
    return f"{text[:_KEPT]}…{text[-_KEPT:]} ({len(text)} characters)"


def amount(count: int, unit: str, units: str | None = None) -> str:
    """Write a number of things for a message: 1 byte, 2 bytes, 1 entry, 2 entries.

    `units` is the plural, if it is not `unit` with an s.
    """
    if count == 1:
        return f"1 {unit}"
    return f"{number(count)} {units or unit + 's'}"
