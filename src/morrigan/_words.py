"""Words for messages."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fractions import Fraction

# A whole number of more digits than this is shown by its first and last few, and how many
# digits it has: Python will not write out more than 4300, and a message stays short.
_MOST_DIGITS = 20
_KEPT = 8
# A number written as it was given is written by its value instead past this length.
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


def written(value: object) -> str:
    """Write anything the caller gave for a message, cut short if it is long.

    A long text keeps its first and last characters and says how many it has. Something
    that cannot be written at all, as an int of more than 4300 digits cannot, is named by
    its type.
    """
    try:
        text = str(value)
    except ValueError:
        return f"a {written(type(value).__name__)} that cannot be written"
    if len(text) <= _LONGEST_AS_GIVEN:
        return text
    return f"{text[:_KEPT]}…{text[-_KEPT:]} ({len(text)} characters)"


def as_given(value: object, read: Fraction) -> str:
    """Write a number from the caller as it was given, as 0.5 or 1E+5000, if that is short.

    `read` is its exact value, written instead when the number cannot be written out, as
    a whole number of more than 4300 digits, or proxy of one, cannot, or when it would be
    long, as a Decimal of thousands of digits would.
    """
    try:
        text = str(value)
    except ValueError:
        return number(read)
    return text if len(text) <= _LONGEST_AS_GIVEN else number(read)


def amount(count: int, unit: str, units: str | None = None) -> str:
    """Write a number of things for a message: 1 byte, 2 bytes, 1 entry, 2 entries.

    `units` is the plural, if it is not `unit` with an s.
    """
    if count == 1:
        return f"1 {unit}"
    return f"{number(count)} {units or unit + 's'}"
