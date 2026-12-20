"""Words for messages."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fractions import Fraction


def amount(count: int, unit: str) -> str:
    """Write a number of things for a message: 1 byte, 2 bytes, 1 weight, 2 weights."""
    return f"1 {unit}" if count == 1 else f"{count} {unit}s"


def number(value: int | Fraction) -> str:
    """Write a whole number or a fraction for a message, however many digits it has."""
    raise NotImplementedError
