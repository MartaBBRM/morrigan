"""Counting ternary weights stored as floats, as unpacked models keep them."""

from __future__ import annotations

import sys
from array import array
from collections import Counter
from typing import TYPE_CHECKING, NamedTuple

from morrigan._files import pieces
from morrigan._weights import Tensor, Weights

if TYPE_CHECKING:
    from typing import BinaryIO


class Floats(NamedTuple):
    """How a kind of float is stored: its size, and the bits of its sign and exponent."""

    size: int
    # The array typecode of an unsigned int of that size: each float is read as its bits.
    typecode: str
    sign: int
    # An exponent with all these bits set is infinity or NaN, never a weight.
    exponent: int


# The floats of safetensors, by dtype: IEEE 754 half and single precision, and bfloat16.
FLOATS = {
    "F16": Floats(size=2, typecode="H", sign=0x8000, exponent=0x7C00),
    "BF16": Floats(size=2, typecode="H", sign=0x8000, exponent=0x7F80),
    "F32": Floats(size=4, typecode="I", sign=0x8000_0000, exponent=0x7F80_0000),
}


class Matrix(NamedTuple):
    """A matrix of floats: its rows, the length of a row, and how its floats are stored."""

    rows: int
    row_length: int
    floats: Floats


def count_floats(
    file: BinaryIO, begin: int, matrix: Matrix, name: str, most_scales: int
) -> Tensor | None:
    """Count a matrix of floats as ternary weights, or return None if it holds none.

    The matrix holds ternary weights if every value is zero, of either sign, or plus or
    minus a scale, finite, and it has `most_scales` different scales at most. Each row is
    an output, and the sum of each scale's weights in a row is scaled once, so a row has
    as many scaled sums as scales: the fewest multiplications its values need. Reading
    stops at the first value that shows the matrix holds no ternary weights.
    """
    rows, row_length, floats = matrix
    plus = zeros = minus = sums = 0
    scales: set[int] = set()
    row_bytes = row_length * floats.size
    if not rows * row_bytes:
        return Tensor(Weights(plus=0, zeros=0, minus=0), outputs=rows, scaled_sums=0)
    for piece in pieces(file, begin, rows * row_bytes, name, row_bytes):
        values = array(floats.typecode)
        values.frombytes(piece)
        if sys.byteorder == "big":
            values.byteswap()
        for at in range(0, len(values), row_length):
            in_row: set[int] = set()
            for value, times in Counter(values[at : at + row_length]).items():
                magnitude = value & ~floats.sign
                if not magnitude:
                    zeros += times
                    continue
                if magnitude & floats.exponent == floats.exponent:
                    return None
                in_row.add(magnitude)
                if value & floats.sign:
                    minus += times
                else:
                    plus += times
            scales |= in_row
            if len(scales) > most_scales:
                return None
            sums += len(in_row)
    return Tensor(Weights(plus=plus, zeros=zeros, minus=minus), outputs=rows, scaled_sums=sums)
