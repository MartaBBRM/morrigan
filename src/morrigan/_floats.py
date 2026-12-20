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


# Values are tallied this many at a time.
_PART = 1 << 16

# The most scales a matrix may be allowed. Without a bound, a large limit would let an
# ordinary matrix of millions of different values be read whole and its sets of scales
# grow with it. This one keeps them small, and is no real bound for 16-bit floats: they
# hold fewer than 32,768 different finite magnitudes, so any matrix of them fits, even
# weights unpacked from a format with a scale for every few weights.
MOST_SCALES = 1 << 16

# Each byte with its top bit cleared, for clearing the signs of many floats at once.
_WITHOUT_TOP_BIT = bytes(byte & 0x7F for byte in range(256))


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
    stops as soon as the values show the matrix holds no ternary weights, and takes the
    same memory however long its rows are.
    """
    rows, row_length, floats = matrix
    if not rows * row_length:
        return Tensor(Weights(plus=0, zeros=0, minus=0), outputs=rows, scaled_sums=0)
    tally = _Tally(floats)
    sums = _ScaledSums(row_length)
    for piece in pieces(file, begin, rows * row_length * floats.size, name, floats.size):
        values = _read(piece, floats)
        # Tallied a part at a time, so that a part of many different values, in a matrix
        # that is no ternary weights, never makes a large tally.
        for start in range(0, len(values), _PART):
            tally.add(values[start : start + _PART])
            if not tally.holds_weights(most_scales):
                return None
        # Every magnitude is now one of a few, so the rows can be gathered as sets of them.
        sums.add(_read(_without_signs(piece, floats), floats))
    return Tensor(tally.weights(), outputs=rows, scaled_sums=sums.count)


class _Tally:
    """The weights and scales of the values seen so far."""

    def __init__(self, floats: Floats) -> None:
        self.floats = floats
        self.plus = self.zeros = self.minus = 0
        # The magnitude of every value other than zero: infinity and NaN among them.
        self.scales: set[int] = set()

    def add(self, values: array[int]) -> None:
        """Tally more values, given as the bits of floats."""
        for value, times in Counter(values).items():
            magnitude = value & ~self.floats.sign
            if not magnitude:
                self.zeros += times
                continue
            self.scales.add(magnitude)
            if value & self.floats.sign:
                self.minus += times
            else:
                self.plus += times

    def holds_weights(self, most_scales: int) -> bool:
        """Tell whether the values seen so far can be ternary weights: few scales, all finite."""
        exponent = self.floats.exponent
        return len(self.scales) <= most_scales and all(
            scale & exponent != exponent for scale in self.scales
        )

    def weights(self) -> Weights:
        """Give the weights tallied."""
        return Weights(plus=self.plus, zeros=self.zeros, minus=self.minus)


class _ScaledSums:
    """The scaled sums of the rows seen so far: one for each scale in each row."""

    def __init__(self, row_length: int) -> None:
        self.row_length = row_length
        self.count = 0
        self.in_row: set[int] = set()
        self.left_in_row = row_length

    def add(self, magnitudes: array[int]) -> None:
        """Gather more magnitudes, which carry on the rows from where the last ones ended."""
        at = 0
        while at < len(magnitudes):
            taken = min(self.left_in_row, len(magnitudes) - at)
            self.in_row.update(magnitudes[at : at + taken])
            at += taken
            self.left_in_row -= taken
            if not self.left_in_row:
                # Zero is no scale: a row of zeros has no scaled sum.
                self.in_row.discard(0)
                self.count += len(self.in_row)
                self.in_row.clear()
                self.left_in_row = self.row_length


def _read(raw: bytes, floats: Floats) -> array[int]:
    """Read little-endian floats as the unsigned ints of their bits."""
    values = array(floats.typecode)
    values.frombytes(raw)
    if sys.byteorder == "big":
        values.byteswap()
    return values


def _without_signs(raw: bytes, floats: Floats) -> bytes:
    """Clear the sign of every little-endian float, which sits in the top bit of its last byte."""
    cleared = bytearray(raw)
    last = floats.size - 1
    cleared[last :: floats.size] = raw[last :: floats.size].translate(_WITHOUT_TOP_BIT)
    return bytes(cleared)
