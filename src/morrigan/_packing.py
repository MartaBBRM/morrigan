"""Ways of storing ternary weights as bits, and the fewest bits any way can use."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from typing import SupportsIndex

from morrigan._errors import InvalidNumberError
from morrigan._numbers import whole
from morrigan._words import amount, number

# Digits of log2(3) beyond those of the count, and how many more each undecided try adds.
_SPARE_DIGITS = 20


def _log2_3_between(digits: int) -> tuple[Fraction, Fraction]:
    """Return a lower and an upper bound of log2(3), worked out to `digits` digits.

    Decimal's ln is correctly rounded and the division adds one more rounding, so the
    quotient is within three units of its last digit, or about four if ln(2) loses a
    digit as a subnormal (see below). Ten units either side cover that, and the bounds
    are exact Fractions, so nothing that uses them rounds again.
    """
    # A Context takes every field it is not given from decimal.DefaultContext, which
    # anyone can change. Of those fields only the traps could change the outcome here, by
    # refusing to round, so there are none. Any rounding mode stays within one unit of
    # the last digit, which the slack covers. In the narrowest exponents a context can
    # have (Emin = 0), ln(2) = 0.69... is a subnormal and loses one digit; the slack
    # covers that too. The tests try the narrowest.
    exact_enough = Context(prec=digits, traps=[])
    with localcontext(exact_enough):
        log2_3 = Fraction(Decimal(3).ln() / Decimal(2).ln())
    slack = Fraction(1, 10 ** (digits - 2))
    return log2_3 - slack, log2_3 + slack


def least_bits(count: SupportsIndex) -> int:
    """Return the fewest bits that can hold any `count` ternary weights.

    `count` weights can take 3**count different values, so they need the smallest k with
    2**k >= 3**count. No power of 2 equals a power of 3, so for one weight or more that is
    the whole number just above count * log2(3), about 1.585 bits a weight.

    Example:
        >>> least_bits(5)
        8
        >>> least_bits(41)
        65
        >>> least_bits(1_000_000_000)
        1584962501

    """
    weights = whole(count, "count")
    if weights == 0:
        return 0
    # The exact answer, (3**weights - 1).bit_length(), needs 3**weights, which has
    # billions of digits for a large model. Bounds of log2(3) give the whole part of
    # weights * log2(3) exactly whenever both bounds agree on it. log2(3) is irrational,
    # so more digits always settle it in the end.
    # The count has no more decimal digits than bits, and bit_length never writes it
    # out, which could exceed Python's limit on int-to-str conversion. A few digits too
    # many only cost a little precision.
    digits = weights.bit_length() + _SPARE_DIGITS
    while True:
        low, high = _log2_3_between(digits)
        whole_part = math.floor(weights * low)
        if whole_part == math.floor(weights * high):
            return whole_part + 1
        digits += _SPARE_DIGITS


@dataclass(frozen=True, slots=True)
class Packing:
    """A way of storing weights: blocks of `weights` weights in `bits` bits each.

    The last block is stored whole even if fewer weights are left for it, so `bits` is
    the true size of every block, padding and any shared scale included.

    Example:
        >>> Packing("5 per byte", weights=5, bits=8)
        Packing(name='5 per byte', weights=5, bits=8)

    """

    name: str
    weights: int
    bits: int

    def __post_init__(self) -> None:
        """Check that a block has room for every value its weights can take."""
        # The name is only a label, so isinstance is enough: nothing breaks if it lies.
        if not isinstance(self.name, str):
            msg = f"name must be a str, not {type(self.name).__name__}"
            raise TypeError(msg)
        object.__setattr__(self, "weights", whole(self.weights, "weights"))
        object.__setattr__(self, "bits", whole(self.bits, "bits"))
        if self.weights == 0:
            msg = "weights must be 1 or more, not 0"
            raise InvalidNumberError(msg)
        needed = least_bits(self.weights)
        if self.bits < needed:
            msg = (
                f"{amount(self.bits, 'bit')} cannot hold"
                f" {amount(self.weights, 'ternary weight')},"
                f" which {'needs' if self.weights == 1 else 'need'} at least {number(needed)}"
            )
            raise InvalidNumberError(msg)

    def bits_for(self, count: SupportsIndex) -> int:
        """Return how many bits `count` weights take in this packing.

        Example:
            >>> Packing("5 per byte", weights=5, bits=8).bits_for(11)
            24

        """
        weights = whole(count, "count")
        blocks = -(-weights // self.weights)
        return blocks * self.bits


TWO_BITS = Packing("2 bits per weight", weights=4, bits=8)
"""Each weight in 2 bits, four in a byte: simple and quick to unpack, one value unused."""

FIVE_PER_BYTE = Packing("5 per byte", weights=5, bits=8)
"""Five weights as one base-3 number in a byte: 3**5 = 243 values fit in 256."""

TQ1_0 = Packing("TQ1_0", weights=256, bits=432)
"""The GGUF ternary type TQ1_0, 1.6875 bits a weight.

A block of 256 weights: 240 of them five to a byte (48 bytes), the last 16 four to a
byte (4 bytes), and a 16-bit scale shared by the block (2 bytes).
"""

PTQ1_0 = Packing("PTQ1_0", weights=128, bits=224)
"""The GGUF ternary type PTQ1_0, 1.75 bits a weight.

TQ1_0's packing in blocks of 128 weights: 120 of them five to a byte (24 bytes), the last
8 four to a byte (2 bytes), and a 16-bit scale shared by the block (2 bytes).
"""

TQ2_0 = Packing("TQ2_0", weights=256, bits=528)
"""The GGUF ternary type TQ2_0, 2.0625 bits a weight.

A block of 256 weights at 2 bits each (64 bytes) and a 16-bit scale (2 bytes).
"""

Q2_0 = Packing("Q2_0", weights=64, bits=144)
"""The GGUF type Q2_0, 2.25 bits a weight.

A 16-bit scale, then 64 weights at 2 bits each (16 bytes). Its fourth code stands for 2,
which ternary weights never use. llama.cpp's own quantizer scales each block by its
largest weight, so it never writes that code: any model it stores in Q2_0 holds only
-1, 0 and 1, whether or not it was trained to.
"""

PQ2_0 = Packing("PQ2_0", weights=128, bits=272)
"""The GGUF type PQ2_0, 2.125 bits a weight: Q2_0's packing in blocks of 128 weights."""

INT8 = Packing("int8", weights=1, bits=8)
"""One 8-bit integer a weight."""

FLOAT16 = Packing("float16", weights=1, bits=16)
"""One 16-bit float a weight, as in an ordinary model stored at half precision."""

FLOAT32 = Packing("float32", weights=1, bits=32)
"""One 32-bit float a weight."""
