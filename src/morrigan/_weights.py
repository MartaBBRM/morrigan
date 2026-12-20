"""Counting ternary weights, and what storing and using them costs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from fractions import Fraction
from typing import Self

from morrigan._errors import InvalidNumberError, NotTernaryError
from morrigan._numbers import Number, exact, is_really, whole
from morrigan._packing import Packing, least_bits
from morrigan._words import amount, as_given, number

_TERNARY = {Fraction(-1): -1, Fraction(0): 0, Fraction(1): 1}


def _cost(value: Number, name: str) -> Fraction:
    """Read a cost the caller gives: an exact number of zero or more, in any unit."""
    cost = exact(value, name)
    if cost < 0:
        msg = f"{name} must cost zero or more, not {number(cost)}"
        raise InvalidNumberError(msg)
    return cost


@dataclass(frozen=True, slots=True)
class Operations:
    """What one pass of an input through some weights costs, counted operation by operation.

    Each output starts from zero and every weight adds its share to it: a weight of 1
    adds the input, -1 subtracts it and 0 is skipped. An ordinary weight multiplies the
    input and adds the product. Scaling the outputs afterwards is counted apart, by
    `Tensor.scale_operations`.

    Example:
        >>> Operations(additions=2, subtractions=1, multiplications=0, skipped=5)
        Operations(additions=2, subtractions=1, multiplications=0, skipped=5)

    """

    additions: int
    subtractions: int
    multiplications: int
    skipped: int

    def __post_init__(self) -> None:
        """Read every count as a whole number of zero or more."""
        for name in ("additions", "subtractions", "multiplications", "skipped"):
            object.__setattr__(self, name, whole(getattr(self, name), name))

    def energy(self, *, add: Number, multiply: Number) -> Fraction:
        """Return the energy of these operations, given what one of each costs.

        A subtraction costs what an addition does, and a skipped weight costs nothing.
        The costs are yours to give, in any unit; the result is in that unit, exactly.

        Example:
            >>> ops = Operations(additions=2, subtractions=1, multiplications=4, skipped=0)
            >>> ops.energy(add=1, multiply=10)
            Fraction(43, 1)

        """
        per_add = _cost(add, "add")
        per_multiply = _cost(multiply, "multiply")
        return (self.additions + self.subtractions) * per_add + self.multiplications * per_multiply


@dataclass(frozen=True, slots=True)
class Weights:
    """Ternary weights, known by how many are 1, 0 and -1.

    For a large model, count them with your own tools and give the counts; for a few, let
    `Weights.of` count them.

    Example:
        >>> Weights(plus=2, zeros=4, minus=2)
        Weights(plus=2, zeros=4, minus=2)

    """

    plus: int
    zeros: int
    minus: int

    def __post_init__(self) -> None:
        """Read every count as a whole number of zero or more."""
        for name in ("plus", "zeros", "minus"):
            object.__setattr__(self, name, whole(getattr(self, name), name))

    @classmethod
    def of(cls, values: Iterable[Number]) -> Self:
        """Count the weights in `values`, each exactly -1, 0 or 1.

        Any number whose exact value is -1, 0 or 1 is taken, so 1.0 or a NumPy integer
        counts as 1, while 0.5 is refused. A NumPy array is taken once flattened with
        ``ravel()``: its rows are arrays, not numbers. Order does not matter, but every
        weight does, so a set or a mapping, which would merge or hide them, is refused.

        Example:
            >>> Weights.of([1, 0, -1, 0, 1, -1, 0, 0])
            Weights(plus=2, zeros=4, minus=2)

        """
        # isinstance, which believes __class__, is enough here: it can only refuse more.
        if isinstance(values, (str, bytes, bytearray, AbstractSet, Mapping)):
            msg = f"values must be a collection of weights, not {type(values).__name__}"
            raise TypeError(msg)
        counts = {-1: 0, 0: 0, 1: 0}
        for position, value in enumerate(values):
            name = f"weight at position {position}"
            read = exact(value, name)
            weight = _TERNARY.get(read)
            if weight is None:
                msg = f"{name} is {as_given(value, read)}, not -1, 0 or 1"
                raise NotTernaryError(msg)
            counts[weight] += 1
        return cls(plus=counts[1], zeros=counts[0], minus=counts[-1])

    def __add__(self, other: object) -> Weights:
        """Put two sets of weights together, such as two layers of a model.

        Example:
            >>> Weights(plus=1, zeros=2, minus=3) + Weights(plus=10, zeros=20, minus=30)
            Weights(plus=11, zeros=22, minus=33)

        """
        if not is_really(other, Weights):
            return NotImplemented
        return Weights(
            plus=self.plus + other.plus,
            zeros=self.zeros + other.zeros,
            minus=self.minus + other.minus,
        )

    @property
    def count(self) -> int:
        """How many weights there are.

        Example:
            >>> Weights(plus=2, zeros=4, minus=2).count
            8

        """
        return self.plus + self.zeros + self.minus

    @property
    def least_bits(self) -> int:
        """The fewest bits any way of storing these weights can use.

        Example:
            >>> Weights(plus=2, zeros=1, minus=2).least_bits
            8

        """
        return least_bits(self.count)

    def bits(self, packing: Packing) -> int:
        """Return how many bits these weights take when stored as `packing`.

        Example:
            >>> from morrigan import FIVE_PER_BYTE
            >>> Weights(plus=2, zeros=4, minus=2).bits(FIVE_PER_BYTE)
            16

        """
        if not is_really(packing, Packing):
            msg = f"packing must be a Packing, not {type(packing).__name__}"
            raise TypeError(msg)
        return packing.bits_for(self.count)

    def read_energy(self, packing: Packing, *, bit: Number) -> Fraction:
        """Return the energy of reading these weights once, stored as `packing`.

        When a model answers one input at a time and its weights do not fit in a cache,
        every weight comes from memory once for each input; inputs in a batch share one
        read. Give what reading one bit costs from that memory, in any unit; the result is
        in that unit, exactly.

        Example:
            >>> from morrigan import TWO_BITS
            >>> Weights(plus=2, zeros=4, minus=2).read_energy(TWO_BITS, bit=3)
            Fraction(48, 1)

        """
        return self.bits(packing) * _cost(bit, "bit")

    @property
    def operations(self) -> Operations:
        """What one input costs to pass through these weights.

        Example:
            >>> Weights(plus=2, zeros=4, minus=2).operations
            Operations(additions=2, subtractions=2, multiplications=0, skipped=4)

        """
        return Operations(
            additions=self.plus, subtractions=self.minus, multiplications=0, skipped=self.zeros
        )

    @property
    def dense_operations(self) -> Operations:
        """What one input would cost to pass through as many ordinary weights.

        Example:
            >>> Weights(plus=2, zeros=4, minus=2).dense_operations
            Operations(additions=8, subtractions=0, multiplications=8, skipped=0)

        """
        return Operations(
            additions=self.count, subtractions=0, multiplications=self.count, skipped=0
        )


@dataclass(frozen=True, slots=True)
class Tensor:
    """Ternary weights with their shape: how many outputs they feed, and how many sums are scaled.

    Ternary weights are -1, 0 or 1 times a scale. The weights are `outputs` rows, one for
    each output, and the weights of a row that share a scale are summed, then the sum is
    multiplied by the scale: `scaled_sums` counts those sums, for all the rows. One scale
    for the whole tensor still scales the sum of every output, so `scaled_sums` is
    `outputs`; one scale for every 128 weights of a row makes it the number of weights
    divided by 128. Each scaled sum holds one weight or more, and weights other than zero
    are in one. `read_safetensors` and `read_gguf` give a Tensor for each tensor they
    count, its shape and scaled sums read from the file; for weights counted another way,
    give them yourself.

    Example:
        >>> tensor = Tensor(Weights(plus=2, zeros=4, minus=2), outputs=2, scaled_sums=4)
        >>> tensor.weights.operations
        Operations(additions=2, subtractions=2, multiplications=0, skipped=4)
        >>> tensor.scale_operations()
        Operations(additions=4, subtractions=0, multiplications=4, skipped=0)

    """

    weights: Weights
    outputs: int
    scaled_sums: int

    def __post_init__(self) -> None:
        """Check that the weights split evenly into the outputs, and the scaled sums fit them."""
        if not is_really(self.weights, Weights):
            msg = f"weights must be Weights, not {type(self.weights).__name__}"
            raise TypeError(msg)
        outputs = whole(self.outputs, "outputs")
        sums = whole(self.scaled_sums, "scaled_sums")
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "scaled_sums", sums)
        count = self.weights.count
        if outputs:
            if count % outputs:
                msg = (
                    f"cannot split {amount(count, 'weight')} evenly"
                    f" into {amount(outputs, 'output')}"
                )
                raise InvalidNumberError(msg)
        elif count:
            msg = f"cannot split {amount(count, 'weight')} into 0 outputs"
            raise InvalidNumberError(msg)
        if sums > count:
            msg = f"{amount(count, 'weight')} cannot make {amount(sums, 'scaled sum')}"
            raise InvalidNumberError(msg)
        if not sums and self.weights.zeros < count:
            msg = "weights other than zero need a scaled sum"
            raise InvalidNumberError(msg)

    def lut_operations(self, *, weights_per_lookup: int) -> Operations:
        """Return what one input costs through a kernel that looks sums up in tables."""
        raise NotImplementedError

    def scale_operations(self) -> Operations:
        """Return what the scales of this tensor cost for one input.

        Each scaled sum is multiplied by its scale and added to its output, which starts
        from zero: one multiplication and one addition for each, on top of the operations
        of the weights themselves.
        """
        return Operations(
            additions=self.scaled_sums,
            subtractions=0,
            multiplications=self.scaled_sums,
            skipped=0,
        )


def _table_additions(size: int) -> int:
    """Give the fewest additions that build a table of every sum of `size` signed inputs."""
    raise NotImplementedError
