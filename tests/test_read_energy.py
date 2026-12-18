from decimal import Decimal
from fractions import Fraction
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from morrigan import FIVE_PER_BYTE, TQ1_0, TWO_BITS, InvalidNumberError, Packing, Weights

pytestmark = pytest.mark.xfail(strict=True, raises=NotImplementedError)

_EIGHT = Weights(plus=2, zeros=4, minus=2)


class TestReadEnergy:
    def test_charges_every_bit_the_weights_take(self) -> None:
        # 8 weights at 2 bits take 16 bits.
        assert _EIGHT.read_energy(TWO_BITS, bit=3) == 48

    def test_charges_the_padding_of_a_last_partial_block(self) -> None:
        # 8 weights five to a byte take two bytes.
        assert _EIGHT.read_energy(FIVE_PER_BYTE, bit=1) == 16

    def test_charges_a_whole_block_of_a_gguf_type(self) -> None:
        # One block of TQ1_0, 54 bytes, holds up to 256 weights.
        assert _EIGHT.read_energy(TQ1_0, bit=1) == 432

    def test_reads_nothing_for_no_weights(self) -> None:
        assert Weights(plus=0, zeros=0, minus=0).read_energy(TWO_BITS, bit=5) == 0

    def test_is_free_when_a_bit_costs_nothing(self) -> None:
        assert _EIGHT.read_energy(TWO_BITS, bit=0) == 0

    def test_is_exact_for_a_cost_given_as_a_float(self) -> None:
        assert _EIGHT.read_energy(TWO_BITS, bit=0.1) == 16 * Fraction(0.1)

    @pytest.mark.parametrize("bit", [Fraction(1, 50), Decimal("0.02")], ids=["Fraction", "Decimal"])
    def test_takes_an_exact_cost(self, bit: Any) -> None:
        assert _EIGHT.read_energy(TWO_BITS, bit=bit) == Fraction(8, 25)

    @pytest.mark.parametrize(
        ("bit", "message"),
        [
            (-1, "bit must cost zero or more, not -1"),
            (-0.5, "bit must cost zero or more, not -1/2"),
        ],
    )
    def test_refuses_a_negative_cost(self, bit: Any, message: str) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            _EIGHT.read_energy(TWO_BITS, bit=bit)

        assert str(caught.value) == message

    def test_refuses_a_cost_with_no_exact_value(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            _EIGHT.read_energy(TWO_BITS, bit=float("inf"))

        assert str(caught.value) == "bit must be a finite number, not inf"

    def test_refuses_a_cost_that_is_not_a_number(self) -> None:
        with pytest.raises(TypeError) as caught:
            _EIGHT.read_energy(TWO_BITS, bit="20")  # type: ignore[arg-type]

        assert str(caught.value) == "bit must be a number, not str"

    def test_refuses_a_packing_that_is_not_a_packing(self) -> None:
        with pytest.raises(TypeError) as caught:
            _EIGHT.read_energy(2, bit=1)  # type: ignore[arg-type]

        assert str(caught.value) == "packing must be a Packing, not int"


_counts = st.integers(min_value=0, max_value=10**9)
_packings = st.sampled_from([TWO_BITS, FIVE_PER_BYTE, TQ1_0])


@given(_counts, _counts, _counts, _packings, st.fractions(min_value=0, max_value=100))
def test_costs_the_bits_of_the_packing_times_the_cost_of_a_bit(
    plus: int, zeros: int, minus: int, packing: Packing, bit: Fraction
) -> None:
    weights = Weights(plus=plus, zeros=zeros, minus=minus)

    assert weights.read_energy(packing, bit=bit) == weights.bits(packing) * bit


@given(_counts, _counts, _counts, _packings, st.fractions(min_value=0, max_value=100))
def test_no_packing_reads_fewer_bits_than_the_least(
    plus: int, zeros: int, minus: int, packing: Packing, bit: Fraction
) -> None:
    weights = Weights(plus=plus, zeros=zeros, minus=minus)

    assert weights.read_energy(packing, bit=bit) >= weights.least_bits * bit
