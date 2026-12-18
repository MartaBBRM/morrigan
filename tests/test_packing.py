import sys
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

import morrigan._packing
from morrigan import (
    FIVE_PER_BYTE,
    FLOAT16,
    FLOAT32,
    INT8,
    PTQ1_0,
    TQ1_0,
    TQ2_0,
    TWO_BITS,
    InvalidNumberError,
    Packing,
    Weights,
    least_bits,
)


class TestLeastBits:
    @pytest.mark.parametrize(
        ("count", "bits"),
        [(0, 0), (1, 2), (2, 4), (3, 5), (5, 8), (41, 65), (53, 85), (256, 406)],
    )
    def test_is_the_fewest_bits_with_room_for_every_value(self, count: int, bits: int) -> None:
        assert least_bits(count) == bits

    @pytest.mark.parametrize(
        ("count", "bits"),
        [
            (10**9, 1_584_962_501),
            (10**12, 1_584_962_500_722),
            (10**30, 1_584_962_500_721_156_181_453_738_943_948),
        ],
    )
    def test_is_exact_for_counts_too_large_to_raise_three_to(self, count: int, bits: int) -> None:
        assert least_bits(count) == bits

    @pytest.mark.usefixtures("int_digits_limit")
    def test_is_exact_for_counts_too_long_to_write_out_in_decimal(self) -> None:
        count = 10**700
        sys.set_int_max_str_digits(0)
        expected = least_bits(count)
        sys.set_int_max_str_digits(640)

        assert least_bits(count) == expected

    @pytest.mark.usefixtures("strict_decimals")
    def test_ignores_the_callers_decimal_context(self) -> None:
        assert least_bits(10**12) == 1_584_962_500_722

    @pytest.mark.usefixtures("strict_default_decimals")
    def test_ignores_the_default_decimal_context(self) -> None:
        assert least_bits(41) == 65

    def test_asks_for_more_digits_until_the_bounds_agree(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = morrigan._packing._log2_3_between  # noqa: SLF001
        asked = []

        def vague_at_first(digits: int) -> tuple[Fraction, Fraction]:
            asked.append(digits)
            return (Fraction(1), Fraction(2)) if len(asked) < 3 else real(digits)

        monkeypatch.setattr(morrigan._packing, "_log2_3_between", vague_at_first)  # noqa: SLF001

        assert least_bits(5) == 8
        # 5 has 3 bits; 20 spare digits at first, and 20 more each time.
        assert asked == [23, 43, 63]

    def test_is_the_same_through_weights(self) -> None:
        assert Weights(plus=2, zeros=1, minus=2).least_bits == 8

    def test_refuses_a_negative_count(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            least_bits(-1)

        assert str(caught.value) == "count must be zero or more, not -1"


@pytest.mark.parametrize("digits", [3, 4, 5, 6])
def test_log2_3_lies_between_its_bounds(digits: int) -> None:
    low, high = morrigan._packing._log2_3_between(digits)  # noqa: SLF001

    # a/b < log2(3) exactly when 2**a < 3**b, which whole numbers can check.
    assert 2**low.numerator < 3**low.denominator
    assert 2**high.numerator > 3**high.denominator


@pytest.mark.parametrize("digits", [3, 4, 5, 6])
def test_log2_3_bounds_are_ten_units_of_the_last_digit_either_side(digits: int) -> None:
    low, high = morrigan._packing._log2_3_between(digits)  # noqa: SLF001

    assert high - low == Fraction(2, 10 ** (digits - 2))


@given(st.integers(min_value=1, max_value=3000))
def test_least_bits_is_the_bit_length_of_the_largest_value(count: int) -> None:
    assert least_bits(count) == (3**count - 1).bit_length()


class _PretendPacking:
    """Not a Packing at all, but says it is."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return Packing


class TestPacking:
    @pytest.mark.parametrize(
        ("packing", "weights", "bits"),
        [
            (TWO_BITS, 4, 8),
            (FIVE_PER_BYTE, 5, 8),
            (TQ1_0, 256, 432),
            (PTQ1_0, 128, 224),
            (TQ2_0, 256, 528),
            (INT8, 1, 8),
            (FLOAT16, 1, 16),
            (FLOAT32, 1, 32),
        ],
        ids=lambda value: value.name if isinstance(value, Packing) else str(value),
    )
    def test_known_packings_have_their_published_sizes(
        self, packing: Packing, weights: int, bits: int
    ) -> None:
        assert (packing.weights, packing.bits) == (weights, bits)

    def test_a_full_block_takes_its_bits(self) -> None:
        assert TQ1_0.bits_for(512) == 864

    def test_a_partial_last_block_takes_a_whole_block(self) -> None:
        assert FIVE_PER_BYTE.bits_for(11) == 24

    def test_ptq1_0_is_named_for_its_gguf_type(self) -> None:
        assert PTQ1_0.name == "PTQ1_0"

    # Red until morrigan has Q2_0 and PQ2_0: looked up by name, so that their absence
    # fails the test rather than the import of the whole module.
    @pytest.mark.xfail(strict=True, raises=KeyError)
    @pytest.mark.parametrize(("name", "weights", "bits"), [("Q2_0", 64, 144), ("PQ2_0", 128, 272)])
    def test_two_bit_gguf_types_have_their_published_sizes(
        self, name: str, weights: int, bits: int
    ) -> None:
        packing = vars(morrigan)[name]

        assert (packing.name, packing.weights, packing.bits) == (name, weights, bits)

    @pytest.mark.parametrize(("count", "bits"), [(1, 224), (128, 224), (129, 448), (256, 448)])
    def test_ptq1_0_takes_whole_blocks_of_28_bytes(self, count: int, bits: int) -> None:
        assert PTQ1_0.bits_for(count) == bits

    def test_no_weights_take_no_bits(self) -> None:
        assert TQ2_0.bits_for(0) == 0

    def test_weights_report_the_bits_of_a_packing(self) -> None:
        assert Weights(plus=3, zeros=0, minus=3).bits(TWO_BITS) == 16

    def test_refuses_a_block_too_small_for_its_weights(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Packing("too tight", weights=5, bits=7)

        assert str(caught.value) == "7 bits cannot hold 5 ternary weights, which need at least 8"

    def test_takes_a_block_with_exactly_enough_bits(self) -> None:
        assert Packing("tight", weights=41, bits=65).bits_for(41) == 65

    def test_refuses_a_negative_number_of_weights(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Packing("backwards", weights=-5, bits=8)

        assert str(caught.value) == "weights must be zero or more, not -5"

    def test_refuses_to_size_a_negative_number_of_weights(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            TQ1_0.bits_for(-1)

        assert str(caught.value) == "count must be zero or more, not -1"

    def test_refuses_a_block_of_no_weights(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Packing("empty", weights=0, bits=8)

        assert str(caught.value) == "weights must be 1 or more, not 0"

    def test_refuses_a_name_that_is_not_text(self) -> None:
        with pytest.raises(TypeError) as caught:
            Packing(5, weights=5, bits=8)  # type: ignore[arg-type]

        assert str(caught.value) == "name must be a str, not int"

    def test_refuses_sizes_that_are_not_whole_numbers(self) -> None:
        with pytest.raises(TypeError) as caught:
            Packing("halves", weights=5, bits=8.5)  # type: ignore[arg-type]

        assert str(caught.value) == "bits must be a whole number, not float"

    def test_refuses_something_that_only_says_it_is_a_packing(self) -> None:
        with pytest.raises(TypeError) as caught:
            Weights(plus=1, zeros=0, minus=0).bits(_PretendPacking())  # type: ignore[arg-type]

        assert str(caught.value) == "packing must be a Packing, not _PretendPacking"

    def test_refuses_something_else_in_place_of_a_packing(self) -> None:
        with pytest.raises(TypeError) as caught:
            Weights(plus=1, zeros=0, minus=0).bits(8)  # type: ignore[arg-type]

        assert str(caught.value) == "packing must be a Packing, not int"


@given(
    st.integers(min_value=0, max_value=10_000),
    st.sampled_from([TWO_BITS, FIVE_PER_BYTE, TQ1_0, PTQ1_0, TQ2_0, INT8, FLOAT16, FLOAT32]),
)
def test_no_packing_beats_the_least_bits(count: int, packing: Packing) -> None:
    assert packing.bits_for(count) >= least_bits(count)
