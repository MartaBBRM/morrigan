from decimal import Decimal
from fractions import Fraction
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from morrigan import InvalidNumberError, Operations, Weights


class TestCountingOperations:
    def test_ternary_weights_add_subtract_or_skip(self) -> None:
        assert Weights(plus=3, zeros=5, minus=2).operations == Operations(
            additions=3, subtractions=2, multiplications=0, skipped=5, lookups=0
        )

    def test_ordinary_weights_multiply_and_add_each_one(self) -> None:
        assert Weights(plus=3, zeros=5, minus=2).dense_operations == Operations(
            additions=10, subtractions=0, multiplications=10, skipped=0, lookups=0
        )

    def test_refuses_a_negative_count(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Operations(additions=1, subtractions=0, multiplications=0, skipped=-2, lookups=0)

        assert str(caught.value) == "skipped must be zero or more, not -2"


_TWELVE = Weights(plus=3, zeros=5, minus=4)


class TestEnergy:
    def test_charges_additions_subtractions_and_multiplications(self) -> None:
        operations = Operations(
            additions=3, subtractions=2, multiplications=4, skipped=5, lookups=0
        )

        assert operations.energy(add=2, multiply=7) == 38

    def test_is_exact_for_costs_given_as_floats(self) -> None:
        operations = Operations(
            additions=10, subtractions=0, multiplications=0, skipped=0, lookups=0
        )

        assert operations.energy(add=0.1, multiply=0) == 10 * Fraction(0.1)

    @pytest.mark.parametrize(
        "add", [Fraction(7, 1000), Decimal("0.007")], ids=["Fraction", "Decimal"]
    )
    def test_takes_exact_costs(self, add: Any) -> None:
        operations = Operations(
            additions=1000, subtractions=0, multiplications=0, skipped=0, lookups=0
        )

        assert operations.energy(add=add, multiply=0) == 7

    @pytest.mark.parametrize(
        ("add", "multiply", "message"),
        [
            (-2, 1, "add must cost zero or more, not -2"),
            (1, -0.5, "multiply must cost zero or more, not -1/2"),
        ],
    )
    def test_refuses_a_negative_cost(self, add: Any, multiply: Any, message: str) -> None:
        operations = Operations(
            additions=1, subtractions=0, multiplications=1, skipped=0, lookups=0
        )

        with pytest.raises(InvalidNumberError) as caught:
            operations.energy(add=add, multiply=multiply)

        assert str(caught.value) == message

    def test_refuses_a_cost_with_no_exact_value(self) -> None:
        operations = Operations(
            additions=1, subtractions=0, multiplications=1, skipped=0, lookups=0
        )

        with pytest.raises(InvalidNumberError) as caught:
            operations.energy(add=float("nan"), multiply=1)

        assert str(caught.value) == "add must be a finite number, not nan"

    def test_refuses_a_cost_that_is_not_a_number(self) -> None:
        operations = Operations(
            additions=1, subtractions=0, multiplications=1, skipped=0, lookups=0
        )

        with pytest.raises(TypeError) as caught:
            operations.energy(add=1, multiply="0.3")  # type: ignore[arg-type]

        assert str(caught.value) == "multiply must be a number, not str"


_counts = st.integers(min_value=0, max_value=10**12)
_costs = st.fractions(min_value=0, max_value=100)


@given(_counts, _counts, _counts)
def test_every_ternary_weight_is_added_subtracted_or_skipped(
    plus: int, zeros: int, minus: int
) -> None:
    operations = Weights(plus=plus, zeros=zeros, minus=minus).operations

    assert (
        operations.additions + operations.subtractions + operations.skipped == plus + zeros + minus
    )


@given(_counts, _counts, _counts, _costs, _costs)
def test_ternary_weights_never_cost_more_than_ordinary_ones(
    plus: int, zeros: int, minus: int, add: Fraction, multiply: Fraction
) -> None:
    weights = Weights(plus=plus, zeros=zeros, minus=minus)

    ternary = weights.operations.energy(add=add, multiply=multiply)
    ordinary = weights.dense_operations.energy(add=add, multiply=multiply)

    assert ternary <= ordinary
