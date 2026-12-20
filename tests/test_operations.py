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
            additions=3, subtractions=2, multiplications=0, skipped=5
        )

    def test_ordinary_weights_multiply_and_add_each_one(self) -> None:
        assert Weights(plus=3, zeros=5, minus=2).dense_operations == Operations(
            additions=10, subtractions=0, multiplications=10, skipped=0
        )

    def test_refuses_a_negative_count(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Operations(additions=1, subtractions=0, multiplications=0, skipped=-2)

        assert str(caught.value) == "skipped must be zero or more, not -2"


_TWELVE = Weights(plus=3, zeros=5, minus=4)
_NONE = Weights(plus=0, zeros=0, minus=0)


class TestScaledOperations:
    def test_multiplies_each_output_by_one_scale_for_the_whole_tensor(self) -> None:
        # 3 outputs of 4 weights, one scale: each output's sum is scaled and added once.
        assert _TWELVE.scaled_operations(outputs=3, scales=1) == Operations(
            additions=6, subtractions=4, multiplications=3, skipped=5
        )

    def test_multiplies_each_group_of_a_row_by_its_own_scale(self) -> None:
        # 2 outputs of 6 weights, in 3 groups of 2: 6 scaled sums added to the outputs.
        assert _TWELVE.scaled_operations(outputs=2, scales=3) == Operations(
            additions=9, subtractions=4, multiplications=6, skipped=5
        )

    def test_scales_every_weight_alone_when_each_has_its_own_scale(self) -> None:
        assert _TWELVE.scaled_operations(outputs=1, scales=12) == Operations(
            additions=15, subtractions=4, multiplications=12, skipped=5
        )

    @pytest.mark.parametrize(
        ("weights", "outputs", "scales", "message"),
        [
            (_TWELVE, 1, 0, "scales must be one or more, not 0"),
            (_TWELVE, 0, 1, "cannot split 12 weights evenly into 0 outputs"),
            (_TWELVE, 5, 1, "cannot split 12 weights evenly into 5 outputs"),
            (
                Weights(plus=1, zeros=0, minus=0),
                2,
                1,
                "cannot split 1 weight evenly into 2 outputs",
            ),
            (_TWELVE, 3, 3, "cannot split rows of 4 weights evenly into 3 scales"),
            (_TWELVE, 12, 2, "cannot split rows of 1 weight evenly into 2 scales"),
            (_TWELVE, 12, 5, "cannot split rows of 1 weight evenly into 5 scales"),
            (_TWELVE, 4, 2, "cannot split rows of 3 weights evenly into 2 scales"),
            (_TWELVE, -1, 1, "outputs must be zero or more, not -1"),
        ],
    )
    def test_refuses_outputs_and_scales_that_do_not_fit_the_weights(
        self, weights: Weights, outputs: int, scales: int, message: str
    ) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            weights.scaled_operations(outputs=outputs, scales=scales)

        assert str(caught.value) == message

    @pytest.mark.parametrize(
        ("outputs", "scales", "message"),
        [
            (True, 1, "outputs must be a whole number, not a bool"),
            (3, 1.0, "scales must be a whole number, not float"),
        ],
    )
    def test_refuses_outputs_and_scales_that_are_not_counts(
        self, outputs: Any, scales: Any, message: str
    ) -> None:
        with pytest.raises(TypeError) as caught:
            _TWELVE.scaled_operations(outputs=outputs, scales=scales)

        assert str(caught.value) == message


@pytest.mark.xfail(strict=True, raises=NotImplementedError)
class TestScaleOperations:
    def test_multiplies_each_output_by_one_scale_for_the_whole_tensor(self) -> None:
        # 3 outputs of 4 weights, one scale: each output's sum is scaled and added once.
        assert _TWELVE.scale_operations(outputs=3, scales_per_row=1) == Operations(
            additions=3, subtractions=0, multiplications=3, skipped=0
        )

    def test_multiplies_each_group_of_a_row_by_its_own_scale(self) -> None:
        # 2 outputs of 6 weights, in 3 groups of 2: 6 scaled sums added to the outputs.
        assert _TWELVE.scale_operations(outputs=2, scales_per_row=3) == Operations(
            additions=6, subtractions=0, multiplications=6, skipped=0
        )

    def test_scales_every_weight_alone_when_each_has_its_own_scale(self) -> None:
        assert _TWELVE.scale_operations(outputs=1, scales_per_row=12) == Operations(
            additions=12, subtractions=0, multiplications=12, skipped=0
        )

    @pytest.mark.parametrize(
        ("weights", "outputs", "scales_per_row", "message"),
        [
            (_TWELVE, 0, 1, "outputs must be one or more, not 0"),
            (_TWELVE, 1, 0, "scales_per_row must be one or more, not 0"),
            (_TWELVE, -1, 1, "outputs must be zero or more, not -1"),
            (_TWELVE, 5, 1, "cannot split 12 weights evenly into 5 outputs"),
            (
                Weights(plus=1, zeros=0, minus=0),
                2,
                1,
                "cannot split 1 weight evenly into 2 outputs",
            ),
            (_TWELVE, 3, 3, "cannot split rows of 4 weights into 3 equal groups"),
            (_TWELVE, 4, 2, "cannot split rows of 3 weights into 2 equal groups"),
            (_TWELVE, 12, 2, "cannot split rows of 1 weight into 2 equal groups"),
            (_TWELVE, 1, 24, "cannot split rows of 12 weights into 24 equal groups"),
            (_NONE, 5, 7, "cannot split rows of 0 weights into 7 equal groups"),
            (_NONE, 1, 1, "cannot split rows of 0 weights into 1 equal group"),
        ],
    )
    def test_refuses_outputs_and_scales_that_do_not_fit_the_weights(
        self, weights: Weights, outputs: int, scales_per_row: int, message: str
    ) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            weights.scale_operations(outputs=outputs, scales_per_row=scales_per_row)

        assert str(caught.value) == message

    @pytest.mark.parametrize(
        ("outputs", "scales_per_row", "message"),
        [
            (True, 1, "outputs must be a whole number, not a bool"),
            (3, 1.0, "scales_per_row must be a whole number, not float"),
        ],
    )
    def test_refuses_outputs_and_scales_that_are_not_counts(
        self, outputs: Any, scales_per_row: Any, message: str
    ) -> None:
        with pytest.raises(TypeError) as caught:
            _TWELVE.scale_operations(outputs=outputs, scales_per_row=scales_per_row)

        assert str(caught.value) == message


class TestEnergy:
    def test_charges_additions_subtractions_and_multiplications(self) -> None:
        operations = Operations(additions=3, subtractions=2, multiplications=4, skipped=5)

        assert operations.energy(add=2, multiply=7) == 38

    def test_is_exact_for_costs_given_as_floats(self) -> None:
        operations = Operations(additions=10, subtractions=0, multiplications=0, skipped=0)

        assert operations.energy(add=0.1, multiply=0) == 10 * Fraction(0.1)

    @pytest.mark.parametrize(
        "add", [Fraction(7, 1000), Decimal("0.007")], ids=["Fraction", "Decimal"]
    )
    def test_takes_exact_costs(self, add: Any) -> None:
        operations = Operations(additions=1000, subtractions=0, multiplications=0, skipped=0)

        assert operations.energy(add=add, multiply=0) == 7

    @pytest.mark.parametrize(
        ("add", "multiply", "message"),
        [
            (-2, 1, "add must cost zero or more, not -2"),
            (1, -0.5, "multiply must cost zero or more, not -1/2"),
        ],
    )
    def test_refuses_a_negative_cost(self, add: Any, multiply: Any, message: str) -> None:
        operations = Operations(additions=1, subtractions=0, multiplications=1, skipped=0)

        with pytest.raises(InvalidNumberError) as caught:
            operations.energy(add=add, multiply=multiply)

        assert str(caught.value) == message

    def test_refuses_a_cost_with_no_exact_value(self) -> None:
        operations = Operations(additions=1, subtractions=0, multiplications=1, skipped=0)

        with pytest.raises(InvalidNumberError) as caught:
            operations.energy(add=float("nan"), multiply=1)

        assert str(caught.value) == "add must be a finite number, not nan"

    def test_refuses_a_cost_that_is_not_a_number(self) -> None:
        operations = Operations(additions=1, subtractions=0, multiplications=1, skipped=0)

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


@given(
    st.integers(min_value=1, max_value=50),
    st.integers(min_value=1, max_value=50),
    st.integers(min_value=1, max_value=50),
    st.data(),
)
def test_scales_add_one_multiplication_and_one_addition_each_and_no_more_than_dense(
    outputs: int, groups: int, group: int, data: st.DataObject
) -> None:
    count = outputs * groups * group
    zeros = data.draw(st.integers(min_value=0, max_value=count))
    plus = data.draw(st.integers(min_value=0, max_value=count - zeros))
    weights = Weights(plus=plus, zeros=zeros, minus=count - zeros - plus)

    scaled = weights.scaled_operations(outputs=outputs, scales=groups)
    plain = weights.operations

    assert scaled.multiplications == outputs * groups
    assert scaled.additions == plain.additions + outputs * groups
    assert (scaled.subtractions, scaled.skipped) == (plain.subtractions, plain.skipped)
    assert scaled.multiplications <= weights.dense_operations.multiplications


@pytest.mark.xfail(strict=True, raises=NotImplementedError)
@given(
    st.integers(min_value=1, max_value=50),
    st.integers(min_value=1, max_value=50),
    st.integers(min_value=1, max_value=50),
    st.data(),
)
def test_each_scale_costs_one_multiplication_and_one_addition_and_no_more_than_dense(
    outputs: int, groups: int, group: int, data: st.DataObject
) -> None:
    count = outputs * groups * group
    zeros = data.draw(st.integers(min_value=0, max_value=count))
    plus = data.draw(st.integers(min_value=0, max_value=count - zeros))
    weights = Weights(plus=plus, zeros=zeros, minus=count - zeros - plus)

    scales = weights.scale_operations(outputs=outputs, scales_per_row=groups)

    assert scales == Operations(
        additions=outputs * groups,
        subtractions=0,
        multiplications=outputs * groups,
        skipped=0,
    )
    assert scales.multiplications <= weights.dense_operations.multiplications
