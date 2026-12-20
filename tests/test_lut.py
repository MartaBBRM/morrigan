# mypy: disable-error-code="call-arg, attr-defined"
import itertools
from fractions import Fraction
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from morrigan import InvalidNumberError, Operations, Tensor, Weights
from morrigan._weights import _table_additions

pytestmark = pytest.mark.xfail(
    strict=True, raises=(TypeError, AttributeError, NotImplementedError, AssertionError)
)

_TWELVE = Weights(plus=3, zeros=5, minus=4)


def _operations(additions: int, lookups: int) -> Operations:
    return Operations(
        additions=additions, subtractions=0, multiplications=0, skipped=0, lookups=lookups
    )


class TestLookups:
    def test_counts_no_lookups_unless_given(self) -> None:
        assert Operations(additions=1, subtractions=0, multiplications=0, skipped=0).lookups == 0

    def test_keeps_lookups_given(self) -> None:
        assert _operations(additions=1, lookups=3).lookups == 3

    @pytest.mark.parametrize(
        ("lookups", "error", "message"),
        [
            (-1, InvalidNumberError, "lookups must be zero or more, not -1"),
            (True, TypeError, "lookups must be a whole number, not a bool"),
            (1.0, TypeError, "lookups must be a whole number, not float"),
        ],
    )
    def test_refuses_lookups_that_are_not_a_count(
        self, lookups: Any, error: type[Exception], message: str
    ) -> None:
        with pytest.raises(error) as caught:
            _operations(additions=0, lookups=lookups)

        assert str(caught.value) == message


class TestEnergy:
    def test_prices_each_lookup_at_its_cost(self) -> None:
        operations = Operations(
            additions=2, subtractions=1, multiplications=4, skipped=9, lookups=5
        )

        assert operations.energy(add=1, multiply=10, lookup=Fraction(1, 2)) == Fraction(91, 2)

    def test_takes_a_lookup_of_no_cost_when_given(self) -> None:
        assert _operations(additions=2, lookups=5).energy(add=1, multiply=10, lookup=0) == 2

    def test_takes_a_lookup_cost_where_there_are_no_lookups(self) -> None:
        assert _operations(additions=2, lookups=0).energy(add=1, multiply=10, lookup=7) == 2

    def test_refuses_lookups_without_a_cost(self) -> None:
        with pytest.raises(TypeError) as caught:
            _operations(additions=2, lookups=1).energy(add=1, multiply=10)

        assert str(caught.value) == "these operations have lookups: give lookup, what one costs"

    def test_refuses_a_lookup_cost_below_zero(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            _operations(additions=2, lookups=1).energy(add=1, multiply=10, lookup=-1)

        assert str(caught.value) == "lookup must cost zero or more, not -1"


class TestLutOperations:
    def test_looks_up_each_group_of_each_output_once(self) -> None:
        # 3 outputs of 4 weights in groups of 2: 6 lookups, 2 tables of 2 additions.
        tensor = Tensor(_TWELVE, outputs=3, scaled_sums=3)

        assert tensor.lut_operations(weights_per_lookup=2) == _operations(10, 6)

    def test_looks_up_a_shorter_group_at_the_end_of_a_row(self) -> None:
        # Rows of 4 in groups of 3: one group of 3, whose table takes 10 additions, and
        # one of 1, whose table is the input itself.
        tensor = Tensor(_TWELVE, outputs=3, scaled_sums=3)

        assert tensor.lut_operations(weights_per_lookup=3) == _operations(16, 6)

    def test_builds_no_tables_for_groups_of_one(self) -> None:
        tensor = Tensor(_TWELVE, outputs=2, scaled_sums=2)

        assert tensor.lut_operations(weights_per_lookup=1) == _operations(12, 12)

    def test_takes_groups_longer_than_a_row_as_the_row(self) -> None:
        # One group of 6 for each of 2 rows: a table of (729 - 1) / 2 - 6 = 358 additions.
        tensor = Tensor(_TWELVE, outputs=2, scaled_sums=2)

        assert tensor.lut_operations(weights_per_lookup=16) == _operations(360, 2)

    def test_does_not_skip_zeros(self) -> None:
        tensor = Tensor(Weights(plus=0, zeros=12, minus=0), outputs=3, scaled_sums=0)

        assert tensor.lut_operations(weights_per_lookup=2) == _operations(10, 6)

    @pytest.mark.parametrize("outputs", [0, 3])
    def test_costs_nothing_without_weights(self, outputs: int) -> None:
        tensor = Tensor(Weights(plus=0, zeros=0, minus=0), outputs=outputs, scaled_sums=0)

        assert tensor.lut_operations(weights_per_lookup=2) == _operations(0, 0)

    @pytest.mark.parametrize(
        ("size", "message"),
        [
            (0, "weights_per_lookup must be from 1 to 16, not 0"),
            (17, "weights_per_lookup must be from 1 to 16, not 17"),
            (-1, "weights_per_lookup must be zero or more, not -1"),
        ],
    )
    def test_refuses_groups_out_of_bounds(self, size: int, message: str) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Tensor(_TWELVE, outputs=3, scaled_sums=3).lut_operations(weights_per_lookup=size)

        assert str(caught.value) == message

    def test_refuses_groups_that_are_not_a_count(self) -> None:
        with pytest.raises(TypeError) as caught:
            Tensor(_TWELVE, outputs=3, scaled_sums=3).lut_operations(weights_per_lookup=True)

        assert str(caught.value) == "weights_per_lookup must be a whole number, not a bool"


def _built_with_one_addition_each(size: int) -> int:
    """Build every sum of `size` signed inputs, up to sign, each from a smaller one.

    A sum is kept by its signs, the first one other than zero +1, as a kernel keeps half
    the table and subtracts for the other half. Each sum of two inputs or more is built
    from the one without its last input, which is kept, plus or minus that input.
    """
    built = {
        signs
        for signs in itertools.product((-1, 0, 1), repeat=size)
        if sum(map(abs, signs)) == 1 and 1 in signs
    }
    additions = 0
    for terms in range(2, size + 1):
        for signs in itertools.product((-1, 0, 1), repeat=size):
            nonzero = [at for at, sign in enumerate(signs) if sign]
            if len(nonzero) != terms or signs[nonzero[0]] != 1:
                continue
            smaller = list(signs)
            smaller[nonzero[-1]] = 0
            assert tuple(smaller) in built
            built.add(signs)
            additions += 1
    every = {s for s in itertools.product((-1, 0, 1), repeat=size) if any(s)}
    assert {s for s in every if s[next(i for i, x in enumerate(s) if x)] == 1} == built
    return additions


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5])
def test_builds_a_table_with_the_additions_counted(size: int) -> None:
    assert _table_additions(size) == _built_with_one_addition_each(size)


def test_counts_tables_of_two_and_three_as_in_the_papers() -> None:
    # Groups of 2: a + b and a - b. Groups of 3: 13 sums up to sign, 3 of them inputs.
    assert [_table_additions(size) for size in (0, 1, 2, 3)] == [0, 0, 2, 10]


@given(
    st.integers(min_value=1, max_value=20),
    st.integers(min_value=0, max_value=40),
    st.integers(min_value=1, max_value=5),
)
def test_counts_lookups_and_additions_for_any_shape(outputs: int, row: int, size: int) -> None:
    # Each row cut into groups one by one; each group's table built as above.
    groups = [len(range(start, min(start + size, row))) for start in range(0, row, size)]
    lookups = outputs * len(groups)
    tables = sum(_built_with_one_addition_each(group) for group in groups)
    tensor = Tensor(Weights(plus=0, zeros=outputs * row, minus=0), outputs=outputs, scaled_sums=0)

    assert tensor.lut_operations(weights_per_lookup=size) == _operations(lookups + tables, lookups)
