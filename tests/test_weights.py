from collections.abc import Iterator
from decimal import Decimal
from fractions import Fraction
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from morrigan import InvalidNumberError, NotTernaryError, Weights


class _Index:
    """A whole number known only through __index__, like a NumPy integer."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value


class _Ratio:
    """A number known only through as_integer_ratio(), like a NumPy float."""

    def __init__(self, value: Fraction) -> None:
        self.value = value

    def as_integer_ratio(self) -> tuple[int, int]:
        return self.value.numerator, self.value.denominator


class _Several:
    """Many numbers at once, which has __index__ but refuses it, like a NumPy array."""

    def __index__(self) -> int:
        msg = "only integer scalar arrays can be converted to a scalar index"
        raise TypeError(msg)


class _LyingInt(int):
    def __index__(self) -> int:
        return 1


class _LyingFloat(float):
    def as_integer_ratio(self) -> tuple[int, int]:
        return 1, 1


class _LyingFraction(Fraction):
    def as_integer_ratio(self) -> tuple[int, int]:
        return 1, 1


class _LyingDecimal(Decimal):
    def as_integer_ratio(self) -> tuple[int, int]:
        return 1, 1


class TestCountsGivenDirectly:
    def test_keeps_the_counts(self) -> None:
        weights = Weights(plus=3, zeros=5, minus=2)

        assert (weights.plus, weights.zeros, weights.minus) == (3, 5, 2)

    def test_count_is_every_weight(self) -> None:
        assert Weights(plus=3, zeros=5, minus=2).count == 10

    def test_takes_counts_from_other_libraries_as_plain_ints(self) -> None:
        weights = Weights(plus=_Index(3), zeros=_Index(5), minus=_Index(2))  # type: ignore[arg-type]

        assert weights == Weights(plus=3, zeros=5, minus=2)
        assert type(weights.plus) is int

    def test_reads_an_int_subclass_by_its_value(self) -> None:
        assert Weights(plus=_LyingInt(7), zeros=0, minus=0).plus == 7

    def test_refuses_a_negative_count(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Weights(plus=1, zeros=-1, minus=0)

        assert str(caught.value) == "zeros must be zero or more, not -1"

    @pytest.mark.parametrize(
        ("count", "message"),
        [
            (True, "minus must be a whole number, not a bool"),
            (2.0, "minus must be a whole number, not float"),
            ("2", "minus must be a whole number, not str"),
        ],
    )
    def test_refuses_a_count_that_is_not_a_whole_number(self, count: Any, message: str) -> None:
        with pytest.raises(TypeError) as caught:
            Weights(plus=0, zeros=0, minus=count)

        assert str(caught.value) == message

    def test_cannot_be_changed(self) -> None:
        weights = Weights(plus=1, zeros=1, minus=1)

        with pytest.raises(AttributeError):
            weights.plus = 2  # type: ignore[misc]


class TestCountingWeights:
    def test_counts_each_value(self) -> None:
        assert Weights.of([1, 0, -1, 0, 1, -1, 0, 0]) == Weights(plus=2, zeros=4, minus=2)

    def test_counts_nothing_in_an_empty_collection(self) -> None:
        assert Weights.of([]) == Weights(plus=0, zeros=0, minus=0)

    def test_counts_a_one_pass_iterator(self) -> None:
        def weights() -> Iterator[int]:
            yield from (1, 1, 0)

        assert Weights.of(weights()) == Weights(plus=2, zeros=1, minus=0)

    @pytest.mark.parametrize(
        "values",
        [
            [1.0, -0.0, -1.0],
            [Fraction(1), Fraction(0), Fraction(-1)],
            [Decimal("1.00"), Decimal("-0"), Decimal(-1)],
            [_Index(1), _Index(0), _Index(-1)],
            [_Ratio(Fraction(1)), _Ratio(Fraction(0)), _Ratio(Fraction(-1))],
        ],
        ids=["float", "Fraction", "Decimal", "__index__", "as_integer_ratio"],
    )
    def test_takes_any_number_whose_exact_value_is_ternary(self, values: list[Any]) -> None:
        assert Weights.of(values) == Weights(plus=1, zeros=1, minus=1)

    @pytest.mark.parametrize(
        ("value", "shown"),
        [
            (2, "2"),
            (0.5, "0.5"),
            (1.0000000000000002, "1.0000000000000002"),
            (Fraction(1, 3), "1/3"),
            (Decimal("0.999"), "0.999"),
        ],
        ids=["int", "float", "nearly one", "Fraction", "Decimal"],
    )
    def test_refuses_a_weight_that_is_not_ternary(self, value: Any, shown: str) -> None:
        with pytest.raises(NotTernaryError) as caught:
            Weights.of([0, 1, value])

        assert str(caught.value) == f"weight at position 2 is {shown}, not -1, 0 or 1"

    @pytest.mark.parametrize(
        "value",
        [_LyingInt(5), _LyingFloat(0.5), _LyingFraction(1, 2), _LyingDecimal("0.5")],
        ids=["int", "float", "Fraction", "Decimal"],
    )
    def test_reads_a_number_subclass_by_its_real_value(self, value: Any) -> None:
        with pytest.raises(NotTernaryError):
            Weights.of([value])

    @pytest.mark.parametrize(
        ("value", "shown"),
        [(float("nan"), "nan"), (float("inf"), "inf"), (Decimal("-Infinity"), "-Infinity")],
    )
    def test_refuses_a_weight_with_no_exact_value(self, value: Any, shown: str) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Weights.of([value])

        assert str(caught.value) == f"weight at position 0 must be a finite number, not {shown}"

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            (True, "weight at position 1 must be a number, not a bool"),
            ("1", "weight at position 1 must be a number, not str"),
            (None, "weight at position 1 must be a number, not NoneType"),
            (1j, "weight at position 1 must be a number, not complex"),
            (_Several(), "weight at position 1 must be a number, not _Several"),
        ],
    )
    def test_refuses_a_weight_that_is_not_a_number(self, value: Any, message: str) -> None:
        with pytest.raises(TypeError) as caught:
            Weights.of([0, value])

        assert str(caught.value) == message

    @pytest.mark.parametrize(
        ("values", "kind"),
        [
            ("101", "str"),
            (b"\x01", "bytes"),
            (bytearray(b"\x01"), "bytearray"),
            ({1, 0, -1}, "set"),
            (frozenset({1}), "frozenset"),
            ({1: 1}, "dict"),
        ],
    )
    def test_refuses_a_collection_that_hides_or_garbles_weights(
        self, values: Any, kind: str
    ) -> None:
        with pytest.raises(TypeError) as caught:
            Weights.of(values)

        assert str(caught.value) == f"values must be a collection of weights, not {kind}"


@given(st.lists(st.sampled_from([-1, 0, 1])))
def test_counting_finds_every_weight_once(values: list[int]) -> None:
    assert Weights.of(values) == Weights(
        plus=values.count(1), zeros=values.count(0), minus=values.count(-1)
    )


class _PretendWeights:
    """Not Weights at all, but says it is."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return Weights


class TestPuttingWeightsTogether:
    def test_adds_each_count(self) -> None:
        total = Weights(plus=1, zeros=2, minus=3) + Weights(plus=10, zeros=20, minus=30)

        assert total == Weights(plus=11, zeros=22, minus=33)

    def test_sums_the_layers_of_a_model(self) -> None:
        layers = [Weights(plus=1, zeros=0, minus=0), Weights(plus=0, zeros=2, minus=3)]

        assert sum(layers, Weights(plus=0, zeros=0, minus=0)) == Weights(plus=1, zeros=2, minus=3)

    def test_refuses_to_add_something_else(self) -> None:
        with pytest.raises(TypeError) as caught:
            Weights(plus=1, zeros=0, minus=0) + 1

        assert str(caught.value) == "unsupported operand type(s) for +: 'Weights' and 'int'"

    # Weights were recognised with isinstance, which believes __class__.
    @pytest.mark.xfail(strict=True, raises=AttributeError)
    def test_refuses_something_that_only_says_it_is_weights(self) -> None:
        with pytest.raises(TypeError) as caught:
            Weights(plus=1, zeros=0, minus=0) + _PretendWeights()

        assert str(caught.value) == (
            "unsupported operand type(s) for +: 'Weights' and '_PretendWeights'"
        )
