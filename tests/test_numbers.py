"""How morrigan reads a number: a subclass through its base type, a proxy through itself."""

from decimal import Decimal
from fractions import Fraction
from operator import index
from typing import Any

import pytest

from morrigan import InvalidNumberError, NotTernaryError, Operations, Weights


class _Proxy:
    """Stands in for a number, as wrapt and lazy-object-proxy do: it reports the class of
    the number and passes everything on to it."""

    def __init__(self, wrapped: float | Fraction | Decimal) -> None:
        self.wrapped = wrapped

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self.wrapped)

    def __getattr__(self, name: str) -> object:
        return getattr(self.wrapped, name)

    def __index__(self) -> int:
        return index(self.wrapped)  # type: ignore[arg-type]

    def as_integer_ratio(self) -> tuple[int, int]:
        return self.wrapped.as_integer_ratio()


class _PretendFloat:
    """Not a number at all, but says it is a float."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return float


class _PretendInt:
    """Not a number at all, but says it is an int."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return int


class _DisguisedFloat(float):
    """A float that hides its own class and claims to be the whole number 1."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return int

    def __index__(self) -> int:
        return 1

    def as_integer_ratio(self) -> tuple[int, int]:
        return (1, 1)


@pytest.mark.parametrize(
    "one",
    [
        pytest.param(1.0, id="float"),
        pytest.param(Fraction(1), id="Fraction"),
        pytest.param(Decimal(1), id="Decimal"),
        pytest.param(1, id="int"),
    ],
)
def test_a_proxy_of_a_weight_is_read_through_itself(one: Any) -> None:
    assert Weights.of([_Proxy(one), 0]) == Weights(plus=1, zeros=1, minus=0)


@pytest.mark.parametrize(
    "cost",
    [
        pytest.param(0.5, id="float"),
        pytest.param(Fraction(1, 2), id="Fraction"),
        pytest.param(Decimal("0.5"), id="Decimal"),
        pytest.param(2, id="int"),
    ],
)
def test_a_proxy_of_a_cost_is_read_through_itself(cost: Any) -> None:
    operations = Operations(additions=2, subtractions=0, multiplications=0, skipped=0, lookups=0)

    assert operations.energy(add=_Proxy(cost), multiply=0) == 2 * Fraction(cost)


@pytest.mark.parametrize("pretender", [_PretendFloat, _PretendInt])
def test_something_that_only_says_it_is_a_number_is_refused(pretender: type) -> None:
    with pytest.raises(TypeError) as caught:
        Weights.of([pretender()])

    assert str(caught.value) == (f"weight at position 0 must be a number, not {pretender.__name__}")


def test_a_float_that_hides_its_class_is_read_by_its_real_value() -> None:
    with pytest.raises(NotTernaryError) as caught:
        Weights.of([_DisguisedFloat(0.5)])

    assert str(caught.value) == "weight at position 0 is 0.5, not -1, 0 or 1"


class _NoRatio:
    """Says it is a ratio of 1 to 0, and cannot be written."""

    def as_integer_ratio(self) -> tuple[int, int]:
        return 1, 0

    def __str__(self) -> str:
        raise ValueError


@pytest.mark.xfail(strict=True, raises=ZeroDivisionError)
def test_refuses_a_ratio_with_no_denominator() -> None:
    with pytest.raises(InvalidNumberError) as caught:
        Weights.of([_NoRatio()])

    assert str(caught.value) == (
        "weight at position 0 must be a finite number, not a _NoRatio that cannot be written"
    )
