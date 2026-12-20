"""How morrigan reads a number: a subclass through its base type, a proxy through itself."""

from decimal import Decimal, DecimalTuple
from fractions import Fraction
from operator import index
from typing import Any

import pytest

from morrigan import InvalidNumberError, MorriganError, NotTernaryError, Operations, Weights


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


def test_refuses_a_ratio_with_no_denominator() -> None:
    with pytest.raises(InvalidNumberError) as caught:
        Weights.of([_NoRatio()])

    assert str(caught.value) == (
        "weight at position 0 must be a finite number, not a _NoRatio that cannot be written"
    )


class _RefusedIndex:
    """Refuses its __index__ with a ValueError, and gives a ratio all the same."""

    def __index__(self) -> int:
        raise ValueError

    def as_integer_ratio(self) -> tuple[int, int]:
        return 1, 2


class _TextRatio:
    """Gives a ratio with a text in it, not of whole numbers."""

    def __init__(self, ratio: tuple[object, object]) -> None:
        self.ratio = ratio

    def as_integer_ratio(self) -> tuple[object, object]:
        return self.ratio


def test_reads_a_ratio_after_an_index_refused_with_a_value_error() -> None:
    with pytest.raises(NotTernaryError) as caught:
        Weights.of([_RefusedIndex()])

    assert str(caught.value) == "weight at position 0 is 1/2, not -1, 0 or 1"


@pytest.mark.parametrize(
    "ratio",
    [
        ("1", "2"),
        (1, "2"),
        ("1", 2),
        *(
            pytest.param(
                ratio,
                marks=pytest.mark.xfail(
                    strict=True, raises=(MorriganError, AssertionError, pytest.fail.Exception)
                ),
            )
            for ratio in [(1, 2, 3), None, (True, 2), (1, True), [1, 2]]
        ),
    ],
    ids=[
        "texts",
        "a text below",
        "a text above",
        "three",
        "none",
        "a bool above",
        "a bool below",
        "a list",
    ],
)
def test_refuses_a_ratio_that_is_not_of_whole_numbers(ratio: tuple[object, object]) -> None:
    with pytest.raises(TypeError) as caught:
        Weights.of([_TextRatio(ratio)])  # type: ignore[list-item]

    assert str(caught.value) == "weight at position 0 must be a number, not _TextRatio"


@pytest.mark.parametrize(
    ("written", "same"),
    [
        pytest.param(
            "1E-99999",
            "1.000E-99999",
            marks=pytest.mark.xfail(strict=True, raises=(InvalidNumberError,)),
        ),
        ("1E+99999", "10E+99998"),
        ("0.5", "0.500"),
    ],
    ids=["small", "large", "plain"],
)
# Until the fix, only the small ones differ.
def test_reads_equal_decimals_alike_however_written(written: str, same: str) -> None:
    operations = Operations(additions=1, subtractions=0, multiplications=0, skipped=0, lookups=0)

    assert operations.energy(add=Decimal(written), multiply=0) == operations.energy(
        add=Decimal(same), multiply=0
    )


def test_refuses_equal_decimals_alike_however_written() -> None:
    operations = Operations(additions=1, subtractions=0, multiplications=0, skipped=0, lookups=0)

    for text in ("1E-100000", "1.000E-100000"):
        with pytest.raises(InvalidNumberError):
            operations.energy(add=Decimal(text), multiply=0)


class _NotADecimal:
    """Says it is a Decimal, and has none of a Decimal's methods."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return Decimal


def test_reads_something_that_only_says_it_is_a_decimal_as_any_other() -> None:
    with pytest.raises(TypeError) as caught:
        Weights.of([_NotADecimal()])  # type: ignore[list-item]

    assert str(caught.value) == "weight at position 0 must be a number, not _NotADecimal"


class _DecimalProxy:
    """Stands in for a Decimal, as wrapt does."""

    def __init__(self, wrapped: Decimal) -> None:
        self.wrapped = wrapped

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return Decimal

    def __getattr__(self, name: str) -> object:
        return getattr(self.wrapped, name)

    def __str__(self) -> str:
        return str(self.wrapped)


class _ShortDecimal(Decimal):
    """Says it has one digit and no exponent, whatever it holds."""

    def as_tuple(self) -> DecimalTuple:
        return DecimalTuple(0, (1,), 0)

    def is_finite(self) -> bool:
        return False


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(
            _DecimalProxy(Decimal("1E+100000")),
            marks=pytest.mark.xfail(strict=True, raises=(NotTernaryError,)),
        ),
        _ShortDecimal("1E+100000"),
    ],
    ids=["a proxy", "a subclass that says it is short"],
)
def test_refuses_a_decimal_of_too_many_digits_however_given(value: object) -> None:
    with pytest.raises(InvalidNumberError) as caught:
        Weights.of([value])  # type: ignore[list-item]

    assert str(caught.value) == (
        "weight at position 0 is 1E+100000, which takes too many digits to read exactly"
    )


def test_reads_a_proxy_of_a_decimal_of_as_many_digits_as_allowed() -> None:
    with pytest.raises(NotTernaryError) as caught:
        Weights.of([_DecimalProxy(Decimal("1E+99999"))])  # type: ignore[list-item]

    assert str(caught.value) == "weight at position 0 is 1E+99999, not -1, 0 or 1"


def test_reads_a_proxy_of_zero_with_a_long_exponent_as_zero() -> None:
    zero = _DecimalProxy(Decimal("0E+999999999"))

    assert Weights.of([zero]) == Weights(plus=0, zeros=1, minus=0)  # type: ignore[list-item]


def test_refuses_a_proxy_of_a_decimal_that_is_not_finite() -> None:
    with pytest.raises(InvalidNumberError) as caught:
        Weights.of([_DecimalProxy(Decimal("NaN"))])  # type: ignore[list-item]

    assert str(caught.value) == "weight at position 0 must be a finite number, not NaN"
