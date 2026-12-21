# mypy: disable-error-code="call-arg"
from decimal import Decimal
from fractions import Fraction

import pytest

from morrigan._words import amount, number, written


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (0, "0"),
        (-7, "-7"),
        (10**20 - 1, "9" * 20),
        (-(10**20) + 1, "-" + "9" * 20),
        (10**20, "10000000…00000000 (21 digits)"),
        (-(10**20), "-10000000…00000000 (21 digits)"),
        (2**100, "12676506…03205376 (31 digits)"),
        (10**5000 + 42, "10000000…00000042 (5001 digits)"),
        (10**5001 - 1, "99999999…99999999 (5001 digits)"),
        (Fraction(1, 3), "1/3"),
        (Fraction(-(10**30), 7), "-10000000…00000000 (31 digits)/7"),
        (Fraction(1, 10**50 + 1), "1/10000000…00000001 (51 digits)"),
        (Fraction(10**40, 1), "10000000…00000000 (41 digits)"),
    ],
    ids=[
        "zero",
        "negative",
        "20 digits",
        "minus 20 digits",
        "21 digits",
        "minus 21 digits",
        "2 to the 100",
        "5001 digits ending in 42",
        "5001 nines",
        "a third",
        "a long numerator",
        "a long denominator",
        "a fraction that is whole",
    ],
)
def test_writes_a_number_short_whatever_its_length(value: int | Fraction, shown: str) -> None:
    assert number(value) == shown


def test_counts_the_digits_where_the_first_guess_is_one_short() -> None:
    # Both have 333 bits, so the first guess is 100 digits for both: right for the first,
    # one short for the second.
    assert number(10**100 - 1).endswith("(100 digits)")
    assert number(10**100).endswith("(101 digits)")


@pytest.mark.parametrize(
    ("count", "shown"),
    [
        (1, "1 weight"),
        (0, "0 weights"),
        (2, "2 weights"),
        (10**30, "10000000…00000000 (31 digits) weights"),
    ],
    ids=["one", "none", "two", "31 digits"],
)
def test_writes_an_amount_of_things(count: int, shown: str) -> None:
    assert amount(count, "weight") == shown


@pytest.mark.parametrize(
    ("value", "read", "shown"),
    [
        (0.5, Fraction(1, 2), "0.5"),
        (Decimal("1E+5000"), Fraction(10**5000), "1E+5000"),
        (Decimal("1" * 40), Fraction(int("1" * 40)), "1" * 40),
        (Decimal("1" * 41), Fraction(int("1" * 41)), "11111111…11111111 (41 digits)"),
        (10**5000, Fraction(10**5000), "10000000…00000000 (5001 digits)"),
    ],
    ids=["a float", "a short Decimal", "40 characters", "41 characters", "too long to write"],
)
@pytest.mark.xfail(strict=True, raises=TypeError)
def test_writes_a_number_as_given_while_short(value: object, read: Fraction, shown: str) -> None:
    assert written(value, read) == shown


class _Unwritable:
    def __str__(self) -> str:
        raise ValueError


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("x" * 40, "x" * 40),
        ("ab" + "x" * 37 + "yz", "abxxxxxx…xxxxxxyz (41 characters)"),
        (Decimal("NaN" + "1" * 100_000), "NaN11111…11111111 (100003 characters)"),
        (_Unwritable(), "a _Unwritable that cannot be written"),
    ],
    ids=["40 characters", "41 characters", "a NaN with a long payload", "nothing to write"],
)
def test_writes_anything_given_short(value: object, shown: str) -> None:
    assert written(value) == shown


@pytest.mark.parametrize(
    ("count", "shown"),
    [(1, "1 metadata entry"), (2, "2 metadata entries")],
    ids=["one", "two"],
)
def test_writes_an_amount_with_its_own_plural(count: int, shown: str) -> None:
    assert amount(count, "metadata entry", "metadata entries") == shown


def test_writes_a_long_name_of_a_type_short() -> None:
    unwritable = type("Unwritable" * 10, (), {"__str__": _Unwritable.__str__})()

    assert written(unwritable) == "a Unwritab…writable (100 characters) that cannot be written"


class _NotText:
    def __str__(self) -> str:
        return 7  # type: ignore[return-value]  # noqa: PLE0307


@pytest.mark.xfail(strict=True, raises=TypeError)
def test_names_the_type_of_what_writes_no_text() -> None:
    assert written(_NotText()) == "a _NotText that cannot be written"
