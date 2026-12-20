"""Numbers far too long to write out still get Morrigan's own errors, with short messages."""

import subprocess
import sys
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from operator import index

import pytest

import morrigan
import morrigan._packing
from morrigan import (
    TWO_BITS,
    InvalidNumberError,
    NotTernaryError,
    Operations,
    Packing,
    Tensor,
    Weights,
    least_bits,
)

# Python refuses to write out a whole number of more than 4300 digits.
_HUGE = 10**5000
_SHOWN = "10000000…00000000 (5001 digits)"
_ONE = Weights(plus=1, zeros=0, minus=0)
_NONE = Operations(additions=1, subtractions=0, multiplications=0, skipped=0, lookups=0)


class _Proxy:
    """Stands in for a number, as wrapt does: it passes its value and its text on."""

    def __init__(self, wrapped: int | Fraction) -> None:
        self.wrapped = wrapped

    def __index__(self) -> int:
        return index(self.wrapped)  # type: ignore[arg-type]

    def as_integer_ratio(self) -> tuple[int, int]:
        return self.wrapped.as_integer_ratio()

    def __str__(self) -> str:
        return str(self.wrapped)


_CASES: dict[str, tuple[Callable[[], object], type[Exception], str]] = {
    "count": (
        lambda: Weights(plus=-_HUGE, zeros=0, minus=0),
        InvalidNumberError,
        f"plus must be zero or more, not -{_SHOWN}",
    ),
    "operations": (
        lambda: Operations(
            additions=-_HUGE, subtractions=0, multiplications=0, skipped=0, lookups=0
        ),
        InvalidNumberError,
        f"additions must be zero or more, not -{_SHOWN}",
    ),
    "weight": (
        lambda: Weights.of([0, _HUGE]),
        NotTernaryError,
        f"weight at position 1 is {_SHOWN}, not -1, 0 or 1",
    ),
    "weight as a fraction": (
        lambda: Weights.of([Fraction(_HUGE, 3)]),
        NotTernaryError,
        f"weight at position 0 is {_SHOWN}/3, not -1, 0 or 1",
    ),
    "weight through a proxy": (
        lambda: Weights.of([_Proxy(_HUGE)]),
        NotTernaryError,
        f"weight at position 0 is {_SHOWN}, not -1, 0 or 1",
    ),
    "fraction through a proxy": (
        lambda: Weights.of([_Proxy(Fraction(_HUGE, 3))]),
        NotTernaryError,
        f"weight at position 0 is {_SHOWN}/3, not -1, 0 or 1",
    ),
    "weight as a long Decimal": (
        lambda: Weights.of([Decimal("1" * 5000)]),
        NotTernaryError,
        "weight at position 0 is 11111111…11111111 (5000 digits), not -1, 0 or 1",
    ),
    "limit of float scales above the bound": (
        lambda: morrigan.read_safetensors("missing.safetensors", float_scales=_HUGE),
        InvalidNumberError,
        f"float_scales must be at most 65536, not {_SHOWN}",
    ),
    "cost": (
        lambda: _NONE.energy(add=-_HUGE, multiply=1),
        InvalidNumberError,
        f"add must cost zero or more, not -{_SHOWN}",
    ),
    "cost as a fraction": (
        lambda: _NONE.energy(add=1, multiply=Fraction(-1, _HUGE)),
        InvalidNumberError,
        f"multiply must cost zero or more, not -1/{_SHOWN}",
    ),
    "cost of a bit": (
        lambda: _ONE.read_energy(TWO_BITS, bit=-_HUGE),
        InvalidNumberError,
        f"bit must cost zero or more, not -{_SHOWN}",
    ),
    "weights per lookup": (
        lambda: Tensor(_ONE, outputs=1, scaled_sums=1).lut_operations(weights_per_lookup=_HUGE),
        InvalidNumberError,
        f"weights_per_lookup must be from 1 to 16, not {_SHOWN}",
    ),
    "cost of a lookup": (
        lambda: Operations(
            additions=0, subtractions=0, multiplications=0, skipped=0, lookups=1
        ).energy(add=1, multiply=1, lookup=-_HUGE),
        InvalidNumberError,
        f"lookup must cost zero or more, not -{_SHOWN}",
    ),
    "cost as a Decimal of one digit too many": (
        lambda: _NONE.energy(add=Decimal("1E+100000"), multiply=1),
        InvalidNumberError,
        "add is 1E+100000, which takes too many digits to read exactly",
    ),
    "a NaN with a long payload": (
        lambda: _NONE.energy(add=Decimal("NaN" + "1" * 100_000), multiply=1),
        InvalidNumberError,
        "add must be a finite number, not NaN11111…11111111 (100003 characters)",
    ),
    "fewest bits": (
        lambda: least_bits(-_HUGE),
        InvalidNumberError,
        f"count must be zero or more, not -{_SHOWN}",
    ),
    "outputs": (
        lambda: Tensor(_ONE, outputs=_HUGE, scaled_sums=1),
        InvalidNumberError,
        f"cannot split 1 weight evenly into {_SHOWN} outputs",
    ),
    "scaled sums": (
        lambda: Tensor(_ONE, outputs=1, scaled_sums=_HUGE),
        InvalidNumberError,
        f"1 weight cannot make {_SHOWN} scaled sums",
    ),
    "weights of a tensor": (
        lambda: Tensor(Weights(plus=_HUGE + 1, zeros=0, minus=0), outputs=3, scaled_sums=1),
        InvalidNumberError,
        "cannot split 10000000…00000001 (5001 digits) weights evenly into 3 outputs",
    ),
    "limit of float scales": (
        lambda: morrigan.read_safetensors("missing.safetensors", float_scales=-_HUGE),
        InvalidNumberError,
        f"float_scales must be zero or more, not -{_SHOWN}",
    ),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_refuses_a_number_too_long_to_write_with_a_short_message(case: str) -> None:
    call, error, message = _CASES[case]

    with pytest.raises(error) as caught:
        call()

    assert str(caught.value).startswith(message)
    assert len(str(caught.value)) < 200


def test_writes_a_long_number_of_bits_needed_short(monkeypatch: pytest.MonkeyPatch) -> None:
    # Working out the bits that 10**5000 weights need takes seconds, so the answer is given.
    monkeypatch.setattr(morrigan._packing, "least_bits", lambda _: _HUGE)  # noqa: SLF001

    with pytest.raises(InvalidNumberError) as caught:
        Packing("huge", weights=5, bits=1)

    assert str(caught.value) == (
        f"1 bit cannot hold 5 ternary weights, which need at least {_SHOWN}"
    )


def test_reads_a_decimal_of_as_many_digits_as_allowed() -> None:
    # 1 digit and an exponent of 99,999: 100,000 digits, the most a Decimal may take.
    with pytest.raises(NotTernaryError) as caught:
        Weights.of([Decimal("1E+99999")])

    assert str(caught.value) == "weight at position 0 is 1E+99999, not -1, 0 or 1"


# Building a number of a billion digits happens inside C, where no alarm can stop it, so
# these run in a process of their own, which a timeout can stop.
_PROXY = """
class Proxy:
    def __init__(self, wrapped): self.wrapped = wrapped
    @property
    def __class__(self): return type(self.wrapped)
    def __getattr__(self, name): return getattr(self.wrapped, name)
    def __str__(self): return str(self.wrapped)
"""


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            'Weights.of([Decimal("1E+999999999")])',
            "weight at position 0 is 1E+999999999, which takes too many digits to read exactly",
        ),
        pytest.param(
            'Weights.of([Proxy(Decimal("1E+999999999"))])',
            "weight at position 0 is 1E+999999999, which takes too many digits to read exactly",
            marks=pytest.mark.xfail(run=False, reason="hangs until the fix"),
        ),
        (
            'Operations(1, 0, 0, 0, 0).energy(add=Decimal("1E-999999999"), multiply=1)',
            "add is 1E-999999999, which takes too many digits to read exactly",
        ),
        pytest.param(
            'print(Weights.of([Decimal("0E+999999999")]))',
            "Weights(plus=0, zeros=1, minus=0)",
            marks=pytest.mark.xfail(strict=True, raises=AssertionError),
        ),
    ],
    ids=["a weight", "a weight through a proxy", "a cost", "zero with a long exponent"],
)
def test_refuses_a_decimal_of_a_billion_digits_in_no_time(call: str, message: str) -> None:
    code = (
        "from decimal import Decimal\n"
        "from morrigan import MorriganError, Operations, Weights\n"
        f"{_PROXY}\n"
        f"try:\n    {call}\nexcept MorriganError as error:\n    print(error)\n"
    )

    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True
    )

    assert done.stdout.strip() == message
