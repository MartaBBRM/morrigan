"""Numbers far too long to write out still get Morrigan's own errors, with short messages."""

from collections.abc import Callable
from fractions import Fraction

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
_NONE = Operations(additions=1, subtractions=0, multiplications=0, skipped=0)

_CASES: dict[str, tuple[Callable[[], object], type[Exception], str]] = {
    "count": (
        lambda: Weights(plus=-_HUGE, zeros=0, minus=0),
        InvalidNumberError,
        f"plus must be zero or more, not -{_SHOWN}",
    ),
    "operations": (
        lambda: Operations(additions=-_HUGE, subtractions=0, multiplications=0, skipped=0),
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


@pytest.mark.xfail(strict=True, raises=(ValueError, FileNotFoundError))
@pytest.mark.parametrize("case", sorted(_CASES))
def test_refuses_a_number_too_long_to_write_with_a_short_message(case: str) -> None:
    call, error, message = _CASES[case]

    with pytest.raises(error) as caught:
        call()

    assert str(caught.value).startswith(message)
    assert len(str(caught.value)) < 200


@pytest.mark.xfail(strict=True, raises=ValueError)
def test_writes_a_long_number_of_bits_needed_short(monkeypatch: pytest.MonkeyPatch) -> None:
    # Working out the bits that 10**5000 weights need takes seconds, so the answer is given.
    monkeypatch.setattr(morrigan._packing, "least_bits", lambda _: _HUGE)  # noqa: SLF001

    with pytest.raises(InvalidNumberError) as caught:
        Packing("huge", weights=5, bits=1)

    assert str(caught.value) == (
        f"1 bits cannot hold 5 ternary weights, which need at least {_SHOWN}"
    )
