import decimal
import signal
import sys
from collections.abc import Iterator

import pytest


@pytest.fixture
def int_digits_limit() -> Iterator[None]:
    """Let a test change how many digits Python writes out, and restore it afterwards."""
    before = sys.get_int_max_str_digits()
    yield
    sys.set_int_max_str_digits(before)


@pytest.fixture
def strict_decimals() -> Iterator[decimal.Context]:
    """Give a test a decimal context that refuses any rounding, and put the old one back."""
    with decimal.localcontext() as context:
        context.prec = 3
        context.traps[decimal.Inexact] = True
        yield context


@pytest.fixture
def strict_default_decimals() -> Iterator[None]:
    """Make the default decimal context as hostile as it can be, then restore it.

    Every new Context takes the fields it is not given from this one: here it refuses any
    rounding, rounds down, and has the narrowest exponents allowed.
    """
    default = decimal.DefaultContext
    traps, rounding = dict(default.traps), default.rounding
    emin, emax = default.Emin, default.Emax
    default.traps[decimal.Inexact] = True
    default.rounding = decimal.ROUND_FLOOR
    default.Emin, default.Emax = 0, 0
    yield
    default.traps.update(traps)
    default.rounding = rounding
    default.Emin, default.Emax = emin, emax


@pytest.fixture
def no_hang() -> Iterator[None]:
    """Fail a test that runs for more than five seconds instead of letting it hang."""

    def stop(_signum: int, _frame: object) -> None:
        msg = "the test ran for more than five seconds"
        raise TimeoutError(msg)

    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(5)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, before)
