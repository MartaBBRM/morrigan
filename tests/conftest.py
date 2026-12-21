import decimal
import signal
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import morrigan._files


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


@pytest.fixture
def changed_while_read(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Path, Callable[[], object]], None]:
    """Make a change to a file as soon as the weights in it start to be read."""

    def arrange(path: Path, change: Callable[[], object]) -> None:
        _after_the_next_tick(path)
        read = morrigan._files.pieces  # noqa: SLF001

        def pieces(*arguments: object) -> Iterator[bytes]:
            change()
            yield from read(*arguments)  # type: ignore[arg-type]

        monkeypatch.setattr(morrigan._files, "pieces", pieces)  # noqa: SLF001

    return arrange


def _after_the_next_tick(path: Path) -> None:
    """Wait until the clock that stamps files has moved past the last change to `path`.

    A file system stamps times from a clock that can tick every few milliseconds, so a
    change in the same tick as the one before it leaves the times as they were. Past the
    tick, any change is sure to move them. The coarsest common clock, FAT's, ticks every
    two seconds; one that does not get there in three, as after the time was set back,
    fails the test rather than leaving it to hang.
    """
    stamp = path.with_name(path.name + ".tick")
    changed = path.stat().st_ctime_ns
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        stamp.write_bytes(b"")
        if stamp.stat().st_mtime_ns > changed:
            return
    pytest.fail("the clock that stamps files did not tick past the last change")
