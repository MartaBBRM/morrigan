"""What reading any model file needs: opening it, naming its tensors, counting its bytes."""

from __future__ import annotations

import os
import stat
from collections import Counter
from contextlib import contextmanager
from typing import TYPE_CHECKING, BinaryIO

from morrigan._errors import InvalidFileError, MorriganError, NotTernaryError
from morrigan._weights import Weights
from morrigan._words import amount

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# Opening with this flag does not wait for a writer to come to a named pipe. Windows has
# no such flag, and its named pipes do not live among the files.
_WITHOUT_WAITING = getattr(os, "O_NONBLOCK", 0)

# Names longer than this are cut short in messages, so a damaged file cannot make one huge.
_LONGEST_NAME = 80

# Weights are read this many bytes at a time, so a large tensor never fills the memory.
CHUNK = 1 << 24

# Each weight takes 2 bits and is stored plus one: 0, 1 and 2 stand for -1, 0 and 1, and
# 3, both bits set, for 2, which is not ternary.
_TWO_BITS = 0b11


@contextmanager
def opened(path: str | os.PathLike[str]) -> Iterator[tuple[BinaryIO, int]]:
    """Open a regular file for reading in binary, and give it with its size in bytes.

    Anything else, such as a pipe, is refused with InvalidFileError, and so is a file
    found changed once the reading is done. A path that cannot be opened as a file at
    all raises the usual OSError.
    """
    # open() keeps the file binary on every system; the opener only adds the flag.
    with open(path, "rb", opener=_without_waiting) as file:
        found = os.fstat(file.fileno())
        if not stat.S_ISREG(found.st_mode):
            msg = "the path does not lead to a regular file"
            raise InvalidFileError(msg)
        # Counts from a file written to while it was read would describe no version of it,
        # and nor would an error found in it; see _version for the changes refused.
        try:
            yield file, found.st_size
        except MorriganError:
            _refuse_if_changed(file, found)
            raise
        _refuse_if_changed(file, found)


def _refuse_if_changed(file: BinaryIO, opened_as: os.stat_result) -> None:
    """Refuse a file that is no longer the version that was opened."""
    if _version(os.fstat(file.fileno())) != _version(opened_as):
        msg = "the file changed while it was read"
        raise InvalidFileError(msg)


def _version(found: os.stat_result) -> tuple[int, int, int]:
    """Tell versions of a file apart by its size and the times of its last changes.

    A write moves the time the data last changed. Every change the system notes for the
    file moves the time the file last changed, which nothing but the system sets, so a
    program that writes and puts the first time back is still seen. That second time also
    moves with new permissions, a link added or removed, or the file replaced or removed
    at its path: such a file may have been read whole, as one version, but it is refused
    too, as it is no longer the file at the path. A write that keeps the size, in the same
    tick of a coarse clock as the change before it, can go unseen, and on Windows the
    second time is when the file was made.
    """
    return found.st_size, found.st_mtime_ns, found.st_ctime_ns


def _without_waiting(path: str, flags: int) -> int:
    """Open a file without waiting, so a named pipe with no writer is not waited on.

    What was opened is checked afterwards, not what the path named a moment before, so
    there is no gap in which the path could be swapped for a pipe. That gap cannot be
    tested reliably, as it needs another process to win a race.
    """
    return os.open(path, flags | _WITHOUT_WAITING)


def beyond_the_data(name: str, size: int) -> InvalidFileError:
    """Make the error for a tensor that reaches past the `size` bytes of data."""
    return InvalidFileError(
        f"tensor {shown(name)} reaches beyond the {amount(size, 'byte')} of data"
    )


def begins_inside(second: str, begin: int, first: str) -> InvalidFileError:
    """Make the error for tensor `second`, which begins at byte `begin` inside `first`."""
    return InvalidFileError(
        f"tensor {shown(second)} begins at byte {begin}, inside tensor {shown(first)}"
    )


def refuse_unused(begin: int, end: int) -> None:
    """Refuse bytes of the data, from `begin` up to `end`, that belong to no tensor."""
    if begin < end:
        msg = f"bytes {begin} to {end} of the data belong to no tensor"
        raise InvalidFileError(msg)


def shown(name: str) -> str:
    """Show a tensor's name in a message, cut short if it is long: names come from the file."""
    if len(name) > _LONGEST_NAME:
        return repr(name[:_LONGEST_NAME]) + "…"
    return repr(name)


def pieces(file: BinaryIO, begin: int, length: int, name: str, step: int) -> Iterator[bytes]:
    """Read `length` bytes of `file` from `begin`, a piece at a time.

    Each piece but the last is a whole number of `step` bytes, so a block never straddles
    two pieces, and every piece is as long as asked: a read that gives fewer bytes is
    followed by more reads. `name` is the tensor the bytes belong to, for the message if
    the file ends too soon.
    """
    file.seek(begin)
    most = max(1, CHUNK // step) * step
    left = length
    while left:
        wanted = min(left, most)
        piece = file.read(wanted)
        while len(piece) < wanted:
            more = file.read(wanted - len(piece))
            if not more:
                msg = f"the file ended before tensor {shown(name)} did"
                raise InvalidFileError(msg)
            piece += more
        yield piece
        left -= wanted


def tally(file: BinaryIO, begin: int, length: int, name: str) -> Counter[int]:
    """Count how often each byte value comes in `length` bytes of `file` from `begin`."""
    seen: Counter[int] = Counter()
    for piece in pieces(file, begin, length, name, 1):
        seen.update(piece)
    return seen


def count_packed(file: BinaryIO, begin: int, length: int, name: str) -> Weights:
    """Count the weights in `length` bytes of `file` from `begin`, four to a byte."""
    return add_up(tally(file, begin, length, name), four_weights, name)


def add_up(seen: Counter[int], weights_of: Callable[[int, str], Weights], name: str) -> Weights:
    """Add up the weights of tallied bytes, given the weights of one byte.

    The weights of at most 256 different bytes are worked out, however large the tensor;
    `name` is the tensor they belong to, for `weights_of` to name in a message.
    """
    plus = zeros = minus = 0
    for byte, times in seen.items():
        weights = weights_of(byte, name)
        plus += weights.plus * times
        zeros += weights.zeros * times
        minus += weights.minus * times
    return Weights(plus=plus, zeros=zeros, minus=minus)


def four_weights(byte: int, name: str) -> Weights:
    """Give the four weights of a byte, 2 bits apiece, each stored plus one.

    Which weight sits in which 2 bits does not change the count. Both bits set is the code
    for 2, as the programs that write these bytes read it: no ternary weight, so a byte
    with that code is refused.
    """
    codes = [(byte >> shift) & _TWO_BITS for shift in (0, 2, 4, 6)]
    if _TWO_BITS in codes:
        msg = (
            f"tensor {shown(name)} has a byte {byte:#010b}"
            " with the code for 2, not a ternary weight"
        )
        raise NotTernaryError(msg)
    return Weights.of(code - 1 for code in codes)
