"""What reading any model file needs: opening it, naming its tensors, counting its bytes."""

from __future__ import annotations

import os
import stat
from collections import Counter
from contextlib import contextmanager
from typing import TYPE_CHECKING, BinaryIO

from morrigan._errors import InvalidFileError, NotTernaryError
from morrigan._weights import Weights

if TYPE_CHECKING:
    from collections.abc import Iterator

# Opening with this flag does not wait for a writer to come to a named pipe. Windows has
# no such flag, and its named pipes do not live among the files.
_WITHOUT_WAITING = getattr(os, "O_NONBLOCK", 0)

# Names longer than this are cut short in messages, so a damaged file cannot make one huge.
_LONGEST_NAME = 80

# Weights are read this many bytes at a time, so a large tensor never fills the memory.
CHUNK = 1 << 24

# Each weight takes 2 bits and is stored plus one: 0, 1 and 2 stand for -1, 0 and 1, and
# 3, both bits set, stands for no weight.
_TWO_BITS = 0b11


@contextmanager
def opened(path: str | os.PathLike[str]) -> Iterator[tuple[BinaryIO, int]]:
    """Open a regular file for reading in binary, and give it with its size in bytes.

    Anything else, such as a pipe, is refused with InvalidFileError. A path that cannot
    be opened as a file at all raises the usual OSError.
    """
    # open() keeps the file binary on every system; the opener only adds the flag.
    with open(path, "rb", opener=_without_waiting) as file:
        found = os.fstat(file.fileno())
        if not stat.S_ISREG(found.st_mode):
            msg = "the path does not lead to a regular file"
            raise InvalidFileError(msg)
        yield file, found.st_size


def _without_waiting(path: str, flags: int) -> int:
    """Open a file without waiting, so a named pipe with no writer is not waited on.

    What was opened is checked afterwards, not what the path named a moment before, so
    there is no gap in which the path could be swapped for a pipe. That gap cannot be
    tested reliably, as it needs another process to win a race.
    """
    return os.open(path, flags | _WITHOUT_WAITING)


def in_bytes(count: int) -> str:
    """Write a number of bytes for a message: 1 byte, 2 bytes."""
    return "1 byte" if count == 1 else f"{count} bytes"


def shown(name: str) -> str:
    """Show a tensor's name in a message, cut short if it is long: names come from the file."""
    if len(name) > _LONGEST_NAME:
        return repr(name[:_LONGEST_NAME]) + "…"
    return repr(name)


def pieces(file: BinaryIO, begin: int, length: int, name: str, step: int) -> Iterator[bytes]:
    """Read `length` bytes of `file` from `begin`, a piece at a time.

    Each piece but the last is a whole number of `step` bytes, so a block never straddles
    two pieces; `name` is the tensor the bytes belong to, for the message if the file
    ends too soon.
    """
    raise NotImplementedError


def tally(file: BinaryIO, begin: int, length: int, name: str) -> Counter[int]:
    """Count how often each byte value comes in `length` bytes of `file` from `begin`.

    The bytes are read a piece at a time, so a large tensor never fills the memory; `name`
    is the tensor they belong to, for the message if the file ends too soon.
    """
    file.seek(begin)
    seen: Counter[int] = Counter()
    left = length
    while left:
        piece = file.read(min(left, CHUNK))
        if not piece:
            msg = f"the file ended before tensor {shown(name)} did"
            raise InvalidFileError(msg)
        seen.update(piece)
        left -= len(piece)
    return seen


def four_to_a_byte(seen: Counter[int], name: str) -> Weights:
    """Add up the weights of tallied bytes that hold four weights each, 2 bits apiece.

    The weights of at most 256 different bytes are worked out, however large the tensor.
    Which weight sits in which 2 bits does not change the count.
    """
    plus = zeros = minus = 0
    for byte, times in seen.items():
        codes = [(byte >> shift) & _TWO_BITS for shift in (0, 2, 4, 6)]
        if _TWO_BITS in codes:
            msg = f"tensor {shown(name)} has a byte {byte:#010b} that does not hold four weights"
            raise NotTernaryError(msg)
        weights = Weights.of(code - 1 for code in codes)
        plus += weights.plus * times
        zeros += weights.zeros * times
        minus += weights.minus * times
    return Weights(plus=plus, zeros=zeros, minus=minus)
