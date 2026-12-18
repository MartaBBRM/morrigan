"""Counting the ternary weights packed in a safetensors file."""

from __future__ import annotations

import json
import os
import re
import stat
from collections import Counter
from itertools import pairwise
from typing import TYPE_CHECKING, BinaryIO, NamedTuple, TypeGuard

from morrigan._errors import InvalidFileError, NotTernaryError
from morrigan._weights import Weights

if TYPE_CHECKING:
    from collections.abc import Mapping

# The safetensors format caps its header at 100 MB, so a larger size means a damaged file.
_HEADER_LIMIT = 100_000_000

# A safetensors header is an object of tensors and metadata, each an object whose shape
# and offsets are lists: once its strings are left out, its brackets must read {, then
# any number of {...} holding only [] pairs, then }. A header whose brackets nest any
# other way is refused before it is parsed, since Python's parser can crash on deep
# nesting in a thread with a small stack, and takes far more memory than the text for
# long lists of lists. Reading stays a little stricter than the format in places that
# do not change any count: for instance, null __metadata__ is refused. It is a little
# more lenient in one: -0 is read as 0 in a shape or an offset.
_BRACKETS_OF_A_HEADER = re.compile(r"\{(?:\{(?:\[\])*+\})*+\}")
# A JSON string, or a run of characters that are neither brackets nor quotes: removing
# every match leaves only the brackets outside strings. A string runs from a quote over
# plain characters and escapes; it may be left open, running to the end of the text
# (json refuses such a header right after), which keeps the time linear. The repeat over
# escapes is possessive, never keeping a way back for each one, so no stack of ways back
# grows with a string; the other repeats are possessive too, which costs nothing. The
# memory still grows with the number of matches, which re.sub keeps until it joins them:
# about 300 MB for a header of 50 MB made of nothing but tiny strings.
_NOT_A_BRACKET = re.compile(r'"[^"\\]*+(?:\\[\s\S][^"\\]*+)*+"?|[^\[\]{}"]++')

# Opening with this flag does not wait for a writer to come to a named pipe. Windows has
# no such flag, and its named pipes do not live among the files.
_WITHOUT_WAITING = getattr(os, "O_NONBLOCK", 0)

# 2**64 - 1, the largest offset or size the format can hold, has 20 digits.
_MOST_DIGITS = 20

# Names longer than this are cut short in messages, so a damaged file cannot make one huge.
_LONGEST_NAME = 80

# Weights are read this many bytes at a time, so a large tensor never fills the memory.
_CHUNK = 1 << 24

_PACKED = "U8"

# Each weight takes 2 bits and is stored plus one: 0, 1 and 2 stand for -1, 0 and 1, and
# 3, both bits set, stands for no weight.
_TWO_BITS = 0b11


def _weights_in_byte(byte: int) -> Weights | None:
    """Return the four weights packed in `byte`, or None if it holds something else."""
    codes = [(byte >> shift) & _TWO_BITS for shift in (0, 2, 4, 6)]
    if _TWO_BITS in codes:
        return None
    return Weights.of(code - 1 for code in codes)


def read_safetensors(path: str | os.PathLike[str]) -> dict[str, Weights]:
    """Count the ternary weights in every packed tensor of a safetensors file.

    A packed tensor is stored as bytes (dtype U8), four weights to a byte, as models of
    the BitNet b1.58 family are published. Other tensors, such as embeddings, norms and
    scales, are not ternary and are left out. Only the bytes of packed tensors are read,
    a piece at a time. Packing pads a tensor whose rows do not come in fours, and such
    padding would be counted as weights; BitNet b1.58 2B4T needs none. The four weights
    of a byte come from four different rows in the published models; for counting them,
    which ones they are does not matter.

    A damaged or malformed file raises InvalidFileError, and a byte that does not hold
    four weights raises NotTernaryError. The path must lead to a regular file, which can
    be read from any place: a pipe is refused with InvalidFileError. A path that cannot be
    opened as a file at all, such as a missing one, a folder or one without permission to
    read, raises the usual OSError.

    Example:
        >>> import json, struct, tempfile
        >>> header = json.dumps(
        ...     {"layer.weight": {"dtype": "U8", "shape": [1, 2], "data_offsets": [0, 2]}}
        ... ).encode()
        >>> # Weights 1, 0, -1, 0 and 1, -1, 0, 0, stored plus one, lowest bits first.
        >>> packed = bytes([0b01_00_01_10, 0b01_01_00_10])
        >>> with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as file:
        ...     _ = file.write(struct.pack("<Q", len(header)) + header + packed)
        >>> read_safetensors(file.name)
        {'layer.weight': Weights(plus=2, zeros=4, minus=2)}
        >>> import os; os.remove(file.name)

    """
    # open() keeps the file binary on every system; the opener only adds the flag.
    with open(path, "rb", opener=_without_waiting) as file:
        opened = os.fstat(file.fileno())
        if not stat.S_ISREG(opened.st_mode):
            msg = "the path does not lead to a regular file"
            raise InvalidFileError(msg)
        header = _header(file)
        start = file.tell()
        size = opened.st_size - start
        if size < 0:
            msg = "the file is shorter than its header"
            raise InvalidFileError(msg)
        tensors = {name: _tensor(name, entry, size) for name, entry in header.items()}
        _check_layout(tensors, size)
        return {
            name: _count(file, start, tensor.place, name)
            for name, tensor in tensors.items()
            if tensor.packed
        }


def _without_waiting(path: str, flags: int) -> int:
    """Open a file without waiting, so a named pipe with no writer is not waited on.

    What was opened is checked afterwards, not what the path named a moment before, so
    there is no gap in which the path could be swapped for a pipe. That gap cannot be
    tested reliably, as it needs another process to win a race.
    """
    return os.open(path, flags | _WITHOUT_WAITING)


def _bytes(count: int) -> str:
    """Write a number of bytes for a message: 1 byte, 2 bytes."""
    return "1 byte" if count == 1 else f"{count} bytes"


def _shown(name: str) -> str:
    """Show a tensor's name in a message, cut short if it is long: names come from the file."""
    if len(name) > _LONGEST_NAME:
        return repr(name[:_LONGEST_NAME]) + "…"
    return repr(name)


class _Tensor(NamedTuple):
    """Where a tensor lies in the data, and whether it holds packed ternary weights."""

    packed: bool
    place: range


def _header(file: BinaryIO) -> Mapping[str, object]:
    """Read the header of an open file: its tensors, with the metadata checked and set aside."""
    header = _parse(_header_text(file))
    metadata = header.pop("__metadata__", {})
    # json gives plain dicts, lists, strings and numbers, so isinstance can be trusted.
    if not isinstance(metadata, dict) or not all(
        isinstance(value, str) for value in metadata.values()
    ):
        msg = "the header's __metadata__ is not an object of text"
        raise InvalidFileError(msg)
    return header


def _header_text(file: BinaryIO) -> str:
    """Read the header's length in 8 bytes, then that many bytes of UTF-8 text."""
    length_bytes = file.read(8)
    if len(length_bytes) < 8:  # noqa: PLR2004
        msg = "the file is too short to be safetensors: it has no header length"
        raise InvalidFileError(msg)
    length = int.from_bytes(length_bytes, "little")
    if length > _HEADER_LIMIT:
        msg = f"the header claims {_bytes(length)}, more than safetensors allows"
        raise InvalidFileError(msg)
    text = file.read(length)
    if len(text) < length:
        msg = f"the header claims {_bytes(length)}, but the file ends after {_bytes(len(text))}"
        raise InvalidFileError(msg)
    try:
        # UTF-8, as safetensors requires, is what decode() reads by default.
        return text.decode()
    except UnicodeDecodeError:
        msg = "the header is not UTF-8 text"
        raise InvalidFileError(msg) from None


def _parse(text: str) -> dict[str, object]:
    """Parse the header's JSON, once its first character and its nesting fit the format."""
    # The format pads the header with spaces after it, and nothing may come before it;
    # json also lets other whitespace, such as newlines, through at the end.
    if not text.startswith("{"):
        msg = "the header does not begin with {"
        raise InvalidFileError(msg)
    if not _nests_like_a_header(text):
        msg = "the header does not nest the way a safetensors header does"
        raise InvalidFileError(msg)
    try:
        # Beginning with { and nesting like a header, it can only be an object.
        header: dict[str, object] = json.loads(
            text,
            object_pairs_hook=_names_once,
            parse_constant=_refuse_constant,
            parse_int=_whole_number,
        )
    except InvalidFileError:
        # Raised by the hooks: InvalidFileError is a ValueError too, and the next clause
        # would hide its message.
        raise
    except ValueError:
        # Not JSON, or a number with more digits than Python reads.
        msg = "the header cannot be read as JSON"
        raise InvalidFileError(msg) from None
    return header


def _nests_like_a_header(text: str) -> bool:
    """Tell whether the brackets of a JSON text, those in strings left out, fit a header.

    Both regular expressions run in C and never go back, so even a text of 100 MB is
    checked in seconds.
    """
    brackets = _NOT_A_BRACKET.sub("", text)
    return _BRACKETS_OF_A_HEADER.fullmatch(brackets) is not None


def _whole_number(digits: str) -> int:
    """Read a whole number of at most 20 digits: offsets and sizes fit in 64 bits.

    A longer one is refused before Python reads it, which could take hours for millions
    of digits once the caller has lifted Python's own limit on them.
    """
    if len(digits.lstrip("-")) > _MOST_DIGITS:
        msg = f"the header has a number of more than {_MOST_DIGITS} digits"
        raise InvalidFileError(msg)
    return int(digits)


def _refuse_constant(constant: str) -> object:
    """Refuse NaN and Infinity, which Python reads as numbers but JSON does not allow."""
    msg = f"the header has {constant}, which JSON does not allow"
    raise InvalidFileError(msg)


def _refuse_lone_surrogates(text: str) -> None:
    """Refuse text that cannot be written as UTF-8, as JSON lets an escape make it."""
    try:
        text.encode()
    except UnicodeEncodeError:
        msg = "the header has text with a lone surrogate"
        raise InvalidFileError(msg) from None


def _names_once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a JSON object, refusing a name given twice: the last would hide the first."""
    built: dict[str, object] = {}
    for name, value in pairs:
        # Every object passes through here, so here every name and every text is checked.
        # Lists hold no brackets, so a text in one is one of its items.
        _refuse_lone_surrogates(name)
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str):
                _refuse_lone_surrogates(item)
        if name in built:
            msg = f"the header names {_shown(name)} twice"
            raise InvalidFileError(msg)
        built[name] = value
    return built


def _tensor(name: str, entry: object, size: int) -> _Tensor:
    """Check the description of one tensor and return where it lies."""
    if not isinstance(entry, dict):
        msg = f"tensor {_shown(name)} is not described by a JSON object"
        raise InvalidFileError(msg)
    if "dtype" not in entry:
        msg = f"tensor {_shown(name)} has no dtype"
        raise InvalidFileError(msg)
    if not isinstance(entry["dtype"], str):
        msg = f"tensor {_shown(name)} has a dtype that is not text"
        raise InvalidFileError(msg)
    offsets = entry.get("data_offsets")
    if not _whole_numbers(offsets) or len(offsets) != 2:  # noqa: PLR2004
        msg = f"tensor {_shown(name)} has no valid data_offsets"
        raise InvalidFileError(msg)
    begin, end = offsets
    # Offsets past the data stay out of the message: they can have any number of digits.
    if max(begin, end) > size:
        msg = f"tensor {_shown(name)} reaches beyond the {_bytes(size)} of data"
        raise InvalidFileError(msg)
    if end < begin:
        msg = f"tensor {_shown(name)} ends at byte {end}, before it begins at byte {begin}"
        raise InvalidFileError(msg)
    shape = entry.get("shape")
    if not _whole_numbers(shape):
        msg = f"tensor {_shown(name)} has no valid shape"
        raise InvalidFileError(msg)
    # Only packed tensors are checked against their bytes: each other dtype has its own
    # size per element, and the format keeps adding dtypes.
    packed = entry["dtype"] == _PACKED
    if packed and not _takes(shape, end - begin):
        msg = f"tensor {_shown(name)} has a byte count that does not match its shape"
        raise InvalidFileError(msg)
    return _Tensor(packed=packed, place=range(begin, end))


def _takes(shape: list[int], taken: int) -> bool:
    """Tell whether a shape has exactly `taken` elements, one byte each.

    The product is never written out, and multiplying stops as soon as it passes
    `taken`: a header can list millions of dimensions, whose full product would take
    longer to work out the more of them there are.
    """
    if 0 in shape:
        return taken == 0
    elements = 1
    for size in shape:
        elements *= size
        if elements > taken:
            return False
    return elements == taken


def _check_layout(tensors: Mapping[str, _Tensor], size: int) -> None:
    """Check that the tensors cover the data exactly, as safetensors requires.

    Two tensors that claim the same bytes would have their weights counted twice, and
    bytes that belong to no tensor mean the file is damaged or was put together by hand.
    """
    by_place = sorted(
        (tensor.place.start, tensor.place.stop, name) for name, tensor in tensors.items()
    )
    if not by_place:
        _refuse_unused(0, size)
        return
    _refuse_unused(0, by_place[0][0])
    # Sorted by where they begin, a tensor that shares bytes with any later one shares
    # them with the next one too, so comparing neighbours is enough.
    for (_, end, first), (begin, _, second) in pairwise(by_place):
        if begin < end:
            msg = f"tensor {_shown(second)} begins at byte {begin}, inside tensor {_shown(first)}"
            raise InvalidFileError(msg)
        _refuse_unused(end, begin)
    _refuse_unused(by_place[-1][1], size)


def _refuse_unused(begin: int, end: int) -> None:
    """Refuse bytes of the data, from `begin` up to `end`, that belong to no tensor."""
    if begin < end:
        msg = f"bytes {begin} to {end} of the data belong to no tensor"
        raise InvalidFileError(msg)


def _whole_numbers(value: object) -> TypeGuard[list[int]]:
    """Tell whether `value` is a JSON list of whole numbers of zero or more."""
    return isinstance(value, list) and all(type(item) is int and item >= 0 for item in value)


def _count(file: BinaryIO, start: int, place: range, name: str) -> Weights:
    """Count the weights packed in the bytes of one tensor, a piece at a time.

    Each byte is tallied first, so the weights of at most 256 different bytes are
    worked out, however large the tensor.
    """
    file.seek(start + place.start)
    seen: Counter[int] = Counter()
    left = len(place)
    while left:
        piece = file.read(min(left, _CHUNK))
        if not piece:
            msg = f"the file ended before tensor {_shown(name)} did"
            raise InvalidFileError(msg)
        seen.update(piece)
        left -= len(piece)
    plus = zeros = minus = 0
    for byte, times in seen.items():
        weights = _weights_in_byte(byte)
        if weights is None:
            msg = f"tensor {_shown(name)} has a byte {byte:#010b} that does not hold four weights"
            raise NotTernaryError(msg)
        plus += weights.plus * times
        zeros += weights.zeros * times
        minus += weights.minus * times
    return Weights(plus=plus, zeros=zeros, minus=minus)
