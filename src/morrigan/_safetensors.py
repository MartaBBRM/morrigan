"""Counting the ternary weights packed in a safetensors file."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from itertools import accumulate
from typing import TYPE_CHECKING, BinaryIO, NamedTuple, TypeGuard

from morrigan._errors import InvalidFileError, NotTernaryError
from morrigan._weights import Weights

if TYPE_CHECKING:
    from collections.abc import Mapping

# The safetensors format caps its header at 100 MB, so a larger size means a damaged file.
_HEADER_LIMIT = 100_000_000

# A safetensors header is an object of tensors, each an object whose shape and offsets
# are lists: three levels. Anything deeper is refused before it is parsed, since Python's
# parser can crash on deep nesting in a thread with a small stack.
_DEEPEST = 3
# A JSON string, or a run of characters that are neither brackets nor quotes: removing
# every match leaves only the brackets outside strings. A string runs from a quote over
# plain characters and escapes; it may be left open, running to the end of the text
# (json refuses such a header right after), which keeps the time linear. The repeat over
# escapes is possessive, never keeping a way back for each one, which keeps the memory
# flat; the other repeats are possessive too, which costs nothing.
_NOT_A_BRACKET = re.compile(r'"[^"\\]*+(?:\\[\s\S][^"\\]*+)*+"?|[^\[\]{}"]+')
_STEPS = {"[": 1, "{": 1, "]": -1, "}": -1}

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
    padding would be counted as weights; BitNet b1.58 2B4T needs none.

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
    with open(path, "rb") as file:  # noqa: PTH123
        header = _header(file)
        start = file.tell()
        size = os.fstat(file.fileno()).st_size - start
        tensors = {name: _tensor(name, entry, size) for name, entry in header.items()}
        _check_layout(tensors, size)
        return {
            name: _count(file, start, tensor.place, name)
            for name, tensor in tensors.items()
            if tensor.packed
        }


class _Tensor(NamedTuple):
    """Where a tensor lies in the data, and whether it holds packed ternary weights."""

    packed: bool
    place: range


def _header(file: BinaryIO) -> Mapping[str, object]:
    """Read the header: its length in 8 bytes, then that many bytes of JSON."""
    length_bytes = file.read(8)
    if len(length_bytes) < 8:  # noqa: PLR2004
        msg = "the file is too short to be safetensors: it has no header length"
        raise InvalidFileError(msg)
    length = int.from_bytes(length_bytes, "little")
    if length > _HEADER_LIMIT:
        msg = f"the header claims {length} bytes, more than safetensors allows"
        raise InvalidFileError(msg)
    text = file.read(length)
    if len(text) < length:
        msg = f"the header claims {length} bytes, but the file ends after {len(text)}"
        raise InvalidFileError(msg)
    try:
        # UTF-8, as safetensors requires, is what decode() reads by default.
        decoded = text.decode()
    except UnicodeDecodeError:
        msg = "the header is not UTF-8 text"
        raise InvalidFileError(msg) from None
    if _depth(decoded) > _DEEPEST:
        msg = "the header is nested too deeply to read"
        raise InvalidFileError(msg)
    try:
        header = json.loads(decoded, object_pairs_hook=_names_once)
    except InvalidFileError:
        raise
    except ValueError:
        # Not JSON, or a number with more digits than Python reads.
        msg = "the header cannot be read as JSON"
        raise InvalidFileError(msg) from None
    # json gives plain dicts, lists, strings and numbers, so isinstance can be trusted.
    if not isinstance(header, dict):
        msg = "the header is not a JSON object"
        raise InvalidFileError(msg)
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(
        isinstance(value, str) for value in metadata.values()
    ):
        msg = "the header's __metadata__ is not an object of text"
        raise InvalidFileError(msg)
    return header


def _depth(text: str) -> int:
    """Return how deeply the brackets of a JSON text nest, leaving out those in strings.

    Every step runs in C: one regular expression removes the strings and everything else
    that is not a bracket, and the running depth is a sum over the brackets left.
    """
    brackets = _NOT_A_BRACKET.sub("", text)
    return max(accumulate(map(_STEPS.__getitem__, brackets), initial=0))


def _names_once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a JSON object, refusing a name given twice: the last would hide the first."""
    built: dict[str, object] = {}
    for name, value in pairs:
        if name in built:
            msg = f"the header names {name!r} twice"
            raise InvalidFileError(msg)
        built[name] = value
    return built


def _tensor(name: str, entry: object, size: int) -> _Tensor:
    """Check the description of one tensor and return where it lies."""
    if not isinstance(entry, dict) or not isinstance(entry.get("dtype"), str):
        msg = f"tensor {name!r} has no dtype"
        raise InvalidFileError(msg)
    offsets = entry.get("data_offsets")
    if not _whole_numbers(offsets) or len(offsets) != 2:  # noqa: PLR2004
        msg = f"tensor {name!r} has no valid data_offsets"
        raise InvalidFileError(msg)
    begin, end = offsets
    if end < begin:
        msg = f"tensor {name!r} ends at byte {end}, before it begins at byte {begin}"
        raise InvalidFileError(msg)
    if end > size:
        msg = f"tensor {name!r} lies at bytes {begin} to {end}, outside the {size} bytes of data"
        raise InvalidFileError(msg)
    shape = entry.get("shape")
    if not _whole_numbers(shape):
        msg = f"tensor {name!r} has no valid shape"
        raise InvalidFileError(msg)
    # Only packed tensors are checked against their bytes: each other dtype has its own
    # size per element, and the format keeps adding dtypes.
    packed = entry["dtype"] == _PACKED
    if packed and not _takes(shape, end - begin):
        msg = f"tensor {name!r} takes {end - begin} bytes, which does not match its shape"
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
    reached, last = 0, None
    for begin, end, name in by_place:
        if begin < reached:
            msg = f"tensor {name!r} begins at byte {begin}, inside tensor {last!r}"
            raise InvalidFileError(msg)
        _refuse_unused(reached, begin)
        reached, last = end, name
    _refuse_unused(reached, size)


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
            msg = f"the file ended before tensor {name!r} did"
            raise InvalidFileError(msg)
        seen.update(piece)
        left -= len(piece)
    plus = zeros = minus = 0
    for byte, times in seen.items():
        weights = _weights_in_byte(byte)
        if weights is None:
            msg = f"tensor {name!r} has a byte {byte:#010b} that does not hold four weights"
            raise NotTernaryError(msg)
        plus += weights.plus * times
        zeros += weights.zeros * times
        minus += weights.minus * times
    return Weights(plus=plus, zeros=zeros, minus=minus)
