"""Counting the ternary weights packed in a safetensors file."""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from typing import TYPE_CHECKING, BinaryIO, TypeGuard

from morrigan._errors import InvalidFileError, NotTernaryError
from morrigan._weights import Weights

if TYPE_CHECKING:
    from collections.abc import Mapping

# The safetensors format caps its header at 100 MB, so a larger size means a damaged file.
_HEADER_LIMIT = 100_000_000

# Weights are read this many bytes at a time, so a large tensor never fills the memory.
_CHUNK = 1 << 24

_PACKED = "U8"

# Each weight takes 2 bits and is stored plus one: 0, 1 and 2 stand for -1, 0 and 1.
_MINUS, _ZERO, _PLUS, _NOT_A_WEIGHT = range(4)


def _weights_in_byte(byte: int) -> Weights | None:
    """Return the four weights packed in `byte`, or None if it holds something else."""
    codes = [(byte >> shift) & _NOT_A_WEIGHT for shift in (0, 2, 4, 6)]
    if _NOT_A_WEIGHT in codes:
        return None
    return Weights(plus=codes.count(_PLUS), zeros=codes.count(_ZERO), minus=codes.count(_MINUS))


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
        entries = {
            name: _entry(name, entry) for name, entry in header.items() if name != "__metadata__"
        }
        return {
            name: _count(file, start, _offsets(name, entry, size), name)
            for name, entry in entries.items()
            if entry["dtype"] == _PACKED
        }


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
        header = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        msg = "the header is not valid JSON"
        raise InvalidFileError(msg) from None
    if not isinstance(header, dict):
        msg = "the header is not a JSON object"
        raise InvalidFileError(msg)
    return header


def _entry(name: str, entry: object) -> dict[str, object]:
    """Return the description of one tensor, checked to have a dtype."""
    if not isinstance(entry, dict) or not isinstance(entry.get("dtype"), str):
        msg = f"tensor {name!r} has no dtype"
        raise InvalidFileError(msg)
    return entry


def _offsets(name: str, entry: dict[str, object], size: int) -> range:
    """Return where a packed tensor lies in the data, checked against its shape."""
    shape = entry.get("shape")
    offsets = entry.get("data_offsets")
    if not _whole_numbers(shape):
        msg = f"tensor {name!r} has no valid shape"
        raise InvalidFileError(msg)
    if not _whole_numbers(offsets) or len(offsets) != 2:  # noqa: PLR2004
        msg = f"tensor {name!r} has no valid data_offsets"
        raise InvalidFileError(msg)
    begin, end = offsets
    if not begin <= end <= size:
        msg = f"tensor {name!r} lies at bytes {begin} to {end}, outside the {size} bytes of data"
        raise InvalidFileError(msg)
    if end - begin != math.prod(shape):
        msg = (
            f"tensor {name!r} has shape {shape}, so {math.prod(shape)} bytes, "
            f"but takes {end - begin}"
        )
        raise InvalidFileError(msg)
    return range(begin, end)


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
