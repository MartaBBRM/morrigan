"""Counting the ternary weights in a GGUF file, as llama.cpp and bitnet.cpp write them."""

from __future__ import annotations

import os
from collections import Counter
from itertools import pairwise
from typing import TYPE_CHECKING, BinaryIO, NamedTuple

from morrigan._errors import InvalidFileError
from morrigan._files import four_to_a_byte, in_bytes, opened, pieces, shown, tally

if TYPE_CHECKING:
    from morrigan._weights import Weights

_MAGIC = b"GGUF"
# Version 2 lays a file out the same way, but the ternary types came after version 3.
_VERSION = 3
# Version 3 written by a big-endian machine: its bytes come the other way round.
_BIG_ENDIAN_VERSION = 3 << 24
_MOST_DIMENSIONS = 4
_ALIGNMENT_KEY = "general.alignment"
_DEFAULT_ALIGNMENT = 32

# Metadata values, by the number GGUF gives their type: the size of each fixed-size one.
_FIXED_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_UINT32 = 4
_TEXT = 8
_ARRAY = 9
# The fewest bytes a value of each type takes: a text is at least its length, an array at
# least the type and the number of its items.
_SMALLEST = {**_FIXED_SIZE, _TEXT: 8, _ARRAY: 12}
# The fewest bytes a metadata entry takes (a key's length, a type and a byte of value),
# and a tensor's description (a name's length, the number of dimensions, a type and an
# offset).
_SMALLEST_ENTRY = 8 + 4 + 1
_SMALLEST_TENSOR = 8 + 4 + 4 + 8

# Tensor types, by the number ggml gives them. TQ1_0 and TQ2_0 are llama.cpp's; I2_S is
# bitnet.cpp's, in its own copy of ggml, and llama.cpp leaves 36 unused. Programs that
# copy ggml give other numbers their own types, so a number above 36 can mean one type
# in one program and another in the next: such tensors are left out with the rest.
_TQ1_0 = 34
_TQ2_0 = 35
_I2_S = 36

# TQ2_0 keeps 256 weights in a block of 66 bytes: 64 bytes of weights, four to a byte,
# then the block's scale as a 16-bit float.
_TQ2_0_WEIGHTS = 256
_TQ2_0_BLOCK = 66
_TQ2_0_CODES = range(64)

# I2_S keeps a whole tensor four weights to a byte, then 32 bytes that hold its scale, a
# 32-bit float, and padding. An empty tensor takes no bytes at all, not even those 32.
_I2_S_WEIGHTS_PER_BYTE = 4
_I2_S_SCALE = 32


def read_gguf(path: str | os.PathLike[str]) -> dict[str, Weights]:
    """Count the ternary weights in every TQ2_0 and I2_S tensor of a GGUF file.

    TQ2_0 is llama.cpp's type for ternary weights, 2 bits each; I2_S is the type
    bitnet.cpp uses for BitNet b1.58 models, also 2 bits a weight. Weights are counted as
    they are stored: the scales, one for each block of 256 weights in TQ2_0 and one for
    the whole tensor in I2_S, are not read, and a scale of zero still leaves the weights
    it multiplies counted as stored. bitnet.cpp puts the weights of a byte in a different
    order on different machines; for counting them, which ones they are does not matter.
    Other tensors, such as embeddings and norms, are left out, and so are types that
    other programs number differently, among them bitnet.cpp's TL1 and TL2. A TQ1_0
    tensor, llama.cpp's other ternary type, raises NotImplementedError for now.

    Only version 3 of GGUF, little-endian, is read. A damaged or malformed file raises
    InvalidFileError, and a byte that does not hold four weights raises NotTernaryError.
    The path must lead to a regular file; a pipe is refused with InvalidFileError, and a
    path that cannot be opened as a file at all raises the usual OSError.

    Example:
        >>> import struct, tempfile
        >>> def text(value):
        ...     return struct.pack("<Q", len(value)) + value
        >>> header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
        >>> # One I2_S tensor of 8 weights: 1 dimension of 8, type 36, at byte 0 of the data.
        >>> header += text(b"layer.weight") + struct.pack("<IQIQ", 1, 8, 36, 0)
        >>> padding = bytes(-len(header) % 32)
        >>> # Weights 1, 0, -1, 0 and 1, -1, 0, 0, stored plus one, then the scale.
        >>> data = bytes([0b01_00_01_10, 0b01_01_00_10]) + struct.pack("<f", 1.0) + bytes(28)
        >>> with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as file:
        ...     _ = file.write(header + padding + data)
        >>> read_gguf(file.name)
        {'layer.weight': Weights(plus=2, zeros=4, minus=2)}
        >>> import os; os.remove(file.name)

    """
    with opened(path) as (file, size):
        header = _Header(file, size)
        _check_start(header)
        tensor_count = header.number(8)
        entry_count = header.number(8)
        _refuse_more_than_fits(entry_count, _SMALLEST_ENTRY, "metadata entries", header)
        alignment = _read_metadata(header, entry_count)
        _refuse_more_than_fits(tensor_count, _SMALLEST_TENSOR, "tensors", header)
        tensors = _read_tensors(header, tensor_count)
        start = _padded(file.tell(), alignment)
        _check_layout(tensors, alignment, max(0, size - start))
        return {tensor.name: _count(file, start, tensor) for tensor in tensors if tensor.counted}


class _Header:
    """The header of an open GGUF file, read in order, never past the end of the file."""

    def __init__(self, file: BinaryIO, size: int) -> None:
        # The file was just opened, so all of it is left to read.
        self._file = file
        self.left = size

    def take(self, count: int) -> bytes:
        """Read the next `count` bytes: a few, or a text whose length was checked."""
        taken = self._file.read(count)
        if len(taken) < count:
            msg = "the file ended inside its header"
            raise InvalidFileError(msg)
        self.left -= count
        return taken

    def skip(self, count: int) -> None:
        """Pass over the next `count` bytes without reading them."""
        if count > self.left:
            msg = "the file ended inside its header"
            raise InvalidFileError(msg)
        self._file.seek(count, os.SEEK_CUR)
        self.left -= count

    def number(self, size: int) -> int:
        """Read an unsigned whole number of `size` bytes, little-endian."""
        return int.from_bytes(self.take(size), "little")

    def text_length(self) -> int:
        """Read the length of a text, which must fit in the rest of the file."""
        length = self.number(8)
        if length > self.left:
            msg = "the header has a text longer than the rest of the file"
            raise InvalidFileError(msg)
        return length

    def name(self) -> str:
        """Read a text that names a metadata entry or a tensor: UTF-8, as GGUF requires."""
        try:
            return self.take(self.text_length()).decode()
        except UnicodeDecodeError:
            msg = "the header has a name that is not UTF-8 text"
            raise InvalidFileError(msg) from None


def _check_start(header: _Header) -> None:
    """Check that the file begins as GGUF version 3 does."""
    if header.left < len(_MAGIC) or header.take(len(_MAGIC)) != _MAGIC:
        msg = "the file does not begin with GGUF"
        raise InvalidFileError(msg)
    version = header.number(4)
    if version == _BIG_ENDIAN_VERSION:
        msg = "the file is a big-endian GGUF, which Morrigan does not read"
        raise InvalidFileError(msg)
    if version != _VERSION:
        msg = f"the file is GGUF version {version}, and Morrigan reads version {_VERSION}"
        raise InvalidFileError(msg)


def _refuse_more_than_fits(count: int, smallest: int, what: str, header: _Header) -> None:
    """Refuse a count of entries that the rest of the file is too short to hold.

    Checking it first stops a damaged count from running a loop billions of times.
    """
    if count * smallest > header.left:
        msg = f"the header claims {count} {what}, more than the file can hold"
        raise InvalidFileError(msg)


def _read_metadata(header: _Header, count: int) -> int:
    """Pass over the metadata, checking its form, and return the alignment it sets."""
    alignment = _DEFAULT_ALIGNMENT
    keys: set[str] = set()
    for _ in range(count):
        key = header.name()
        if key in keys:
            msg = f"the header has the metadata key {shown(key)} twice"
            raise InvalidFileError(msg)
        keys.add(key)
        kind = header.number(4)
        if key == _ALIGNMENT_KEY:
            alignment = _alignment(header, kind)
        else:
            _skip_value(header, key, kind)
    return alignment


def _alignment(header: _Header, kind: int) -> int:
    """Read the alignment of the data: a 32-bit unsigned power of 2, as llama.cpp requires."""
    if kind != _UINT32:
        msg = f"{_ALIGNMENT_KEY} is not a 32-bit unsigned number"
        raise InvalidFileError(msg)
    alignment = header.number(4)
    if alignment == 0 or alignment & (alignment - 1):
        msg = f"{_ALIGNMENT_KEY} is {alignment}, not a power of 2"
        raise InvalidFileError(msg)
    return alignment


def _skip_value(header: _Header, key: str, kind: int) -> None:
    """Pass over one metadata value, arrays of arrays included, checking only its form.

    Texts among the values are passed over without being decoded: no count depends on
    them. Arrays are walked with a list of what is left to read, not by recursion, so
    however deep they nest, the stack does not grow.
    """
    left = [(kind, 1)]
    while left:
        kind, count = left.pop()
        if kind in _FIXED_SIZE:
            header.skip(count * _FIXED_SIZE[kind])
        elif kind == _TEXT:
            for _ in range(count):
                header.skip(header.text_length())
        elif kind == _ARRAY:
            if count > 1:
                left.append((_ARRAY, count - 1))
            inner = header.number(4)
            length = header.number(8)
            if inner not in _SMALLEST:
                _refuse_type(key, inner)
            if length * _SMALLEST[inner] > header.left:
                msg = f"metadata {shown(key)} has an array longer than the rest of the file"
                raise InvalidFileError(msg)
            left.append((inner, length))
        else:
            _refuse_type(key, kind)


def _refuse_type(key: str, kind: int) -> None:
    """Refuse a value of a type GGUF does not define."""
    msg = f"metadata {shown(key)} has a value of unknown type {kind}"
    raise InvalidFileError(msg)


class _Tensor(NamedTuple):
    """A tensor as the header describes it."""

    name: str
    kind: int
    weights: int
    offset: int

    @property
    def counted(self) -> bool:
        """Tell whether the tensor's weights are counted."""
        return self.kind in {_TQ2_0, _I2_S}

    @property
    def size(self) -> int:
        """Tell how many bytes a counted tensor takes."""
        if self.kind == _TQ2_0:
            return self.weights // _TQ2_0_WEIGHTS * _TQ2_0_BLOCK
        return self.weights // _I2_S_WEIGHTS_PER_BYTE + _I2_S_SCALE if self.weights else 0


def _read_tensors(header: _Header, count: int) -> list[_Tensor]:
    """Read the description of every tensor, in the order the header gives them."""
    tensors: list[_Tensor] = []
    names: set[str] = set()
    for _ in range(count):
        name = header.name()
        if name in names:
            msg = f"the header names tensor {shown(name)} twice"
            raise InvalidFileError(msg)
        names.add(name)
        dimensions = header.number(4)
        if dimensions > _MOST_DIMENSIONS:
            msg = (
                f"tensor {shown(name)} has {dimensions} dimensions,"
                f" more than the {_MOST_DIMENSIONS} GGUF allows"
            )
            raise InvalidFileError(msg)
        shape = [header.number(8) for _ in range(dimensions)]
        kind = header.number(4)
        offset = header.number(8)
        tensors.append(_described(name, shape, kind, offset))
    return tensors


def _described(name: str, shape: list[int], kind: int, offset: int) -> _Tensor:
    """Check the shape of a tensor against its type."""
    weights = 1
    for length in shape:
        weights *= length
    if kind == _TQ1_0:
        msg = "Morrigan cannot count TQ1_0 tensors yet"
        raise NotImplementedError(msg)
    if kind == _TQ2_0:
        row = shape[0] if shape else 1
        if row % _TQ2_0_WEIGHTS:
            msg = (
                f"tensor {shown(name)} has rows of {_weights(row)},"
                f" not whole blocks of {_TQ2_0_WEIGHTS}"
            )
            raise InvalidFileError(msg)
    if kind == _I2_S and weights % _I2_S_WEIGHTS_PER_BYTE:
        msg = f"tensor {shown(name)} has {_weights(weights)}, not a multiple of 4"
        raise InvalidFileError(msg)
    return _Tensor(name=name, kind=kind, weights=weights, offset=offset)


def _weights(count: int) -> str:
    """Write a number of weights for a message: 1 weight, 2 weights."""
    return "1 weight" if count == 1 else f"{count} weights"


def _padded(place: int, alignment: int) -> int:
    """Round `place` up to a multiple of `alignment`."""
    return -(-place // alignment) * alignment


def _check_layout(tensors: list[_Tensor], alignment: int, size: int) -> None:
    """Check where the tensors lie, as far as the counted ones need.

    GGUF lays the tensors out in the order the header gives them, each at a multiple of
    the alignment. The bytes a counted tensor takes are known, so the next tensor must
    begin right after them, padding aside, and they must lie inside the data: otherwise
    two tensors would share weights, or some bytes would belong to none. The size of
    other tensors depends on types Morrigan does not read, so after them only the order
    is checked.
    """
    for tensor in tensors:
        if tensor.offset % alignment:
            msg = (
                f"tensor {shown(tensor.name)} begins at byte {tensor.offset} of the data,"
                f" not a multiple of {alignment}"
            )
            raise InvalidFileError(msg)
        if tensor.counted and tensor.offset + tensor.size > size:
            msg = f"tensor {shown(tensor.name)} reaches beyond the {in_bytes(size)} of data"
            raise InvalidFileError(msg)
    for first, second in pairwise(tensors):
        if second.offset < first.offset:
            msg = (
                f"tensor {shown(second.name)} begins at byte {second.offset},"
                f" before tensor {shown(first.name)} at byte {first.offset}"
            )
            raise InvalidFileError(msg)
        if not first.counted:
            continue
        end = first.offset + first.size
        if second.offset < end:
            msg = (
                f"tensor {shown(second.name)} begins at byte {second.offset},"
                f" inside tensor {shown(first.name)}"
            )
            raise InvalidFileError(msg)
        if second.offset > _padded(end, alignment):
            msg = (
                f"bytes {_padded(end, alignment)} to {second.offset}"
                " of the data belong to no tensor"
            )
            raise InvalidFileError(msg)


def _count(file: BinaryIO, start: int, tensor: _Tensor) -> Weights:
    """Count the weights of one counted tensor, which lies at `start` plus its offset."""
    begin = start + tensor.offset
    seen: Counter[int] = Counter()
    if tensor.kind == _I2_S:
        seen = tally(file, begin, tensor.weights // _I2_S_WEIGHTS_PER_BYTE, tensor.name)
    else:
        # TQ2_0: the bytes of weights are tallied block by block, leaving the scales out.
        for piece in pieces(file, begin, tensor.size, tensor.name, _TQ2_0_BLOCK):
            for place in _TQ2_0_CODES:
                seen.update(piece[place::_TQ2_0_BLOCK])
    return four_to_a_byte(seen, tensor.name)
