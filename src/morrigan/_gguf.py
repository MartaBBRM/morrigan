"""Counting the ternary weights in a GGUF file, as llama.cpp and bitnet.cpp write them."""

from __future__ import annotations

import os
from collections import Counter
from functools import partial
from itertools import pairwise
from typing import TYPE_CHECKING, BinaryIO, NamedTuple

from morrigan._errors import InvalidFileError
from morrigan._files import (
    add_up,
    begins_inside,
    beyond_the_data,
    count_packed,
    four_weights,
    opened,
    pieces,
    refuse_unused,
    shown,
)
from morrigan._packing import PQ2_0, PTQ1_0, Q2_0, TQ1_0, TQ2_0, Packing
from morrigan._weights import Tensor, Weights
from morrigan._words import amount

if TYPE_CHECKING:
    from collections.abc import Callable

_MAGIC = b"GGUF"
# Version 2 lays a file out the same way, but the ternary types came after version 3.
_VERSION = 3
# Version 3 written by a big-endian machine: its bytes come the other way round.
_BIG_ENDIAN_VERSION = 3 << 24
_MOST_DIMENSIONS = 4
# The longest key and tensor name come from GGUF's description, 65,535 and 64 bytes, not
# from llama.cpp, which takes keys of up to 1 GiB and names of up to 63 bytes, as it ends
# each with a zero. No count depends on a name, so the format's own limits are enough: they
# only keep a damaged length from filling the memory. A dimension is stored in 64 bits, but
# llama.cpp reads it as a signed number, so one of 2**63 or more cannot come from a file it
# loads.
_LONGEST_KEY = 65_535
_LONGEST_TENSOR_NAME = 64
_LARGEST_DIMENSION = 2**63 - 1
_ALIGNMENT_KEY = "general.alignment"
_DEFAULT_ALIGNMENT = 32

# Metadata values, by the number GGUF gives their type: the size of each fixed-size one.
_FIXED_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_UINT32 = 4
_TEXT = 8
_ARRAY = 9
# A text takes at least the 8 bytes of its length.
_SMALLEST_TEXT = 8
# The fewest bytes a metadata entry takes (a key's length, a key of 1 byte, a type and a
# byte of value), and a tensor's description (a name's length, the number of dimensions,
# a type and an offset).
_SMALLEST_ENTRY = 8 + 1 + 4 + 1
_SMALLEST_TENSOR = 8 + 4 + 4 + 8

# Tensor types, by the number ggml gives them. TQ1_0, TQ2_0, Q2_0 and PTQ1_0 are
# llama.cpp's, and PQ2_0 is PrismML's. I2_S is 36 in bitnet.cpp's copy of ggml and in
# ik_llama.cpp's; llama.cpp gave 36 to IQ4_NL_4_4 and has since taken it out of files.
# Copies of ggml, and llama.cpp itself over time, give numbers from 37 on to different
# types, so only these are counted, and the other meanings of their numbers are known.
# As llama.cpp, PrismML's copy and ik_llama.cpp stood on 2026-12-21:
# - 42 is Q2_0 in all three, but TL2 in bitnet.cpp's copy, a ternary type whose bytes
#   Morrigan does not read.
# - 142 is PQ2_0 in PrismML's copy and in ik_llama.cpp.
# - 143 is PTQ1_0 in all three; the type comes from PrismML.
# - ik_llama.cpp also has these ternary types repacked for its own kernels, such as
#   PQ2_0_R8 (160) and PTQ1_0_R8 (161): Morrigan does not read them, so a tensor of one
#   is left out, like any other type it does not count.
# In 2024, ik_llama.cpp numbered two ternary types of its own, since dropped
# (ikawrakow/ik_llama.cpp#106, October): IQ2_TN, 256 weights in 66 bytes, first 41
# (ikawrakow/ik_llama.cpp#13), then for a while 42, then 142 from September
# (ikawrakow/ik_llama.cpp#44); and IQ1_TN, 256 weights in 54 bytes, 143 from September.
# A tensor of TL2, IQ2_TN or IQ1_TN is read as the type its number has here: a large one
# takes a different number of bytes and is refused, but a small one can fit in the
# padding before the next tensor and is then counted in the wrong layout, or refused for
# a code that stands for 2.
_TQ1_0 = 34
_TQ2_0 = 35
_I2_S = 36
_Q2_0 = 42
_PQ2_0 = 142
_PTQ1_0 = 143


class _Part(NamedTuple):
    """A range of places in a block, the weights each byte there holds, and how to read them."""

    places: range
    holds: int
    weights_of: Callable[[int, str], Weights]


class _Blocks(NamedTuple):
    """How a type keeps its weights: in blocks, each with its own scale.

    The weights in a block and the bits it takes come from the type's packing, so they
    are written in one place, for counting bits and for reading files alike.
    """

    packing: Packing
    parts: tuple[_Part, ...]

    @property
    def weights(self) -> int:
        """Give the number of weights in a block."""
        return self.packing.weights

    @property
    def size(self) -> int:
        """Give the bytes a block takes."""
        return self.packing.bits // 8


def _trits(byte: int, _name: str, *, digits: int) -> Weights:
    """Give the `digits` weights a byte holds in base 3.

    llama.cpp stores the weights, plus one, as the digits of a number below 243, the
    first one most significant, scaled to a byte. It reads digit n back as
    (byte * 3**n mod 256) * 3 // 256, which gives a digit for any byte, so no byte is
    refused, and the name of the tensor, which every way of reading a byte is given for
    its messages, goes unused. A byte of four weights holds a fifth digit that is no
    weight, and is left out.
    """
    return Weights.of(((byte * 3**n) % 256 * 3 >> 8) - 1 for n in range(digits))


# Each block has a scale, a 16-bit float.
_SCALE = 2


def _two_bits(packing: Packing, *, scale_first: bool) -> _Blocks:
    """Lay out a block of weights four to a byte, with its scale first or last.

    Every byte but the scale's holds four weights, so the packing's size gives them all.
    """
    codes = packing.bits // 8 - _SCALE
    start = _SCALE if scale_first else 0
    return _Blocks(packing, parts=(_Part(range(start, start + codes), 4, four_weights),))


def _base_3(packing: Packing) -> _Blocks:
    """Lay out a block of TQ1_0's packing: bytes of five weights, then of four, then the scale.

    As llama.cpp lays it out, one byte for every 64 weights holds four, and the rest of
    the weights go five to a byte before them.
    """
    fours = packing.weights // 64
    fives = (packing.weights - 4 * fours) // 5
    return _Blocks(
        packing,
        parts=(
            _Part(range(fives), 5, partial(_trits, digits=5)),
            _Part(range(fives, fives + fours), 4, partial(_trits, digits=4)),
        ),
    )


# TQ2_0 puts the scale after the weights, Q2_0 and PQ2_0 before them. The weights of a
# byte are spread over its part of the block, which changes no count.
_BLOCKS = {
    _TQ2_0: _two_bits(TQ2_0, scale_first=False),
    _TQ1_0: _base_3(TQ1_0),
    _Q2_0: _two_bits(Q2_0, scale_first=True),
    _PQ2_0: _two_bits(PQ2_0, scale_first=True),
    _PTQ1_0: _base_3(PTQ1_0),
}

# I2_S keeps a whole tensor four weights to a byte, then 32 bytes that hold its scale, a
# 32-bit float, and padding. An empty tensor takes no bytes at all, not even those 32.
_I2_S_WEIGHTS_PER_BYTE = 4
_I2_S_SCALE = 32


def read_gguf(path: str | os.PathLike[str]) -> dict[str, Tensor]:
    """Count the ternary weights in every tensor of a GGUF file in a type that can hold them.

    Six types are counted. TQ2_0 is llama.cpp's type of 2 bits a weight; TQ1_0 and PTQ1_0,
    also llama.cpp's, pack most weights five to a byte, in base 3, in blocks of 256 and 128
    weights. I2_S is the type bitnet.cpp uses for BitNet b1.58 models, also 2 bits a weight.
    Q2_0, llama.cpp's, and PQ2_0, PrismML's, keep 2 bits a weight in blocks of 64 and 128
    weights; their fourth code stands for 2, so a tensor that uses it is not ternary and
    raises NotTernaryError. The quantizers of llama.cpp and PrismML scale each block by its
    largest weight and never write that code, so any model they store in these types is
    counted as ternary, whether or not it was trained to be; the code for 2 can only come
    from another program. Weights are counted as they are stored: the scales, one for each
    block or one for the whole tensor in I2_S, are not read, and a scale of zero still
    leaves the weights it multiplies counted as stored. Each tensor comes with its number of
    outputs, as GGUF gives the length of a row first and the number of rows after it, and
    with its scaled sums: one for each block, or in I2_S, with one scale for the tensor, one
    for each output. bitnet.cpp puts the weights of a byte in a different order on different
    machines; for counting them, which ones they are does not matter. Other tensors, such as
    embeddings and norms, are left out, and so are types that other programs number
    differently, among them bitnet.cpp's TL1. Types 42, 142 and 143 are read as Q2_0, PQ2_0
    and PTQ1_0, though other programs gave those numbers to other types: bitnet.cpp to TL2,
    and ik_llama.cpp in 2024 to IQ2_TN and IQ1_TN. A large tensor of those is refused, but a
    small one can be counted in the wrong layout.

    Only version 3 of GGUF, little-endian, is read. A damaged or malformed file raises
    InvalidFileError, as does a file that changes while it is read, as far as its size and
    times show: written to, or changed in any other way the system notes for it, such as its
    permissions, or replaced at its path. A byte with the code for 2 raises NotTernaryError.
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
        >>> read_gguf(file.name)["layer.weight"]
        Tensor(weights=Weights(plus=2, zeros=4, minus=2), outputs=1, scaled_sums=1)
        >>> import os; os.remove(file.name)

    """
    with opened(path) as (file, size):
        header = _Header(file, size)
        _check_start(header)
        tensor_count = header.number(8)
        entry_count = header.number(8)
        _refuse_more_than_fits(
            entry_count, _SMALLEST_ENTRY, ("metadata entry", "metadata entries"), header
        )
        alignment = _read_metadata(header, entry_count)
        _refuse_more_than_fits(tensor_count, _SMALLEST_TENSOR, ("tensor", "tensors"), header)
        tensors = _read_tensors(header, tensor_count)
        start = _padded(file.tell(), alignment)
        _check_layout(tensors, alignment, max(0, size - start))
        return {
            tensor.name: Tensor(
                _count(file, start, tensor),
                outputs=tensor.outputs,
                scaled_sums=tensor.scaled_sums,
            )
            for tensor in tensors
            if tensor.counted
        }


class _Header:
    """The header of an open GGUF file, read in order, never past the end of the file."""

    def __init__(self, file: BinaryIO, size: int) -> None:
        # The file was just opened, so all of it is left to read.
        self._file = file
        self.left = size

    def _use(self, count: int) -> None:
        """Count the next `count` bytes as read, if the file has that many left."""
        if count > self.left:
            msg = "the file ended inside its header"
            raise InvalidFileError(msg)
        self.left -= count

    def take(self, count: int) -> bytes:
        """Read the next `count` bytes."""
        self._use(count)
        taken = self._file.read(count)
        # The file can lose bytes after it was measured.
        if len(taken) < count:
            msg = "the file ended inside its header"
            raise InvalidFileError(msg)
        return taken

    def skip(self, count: int) -> None:
        """Pass over the next `count` bytes without reading them."""
        self._use(count)
        self._file.seek(count, os.SEEK_CUR)

    def number(self, size: int) -> int:
        """Read an unsigned whole number of `size` bytes, little-endian."""
        return int.from_bytes(self.take(size), "little")

    def name(self, longest: int, what: str) -> str:
        """Read a key or a tensor's name: UTF-8, as GGUF requires, of at most `longest` bytes.

        The length is checked before the text is read, so a damaged length cannot fill
        the memory.
        """
        length = self.number(8)
        if length > longest:
            msg = (
                f"the header has {what} of {amount(length, 'byte')},"
                f" more than the {longest} GGUF allows"
            )
            raise InvalidFileError(msg)
        try:
            return self.take(length).decode()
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


def _refuse_more_than_fits(
    count: int, smallest: int, what: tuple[str, str], header: _Header
) -> None:
    """Refuse a count of entries that the rest of the file is too short to hold.

    Checking it first stops a damaged count from running a loop billions of times.
    """
    if count * smallest > header.left:
        msg = f"the header claims {amount(count, *what)}, more than the file can hold"
        raise InvalidFileError(msg)


def _read_metadata(header: _Header, count: int) -> int:
    """Pass over the metadata, checking its form, and return the alignment it sets."""
    alignment = _DEFAULT_ALIGNMENT
    keys: set[str] = set()
    for _ in range(count):
        key = header.name(_LONGEST_KEY, "a key")
        # llama.cpp refuses an empty key too.
        if not key:
            msg = "the header has an empty metadata key"
            raise InvalidFileError(msg)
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
    """Pass over one metadata value, checking only its form.

    An array holds numbers or texts. GGUF's description allows arrays of arrays, but
    llama.cpp refuses them, so no file it loads has one, and Morrigan refuses them too.
    Texts are passed over without being decoded: no count depends on them. A value that
    runs past the end of the file is refused where its bytes are counted, as every part
    of the header is; only the number of texts in an array is checked before, so that a
    damaged number cannot run a long loop.
    """
    count = 1
    if kind == _ARRAY:
        kind = header.number(4)
        count = header.number(8)
        if kind == _ARRAY:
            msg = f"metadata {shown(key)} is an array of arrays, which llama.cpp does not load"
            raise InvalidFileError(msg)
        if kind == _TEXT and count * _SMALLEST_TEXT > header.left:
            msg = f"metadata {shown(key)} has an array longer than the rest of the file"
            raise InvalidFileError(msg)
    if kind == _TEXT:
        for _ in range(count):
            header.skip(header.number(8))
    elif kind in _FIXED_SIZE:
        header.skip(count * _FIXED_SIZE[kind])
    else:
        msg = f"metadata {shown(key)} has a value of unknown type {kind}"
        raise InvalidFileError(msg)


class _Tensor(NamedTuple):
    """A tensor as the header describes it."""

    name: str
    kind: int
    weights: int
    offset: int
    outputs: int
    row: int

    @property
    def scaled_sums(self) -> int:
        """Tell how many sums of a counted tensor are scaled: one a block, one a row in I2_S."""
        if self.kind in _BLOCKS:
            return self.weights // _BLOCKS[self.kind].weights
        return self.outputs if self.row else 0

    @property
    def counted(self) -> bool:
        """Tell whether the tensor's weights are counted."""
        return self.kind in _BLOCKS or self.kind == _I2_S

    @property
    def size(self) -> int:
        """Tell how many bytes a counted tensor takes."""
        if self.kind in _BLOCKS:
            blocks = _BLOCKS[self.kind]
            return self.weights // blocks.weights * blocks.size
        return self.weights // _I2_S_WEIGHTS_PER_BYTE + _I2_S_SCALE if self.weights else 0


def _read_tensors(header: _Header, count: int) -> list[_Tensor]:
    """Read the description of every tensor, in the order the header gives them."""
    tensors: list[_Tensor] = []
    names: set[str] = set()
    for _ in range(count):
        name = header.name(_LONGEST_TENSOR_NAME, "a tensor name")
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
    if any(length > _LARGEST_DIMENSION for length in shape):
        msg = f"tensor {shown(name)} has a dimension of 2**63 or more"
        raise InvalidFileError(msg)
    row = shape[0] if shape else 1
    outputs = 1
    for length in shape[1:]:
        outputs *= length
    weights = row * outputs
    if kind in _BLOCKS and row % _BLOCKS[kind].weights:
        msg = (
            f"tensor {shown(name)} has rows of {amount(row, 'weight')},"
            f" not whole blocks of {_BLOCKS[kind].weights}"
        )
        raise InvalidFileError(msg)
    if kind == _I2_S and weights % _I2_S_WEIGHTS_PER_BYTE:
        msg = f"tensor {shown(name)} has a number of weights that is not a multiple of 4"
        raise InvalidFileError(msg)
    return _Tensor(name=name, kind=kind, weights=weights, offset=offset, outputs=outputs, row=row)


def _padded(place: int, alignment: int) -> int:
    """Round `place` up to a multiple of `alignment`."""
    return -(-place // alignment) * alignment


def _check_layout(tensors: list[_Tensor], alignment: int, size: int) -> None:
    """Check where the tensors lie, as far as the counted ones need.

    GGUF lays the tensors out in the order the header gives them, the first at the start
    of the data and each at a multiple of the alignment. The bytes a counted tensor takes
    are known, so the next tensor must begin right after them, padding aside, and they
    must lie inside the data: otherwise two tensors would share weights, or some bytes
    would belong to none. The size of other tensors depends on types Morrigan does not
    read, so after them only the order is checked. Bytes after the last tensor are not
    checked either: llama.cpp reads only the bytes the tensors take, and the last tensor
    may be of a type whose size Morrigan does not know.
    """
    if tensors:
        refuse_unused(0, tensors[0].offset)
    for tensor in tensors:
        if tensor.offset % alignment:
            msg = (
                f"tensor {shown(tensor.name)} begins at byte {tensor.offset} of the data,"
                f" not a multiple of {alignment}"
            )
            raise InvalidFileError(msg)
        if tensor.counted and tensor.offset + tensor.size > size:
            raise beyond_the_data(tensor.name, size)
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
            raise begins_inside(second.name, second.offset, first.name)
        refuse_unused(_padded(end, alignment), second.offset)


def _count(file: BinaryIO, start: int, tensor: _Tensor) -> Weights:
    """Count the weights of one counted tensor, which lies at `start` plus its offset."""
    begin = start + tensor.offset
    if tensor.kind == _I2_S:
        return count_packed(file, begin, tensor.weights // _I2_S_WEIGHTS_PER_BYTE, tensor.name)
    # The bytes of each part are tallied block by block, leaving the scales out: each
    # piece is a whole number of blocks, so a place in a block falls every `size` bytes.
    blocks = _BLOCKS[tensor.kind]
    tallies: dict[_Part, Counter[int]] = {part: Counter() for part in blocks.parts}
    for piece in pieces(file, begin, tensor.size, tensor.name, blocks.size):
        for part, tallied in tallies.items():
            for place in part.places:
                tallied.update(piece[place :: blocks.size])
    return sum(
        (add_up(tallied, part.weights_of, tensor.name) for part, tallied in tallies.items()),
        Weights(plus=0, zeros=0, minus=0),
    )
