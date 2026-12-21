"""Counting the ternary weights packed in a safetensors file."""

from __future__ import annotations

import json
import re
from itertools import pairwise
from typing import TYPE_CHECKING, BinaryIO, NamedTuple, TypeGuard

from morrigan._errors import InvalidFileError, InvalidNumberError
from morrigan._files import (
    begins_inside,
    beyond_the_data,
    count_packed,
    opened,
    refuse_unused,
    shown,
)
from morrigan._floats import FLOATS, MOST_SCALES, Matrix, count_floats
from morrigan._numbers import whole
from morrigan._weights import Tensor
from morrigan._words import amount, number

if TYPE_CHECKING:
    import os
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

# 2**64 - 1, the largest offset or size the format can hold, has 20 digits.
_MOST_DIGITS = 20

_PACKED = "U8"
_WEIGHTS_PER_BYTE = 4
# Floats are counted in matrices only: a vector of ones, such as a norm, is no weights.
_MATRIX = 2


def read_safetensors(path: str | os.PathLike[str], *, float_scales: int = 0) -> dict[str, Tensor]:
    """Count the ternary weights in every packed tensor of a safetensors file, or of floats.

    A packed tensor is stored as bytes (dtype U8), four weights to a byte, as models of the
    BitNet b1.58 family are published. Every tensor of bytes is taken for one, so a file
    must hold no other: bytes of another kind, such as a mask, would be counted as weights,
    or have the whole file refused for a code for 2. Other tensors, such as embeddings,
    norms and scales, are not ternary and are left out. Only the bytes of packed tensors are
    read, a piece at a time. Packing pads a tensor whose rows do not come in fours, and such
    padding would be counted as weights; BitNet b1.58 2B4T needs none. The four weights of a
    byte come from four different rows in the published models, so each tensor comes with
    four outputs for every row of bytes, the first dimension of its shape, and with one
    scaled sum for each output: those models keep one scale for each tensor, in a tensor of
    its own, which is not read, and it scales the sum of every row.

    Some ternary models are published unpacked instead, as floats: TriLM keeps each weight
    as zero or plus or minus a scale, in 16-bit floats. With `float_scales` above zero,
    every matrix of floats (dtype F16, BF16 or F32, two dimensions) is read too, and counted
    if it holds such weights with at most `float_scales` different scales: TriLM has as many
    as the parts it was trained in, up to 6. Any matrix of floats would hold ternary weights
    if each could have a scale of its own, so the limit is what tells them apart; a matrix
    with more scales, or with an infinity or NaN, is left out, as are vectors, such as
    norms. The limit is at most 65,536, which any matrix of 16-bit floats fits. Each row is
    an output, with as many scaled sums as scales, the fewest multiplications its values
    need. Reading floats takes time, as each matrix is read until it shows it holds no
    ternary weights, so it is off by default.

    A damaged or malformed file raises InvalidFileError, as does a file that changes while
    it is read, as far as its size and times show: written to, or changed in any other way
    the system notes for it, such as its permissions, or replaced at its path. A byte with
    the code for 2 raises NotTernaryError. The path must lead to a regular file, which can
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
        >>> read_safetensors(file.name)["layer.weight"]
        Tensor(weights=Weights(plus=2, zeros=4, minus=2), outputs=4, scaled_sums=4)
        >>> import os; os.remove(file.name)

    """
    # The limit is checked first: a wrong one is a wrong call, whatever the file.
    most_scales = whole(float_scales, "float_scales")
    if most_scales > MOST_SCALES:
        msg = f"float_scales must be at most {MOST_SCALES}, not {number(most_scales)}"
        raise InvalidNumberError(msg)
    with opened(path) as (file, file_size):
        header = _header(file)
        start = file.tell()
        size = file_size - start
        if size < 0:
            msg = "the file is shorter than its header"
            raise InvalidFileError(msg)
        tensors = {
            name: _tensor(name, entry, size, floats=most_scales > 0)
            for name, entry in header.items()
        }
        _check_layout(tensors, size)
        counted: dict[str, Tensor] = {}
        for name, tensor in tensors.items():
            begin = start + tensor.place.start
            if tensor.packed:
                counted[name] = Tensor(
                    count_packed(file, begin, len(tensor.place), name),
                    # Each byte holds a weight of four rows, so a row of bytes is four outputs.
                    outputs=_WEIGHTS_PER_BYTE * tensor.rows,
                    # The one scale of the tensor scales the sum of every row.
                    scaled_sums=_WEIGHTS_PER_BYTE * tensor.rows if tensor.place else 0,
                )
            elif tensor.matrix is not None:
                floats = count_floats(file, begin, tensor.matrix, name, most_scales)
                if floats is not None:
                    counted[name] = floats
        return counted


class _Tensor(NamedTuple):
    """Where a tensor lies, whether it holds packed ternary weights, and its first dimension."""

    packed: bool
    place: range
    rows: int
    # A matrix of floats to count, None for any other tensor.
    matrix: Matrix | None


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
        msg = f"the header claims {amount(length, 'byte')}, more than safetensors allows"
        raise InvalidFileError(msg)
    text = file.read(length)
    if len(text) < length:
        msg = (
            f"the header claims {amount(length, 'byte')},"
            f" but the file ends after {amount(len(text), 'byte')}"
        )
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
            msg = f"the header names {shown(name)} twice"
            raise InvalidFileError(msg)
        built[name] = value
    return built


def _tensor(name: str, entry: object, size: int, *, floats: bool) -> _Tensor:
    """Check the description of one tensor and return where it lies.

    With `floats`, a matrix of floats is to be counted too, and checked against its bytes.
    """
    if not isinstance(entry, dict):
        msg = f"tensor {shown(name)} is not described by a JSON object"
        raise InvalidFileError(msg)
    if "dtype" not in entry:
        msg = f"tensor {shown(name)} has no dtype"
        raise InvalidFileError(msg)
    if not isinstance(entry["dtype"], str):
        msg = f"tensor {shown(name)} has a dtype that is not text"
        raise InvalidFileError(msg)
    offsets = entry.get("data_offsets")
    if not _whole_numbers(offsets) or len(offsets) != 2:  # noqa: PLR2004
        msg = f"tensor {shown(name)} has no valid data_offsets"
        raise InvalidFileError(msg)
    begin, end = offsets
    # Offsets past the data stay out of the message: they can have any number of digits.
    if max(begin, end) > size:
        raise beyond_the_data(name, size)
    if end < begin:
        msg = f"tensor {shown(name)} ends at byte {end}, before it begins at byte {begin}"
        raise InvalidFileError(msg)
    shape = entry.get("shape")
    if not _whole_numbers(shape):
        msg = f"tensor {shown(name)} has no valid shape"
        raise InvalidFileError(msg)
    # Only tensors to count are checked against their bytes: the format keeps adding
    # dtypes, each with its own size per element.
    dtype = entry["dtype"]
    packed = dtype == _PACKED
    matrix = (
        Matrix(shape[0], shape[1], FLOATS[dtype])
        if floats and dtype in FLOATS and len(shape) == _MATRIX
        else None
    )
    element = matrix.floats.size if matrix else 1
    if (packed or matrix) and not _takes(shape, end - begin, element):
        msg = f"tensor {shown(name)} has a byte count that does not match its shape"
        raise InvalidFileError(msg)
    return _Tensor(
        packed=packed,
        place=range(begin, end),
        rows=shape[0] if shape else 1,
        matrix=matrix,
    )


def _takes(shape: list[int], taken: int, element: int) -> bool:
    """Tell whether a shape takes exactly `taken` bytes, `element` bytes an element.

    The product is never written out, and multiplying stops as soon as it passes
    `taken`: a header can list millions of dimensions, whose full product would take
    longer to work out the more of them there are.
    """
    if 0 in shape:
        return taken == 0
    used = element
    for size in shape:
        used *= size
        if used > taken:
            return False
    return used == taken


def _check_layout(tensors: Mapping[str, _Tensor], size: int) -> None:
    """Check that the tensors cover the data exactly, as safetensors requires.

    Two tensors that claim the same bytes would have their weights counted twice, and
    bytes that belong to no tensor mean the file is damaged or was put together by hand.
    """
    by_place = sorted(
        (tensor.place.start, tensor.place.stop, name) for name, tensor in tensors.items()
    )
    if not by_place:
        refuse_unused(0, size)
        return
    refuse_unused(0, by_place[0][0])
    # Sorted by where they begin, a tensor that shares bytes with any later one shares
    # them with the next one too, so comparing neighbours is enough.
    for (_, end, first), (begin, _, second) in pairwise(by_place):
        if begin < end:
            raise begins_inside(second, begin, first)
        refuse_unused(end, begin)
    refuse_unused(by_place[-1][1], size)


def _whole_numbers(value: object) -> TypeGuard[list[int]]:
    """Tell whether `value` is a JSON list of whole numbers of zero or more."""
    return isinstance(value, list) and all(type(item) is int and item >= 0 for item in value)
