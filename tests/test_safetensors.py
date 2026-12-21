import json
import os
import struct
import sys
import tempfile
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

import morrigan._files
import morrigan._safetensors
from morrigan import InvalidFileError, NotTernaryError, Tensor, Weights, read_safetensors


def _counts(tensors: dict[str, Tensor]) -> dict[str, Weights]:
    """Keep only the counts of each tensor, for tests about counting."""
    return {name: tensor.weights for name, tensor in tensors.items()}


# Pipes, /dev/fd, folders opened as files and SIGALRM behave differently on Windows, or are
# missing there, so the tests that need them run on POSIX systems only.
_POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX pipes or signals")

# Weights 1, 0, -1, 0 in one byte, stored plus one, lowest bits first.
_ONE_ZERO_MINUS_ZERO = 0b01_00_01_10
_FOUR_ZEROS = 0b01_01_01_01


def _write(path: Path, header: dict[str, Any], data: bytes = b"") -> Path:
    """Write a safetensors file: the header's length, the header, then the data."""
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)
    return path


def _packed(shape: list[int], begin: int, end: int) -> dict[str, Any]:
    return {"dtype": "U8", "shape": shape, "data_offsets": [begin, end]}


def _pack(weights: list[int]) -> bytes:
    """Pack weights four to a byte, in order.

    The published models put weights of four different rows in one byte, which changes
    nothing for counting them.
    """
    codes = [weight + 1 for weight in weights]
    return bytes(
        sum(code << (2 * place) for place, code in enumerate(codes[at : at + 4]))
        for at in range(0, len(codes), 4)
    )


class TestShapes:
    # Each byte holds a weight of four rows, so each row of bytes is four outputs, and the
    # one scale of the tensor multiplies the sum of each.
    @pytest.mark.parametrize(
        ("shape", "outputs", "scales"),
        [
            ([], 4, 4),
            ([2], 8, 8),
            ([2, 3], 8, 8),
            ([1, 2, 3], 4, 4),
            ([0, 3], 0, 0),
            ([2, 0], 8, 0),
        ],
    )
    def test_gives_each_tensor_four_outputs_a_row_and_one_scale_an_output(
        self, tmp_path: Path, shape: list[int], outputs: int, scales: int
    ) -> None:
        size = 1
        for length in shape:
            size *= length
        path = _write(
            tmp_path / "model.safetensors",
            {"layer.weight": _packed(shape, 0, size)},
            bytes([_FOUR_ZEROS] * size),
        )

        assert read_safetensors(path) == {
            "layer.weight": Tensor(
                Weights(plus=0, zeros=4 * size, minus=0),
                outputs=outputs,
                scaled_sums=scales,
            )
        }


class TestCounting:
    def test_counts_each_packed_tensor(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "model.safetensors",
            {"first": _packed([1, 2], 0, 2), "second": _packed([1], 2, 3)},
            bytes([_ONE_ZERO_MINUS_ZERO, _ONE_ZERO_MINUS_ZERO, _FOUR_ZEROS]),
        )

        assert _counts(read_safetensors(path)) == {
            "first": Weights(plus=2, zeros=4, minus=2),
            "second": Weights(plus=0, zeros=4, minus=0),
        }

    def test_leaves_out_tensors_that_are_not_packed(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "model.safetensors",
            {
                "__metadata__": {"format": "pt"},
                "embed.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                "layer.weight": _packed([1], 4, 5),
                "layer.weight_scale": {"dtype": "BF16", "shape": [1], "data_offsets": [5, 7]},
            },
            bytes(4) + bytes([_FOUR_ZEROS]) + bytes(2),
        )

        assert _counts(read_safetensors(path)) == {
            "layer.weight": Weights(plus=0, zeros=4, minus=0)
        }

    def test_counts_a_tensor_of_several_dimensions(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "model.safetensors",
            {"layer": _packed([2, 2], 0, 4)},
            bytes([_FOUR_ZEROS] * 4),
        )

        assert _counts(read_safetensors(path)) == {"layer": Weights(plus=0, zeros=16, minus=0)}

    # A zero after a larger size still makes the tensor empty.
    @pytest.mark.parametrize("shape", [[0, 8], [8, 0]])
    def test_counts_an_empty_tensor_as_no_weights(self, tmp_path: Path, shape: list[int]) -> None:
        path = _write(tmp_path / "model.safetensors", {"empty": _packed(shape, 0, 0)})

        assert _counts(read_safetensors(path)) == {"empty": Weights(plus=0, zeros=0, minus=0)}

    def test_reads_a_file_with_no_tensors(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "model.safetensors", {"__metadata__": {"format": "pt"}})

        assert _counts(read_safetensors(path)) == {}

    def test_takes_the_path_as_text(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "model.safetensors", {"one": _packed([1], 0, 1)}, b"\x55")

        assert _counts(read_safetensors(str(path))) == {"one": Weights(plus=0, zeros=4, minus=0)}

    def test_reads_a_tensor_a_piece_at_a_time(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(morrigan._files, "CHUNK", 2)  # noqa: SLF001
        data = bytes([_ONE_ZERO_MINUS_ZERO] * 5)
        path = _write(tmp_path / "model.safetensors", {"layer": _packed([5], 0, 5)}, data)

        assert _counts(read_safetensors(path)) == {"layer": Weights(plus=5, zeros=10, minus=5)}

    def test_refuses_a_byte_with_the_code_for_2(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "model.safetensors", {"layer": _packed([2], 0, 2)}, b"\x55\x57")

        with pytest.raises(NotTernaryError) as caught:
            read_safetensors(path)

        assert str(caught.value) == (
            "tensor 'layer' has a byte 0b01010111 with the code for 2, not a ternary weight"
        )


@given(st.lists(st.sampled_from([-1, 0, 1])).map(lambda weights: weights[: len(weights) // 4 * 4]))
def test_every_packed_weight_is_counted_once(weights: list[int]) -> None:
    data = _pack(weights)
    # tmp_path cannot be shared by the examples of one @given test.
    with tempfile.TemporaryDirectory() as folder:
        path = _write(
            Path(folder) / "model.safetensors", {"layer": _packed([len(data)], 0, len(data))}, data
        )

        assert _counts(read_safetensors(path)) == {"layer": Weights.of(weights)}


class TestDamagedFiles:
    @pytest.mark.parametrize(
        ("content", "message"),
        [
            (b"", "the file is too short to be safetensors: it has no header length"),
            (struct.pack("<Q", 0), "the header does not begin with {"),
            (b"\x01\x00\x00", "the file is too short to be safetensors: it has no header length"),
            (
                struct.pack("<Q", 100_000_001),
                "the header claims 100000001 bytes, more than safetensors allows",
            ),
            (
                struct.pack("<Q", 100_000_000),
                "the header claims 100000000 bytes, but the file ends after 0 bytes",
            ),
            (
                struct.pack("<Q", 10) + b"{}",
                "the header claims 10 bytes, but the file ends after 2 bytes",
            ),
            (struct.pack("<Q", 3) + b"{x}", "the header cannot be read as JSON"),
            pytest.param(
                struct.pack("<Q", 2) + b"\x80\x81",
                "the header is not UTF-8 text",
            ),
            pytest.param(
                # A byte-order mark and "{}", two bytes each.
                struct.pack("<Q", 6) + "{}".encode("utf-16"),
                "the header is not UTF-8 text",
            ),
            (struct.pack("<Q", 2) + b"[]", "the header does not begin with {"),
        ],
        ids=[
            "empty",
            "empty header",
            "short",
            "huge header",
            "largest header",
            "cut header",
            "not JSON",
            "not text",
            "UTF-16",
            "not an object",
        ],
    )
    def test_refuses_a_damaged_header(self, tmp_path: Path, content: bytes, message: str) -> None:
        path = tmp_path / "model.safetensors"
        path.write_bytes(content)

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == message

    @pytest.mark.parametrize(
        ("entry", "message"),
        [
            pytest.param(
                "U8",
                "tensor 'layer' is not described by a JSON object",
            ),
            ({"shape": [1], "data_offsets": [0, 1]}, "tensor 'layer' has no dtype"),
            pytest.param(
                {"dtype": 8, "shape": [1], "data_offsets": [0, 1]},
                "tensor 'layer' has a dtype that is not text",
            ),
            ({"dtype": "U8", "data_offsets": [0, 1]}, "tensor 'layer' has no valid shape"),
            (_packed([-1], 0, 1), "tensor 'layer' has no valid shape"),
            (
                {"dtype": "U8", "shape": [1.0], "data_offsets": [0, 1]},
                "tensor 'layer' has no valid shape",
            ),
            (
                {"dtype": "U8", "shape": [True], "data_offsets": [0, 1]},
                "tensor 'layer' has no valid shape",
            ),
            ({"dtype": "U8", "shape": [1]}, "tensor 'layer' has no valid data_offsets"),
            (
                {"dtype": "U8", "shape": [1], "data_offsets": [0, 1, 2]},
                "tensor 'layer' has no valid data_offsets",
            ),
            (
                {"dtype": "U8", "shape": [1], "data_offsets": "0-1"},
                "tensor 'layer' has no valid data_offsets",
            ),
            pytest.param(
                _packed([1], 1, 0),
                "tensor 'layer' ends at byte 0, before it begins at byte 1",
            ),
            (
                _packed([2], 1, 3),
                "tensor 'layer' reaches beyond the 2 bytes of data",
            ),
            (
                _packed([2, 3], 1, 2),
                "tensor 'layer' has a byte count that does not match its shape",
            ),
            (_packed([1], 0, 2), "tensor 'layer' has a byte count that does not match its shape"),
        ],
    )
    def test_refuses_a_damaged_tensor(self, tmp_path: Path, entry: Any, message: str) -> None:
        path = _write(tmp_path / "model.safetensors", {"layer": entry}, b"\x55\x55")

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == message

    @pytest.mark.parametrize(
        ("name", "shown"),
        [
            pytest.param(
                "x" * 1000,
                repr("x" * 80) + "…",
            ),
            pytest.param(
                "y" * 81,
                repr("y" * 80) + "…",
            ),
            ("z" * 80, repr("z" * 80)),
        ],
        ids=["long", "one too long", "just short enough"],
    )
    def test_shortens_a_long_name_in_a_message(self, tmp_path: Path, name: str, shown: str) -> None:
        header = {name: {"dtype": "U8", "shape": "none", "data_offsets": [0, 0]}}
        path = _write(tmp_path / "model.safetensors", header)

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == f"tensor {shown} has no valid shape"

    @_POSIX_ONLY
    def test_refuses_something_that_is_not_a_regular_file(self) -> None:
        reading, writing = os.pipe()
        text = json.dumps({"layer": _packed([1], 0, 1)}).encode()
        os.write(writing, struct.pack("<Q", len(text)) + text + b"\x55")
        os.close(writing)
        try:
            with pytest.raises(InvalidFileError) as caught:
                read_safetensors(f"/dev/fd/{reading}")
        finally:
            os.close(reading)

        assert str(caught.value) == "the path does not lead to a regular file"

    @_POSIX_ONLY
    @pytest.mark.usefixtures("no_hang")
    def test_refuses_a_named_pipe_without_waiting(self, tmp_path: Path) -> None:
        path = tmp_path / "model.safetensors"
        os.mkfifo(path)

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "the path does not lead to a regular file"

    def test_keeps_huge_offsets_out_of_a_message(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "model.safetensors", {"layer": _packed([1], 0, 10**19)}, b"\x55")

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "tensor 'layer' reaches beyond the 1 byte of data"

    @_POSIX_ONLY
    def test_cannot_open_a_folder(self, tmp_path: Path) -> None:
        # Python itself refuses to open a folder as a file, with its own OSError.
        with pytest.raises(IsADirectoryError):
            read_safetensors(tmp_path)

    @_POSIX_ONLY
    def test_closes_what_it_refuses(self, tmp_path: Path) -> None:
        path = tmp_path / "model.safetensors"
        os.mkfifo(path)
        before = len(list(Path("/dev/fd").iterdir()))

        with pytest.raises(InvalidFileError):
            read_safetensors(path)

        assert len(list(Path("/dev/fd").iterdir())) == before

    @pytest.mark.parametrize(
        "header",
        [
            b'{"\\ud800": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}',
            (
                b'{"__metadata__": {"k": "\\udfff"}, '
                b'"layer": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}'
            ),
            pytest.param(
                b'{"layer": {"dtype": "\\ud800", "shape": [1], "data_offsets": [0, 1]}}',
            ),
            pytest.param(
                (
                    b'{"layer": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1], '
                    b'"note": "\\udfff"}}'
                ),
            ),
            pytest.param(
                (
                    b'{"layer": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1], '
                    b'"note": ["\\ud800"]}}'
                ),
            ),
        ],
        ids=["in a name", "in metadata", "in a dtype", "in another field", "in a list"],
    )
    def test_refuses_text_that_is_not_unicode(self, tmp_path: Path, header: bytes) -> None:
        path = tmp_path / "model.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x55")

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "the header has text with a lone surrogate"

    def test_refuses_a_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_safetensors(tmp_path / "missing.safetensors")


_DEEP = 100_000


def _deep_list() -> bytes:
    return b'{"a": ' + b"[" * _DEEP + b"]" * _DEEP + b"}"


def _deep_object() -> bytes:
    return b'{"a": ' * _DEEP + b"1" + b"}" * _DEEP


def _long_number() -> bytes:
    return b'{"layer": {"dtype": "U8", "shape": [1' + b"0" * 5000 + b"]}}"


_ONE_PACKED = {"layer": _packed([1], 0, 1)}


class TestNesting:
    def test_refuses_a_header_deeper_than_safetensors_needs(self, tmp_path: Path) -> None:
        # Four levels: the header, __metadata__, an object and a list.
        header = {"__metadata__": {"a": {"b": ["c"]}}, **_ONE_PACKED}
        path = _write(tmp_path / "model.safetensors", header, b"\x55")

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "the header does not nest the way a safetensors header does"

    def test_takes_a_header_as_deep_as_safetensors_needs(self, tmp_path: Path) -> None:
        # An object of tensors, each an object, whose shape and offsets are lists.
        path = _write(tmp_path / "model.safetensors", {"layer": _packed([1, 1], 0, 1)}, b"\x55")

        assert _counts(read_safetensors(path)) == {"layer": Weights(plus=0, zeros=4, minus=0)}

    def test_does_not_count_a_lone_quote_as_a_bracket(self, tmp_path: Path) -> None:
        header = b'{"a": "b}'
        path = tmp_path / "model.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header)

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "the header does not nest the way a safetensors header does"

    @_POSIX_ONLY
    @pytest.mark.usefixtures("no_hang")
    def test_reads_an_unclosed_string_of_escapes_quickly(self, tmp_path: Path) -> None:
        header = b'{"__metadata__": {"k": "' + b'\\"' * 100_000
        path = tmp_path / "model.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header)

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "the header does not nest the way a safetensors header does"

    @pytest.mark.parametrize(
        "inside",
        ['\\"' * 500_000, "a\\n" * 333_333],
        ids=["escaped quotes", "letters and escapes"],
    )
    def test_scans_a_long_string_in_little_memory(self, inside: str) -> None:
        # Without a possessive repeat over its escapes, the regular expression keeps a way
        # back for every escape of a string: 40 to 60 MB for these, a crash for 100 MB.
        # A string with no escape would not show it.
        text = '{"k": "' + inside + '"}'
        tracemalloc.start()
        try:
            morrigan._safetensors._nests_like_a_header(text)  # noqa: SLF001
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert peak < 1_000_000

    def test_does_not_count_brackets_inside_names(self, tmp_path: Path) -> None:
        name = '[[[{{{"\\'
        path = _write(tmp_path / "model.safetensors", {name: _packed([1], 0, 1)}, b"\x55")

        assert _counts(read_safetensors(path)) == {name: Weights(plus=0, zeros=4, minus=0)}


class TestSpecification:
    @pytest.mark.parametrize(
        ("header", "message"),
        [
            (
                b'{"layer": [[1], [2]]}',
                "the header does not nest the way a safetensors header does",
            ),
            (
                b' {"layer": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}',
                "the header does not begin with {",
            ),
            (
                b'{"layer": {"dtype": "U8", "shape": [NaN], "data_offsets": [0, 1]}}',
                "the header has NaN, which JSON does not allow",
            ),
            (
                b'{"layer": {"dtype": "U8", "shape": [-Infinity], "data_offsets": [0, 1]}}',
                "the header has -Infinity, which JSON does not allow",
            ),
        ],
        ids=["list in a list", "space before", "NaN", "infinity"],
    )
    def test_refuses_a_header_against_the_format(
        self, tmp_path: Path, header: bytes, message: str
    ) -> None:
        path = tmp_path / "model.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x55")

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == message

    def test_takes_spaces_after_the_header(self, tmp_path: Path) -> None:
        header = json.dumps({"layer": _packed([1], 0, 1)}).encode() + b"    "
        path = tmp_path / "model.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x55")

        assert _counts(read_safetensors(path)) == {"layer": Weights(plus=0, zeros=4, minus=0)}

    def test_refuses_an_empty_shape_with_a_byte(self, tmp_path: Path) -> None:
        # A zero after a larger size leaves no element for the byte it is given.
        path = _write(tmp_path / "model.safetensors", {"layer": _packed([8, 0], 0, 1)}, b"\x55")

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "tensor 'layer' has a byte count that does not match its shape"


class TestUnusedParts:
    @pytest.mark.parametrize(
        ("metadata", "message"),
        [
            (["format", "pt"], "the header does not nest the way a safetensors header does"),
            ({"format": 1}, "the header's __metadata__ is not an object of text"),
            ("pt", "the header's __metadata__ is not an object of text"),
            (None, "the header's __metadata__ is not an object of text"),
        ],
        ids=["a list", "a number", "text alone", "null"],
    )
    def test_refuses_metadata_that_is_not_text(
        self, tmp_path: Path, metadata: Any, message: str
    ) -> None:
        header = {"__metadata__": metadata, **_ONE_PACKED}
        path = _write(tmp_path / "model.safetensors", header, b"\x55")

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == message

    def test_refuses_a_tensor_that_is_not_packed_with_a_damaged_shape(self, tmp_path: Path) -> None:
        header = {"norm": {"dtype": "BF16", "shape": "garbage", "data_offsets": [0, 2]}}
        path = _write(tmp_path / "model.safetensors", header, bytes(2))

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "tensor 'norm' has no valid shape"


class TestLimits:
    @pytest.mark.parametrize(
        ("build", "message"),
        [
            (_deep_list, "the header does not nest the way a safetensors header does"),
            (_deep_object, "the header does not nest the way a safetensors header does"),
        ],
        ids=["list", "object"],
    )
    def test_refuses_a_header_too_deep_to_read(
        self, tmp_path: Path, build: Callable[[], bytes], message: str
    ) -> None:
        header = build()
        path = tmp_path / "model.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header)

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == message

    @pytest.mark.usefixtures("int_digits_limit")
    @pytest.mark.parametrize("limit", [0, 4300], ids=["no limit", "default limit"])
    def test_refuses_a_number_too_long_to_read(self, tmp_path: Path, limit: int) -> None:
        sys.set_int_max_str_digits(limit)
        header = _long_number()
        path = tmp_path / "model.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header)

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "the header has a number of more than 20 digits"

    def test_refuses_a_tensor_named_twice(self, tmp_path: Path) -> None:
        # Written by hand: a JSON object with the same name twice, which json.dumps avoids.
        header = (
            b'{"layer": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}, '
            b'"layer": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]}}'
        )
        path = tmp_path / "model.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x55\x00")

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "the header names 'layer' twice"

    @pytest.mark.parametrize(
        ("second", "begins"),
        [
            (_packed([3], 0, 3), 0),
            (_packed([1], 1, 2), 1),
            ({"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]}, 2),
        ],
        ids=["same bytes", "inside", "a tensor that is not packed"],
    )
    def test_refuses_tensors_that_claim_the_same_bytes(
        self, tmp_path: Path, second: dict[str, Any], begins: int
    ) -> None:
        path = _write(
            tmp_path / "model.safetensors",
            {"first": _packed([3], 0, 3), "second": second},
            bytes([_FOUR_ZEROS] * 4),
        )

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert (
            str(caught.value) == f"tensor 'second' begins at byte {begins}, inside tensor 'first'"
        )

    def test_takes_tensors_that_touch_and_empty_ones_between_them(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "model.safetensors",
            {"a": _packed([1], 0, 1), "b": _packed([1], 1, 2), "empty": _packed([0], 1, 1)},
            bytes([_FOUR_ZEROS, _FOUR_ZEROS]),
        )

        assert _counts(read_safetensors(path)) == {
            "a": Weights(plus=0, zeros=4, minus=0),
            "b": Weights(plus=0, zeros=4, minus=0),
            "empty": Weights(plus=0, zeros=0, minus=0),
        }

    def test_refuses_a_tensor_that_is_not_packed_with_damaged_offsets(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "model.safetensors",
            {"norm": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 9]}},
            bytes(2),
        )

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == ("tensor 'norm' reaches beyond the 2 bytes of data")

    def test_refuses_an_empty_tensor_inside_another(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "model.safetensors",
            {"layer": _packed([2], 0, 2), "empty": _packed([0], 1, 1)},
            b"\x55\x55",
        )

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "tensor 'empty' begins at byte 1, inside tensor 'layer'"

    @_POSIX_ONLY
    @pytest.mark.usefixtures("no_hang")
    def test_refuses_a_long_shape_quickly(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "model.safetensors", {"layer": _packed([2] * 1_000_000, 0, 1)}, b"\x55"
        )

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "tensor 'layer' has a byte count that does not match its shape"

    def test_refuses_a_file_that_shrank_while_being_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(tmp_path / "model.safetensors", {"layer": _packed([1], 0, 1)}, b"\x55")
        real_fstat = os.fstat

        def shorter(descriptor: int) -> os.stat_result:
            # As if the file were cut inside its header after its size was read.
            fields = list(real_fstat(descriptor))
            fields[6] -= 3  # st_size
            return os.stat_result(fields)

        monkeypatch.setattr(os, "fstat", shorter)

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "the file is shorter than its header"

    @_POSIX_ONLY
    @pytest.mark.usefixtures("no_hang")
    def test_refuses_a_file_that_ends_while_being_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(tmp_path / "model.safetensors", {"layer": _packed([3], 0, 3)}, b"\x55")
        real_fstat = os.fstat

        def longer(descriptor: int) -> os.stat_result:
            # As if the file were cut short after its size was read.
            size = real_fstat(descriptor)
            fields = list(size)
            fields[6] += 2  # st_size
            return os.stat_result(fields)

        monkeypatch.setattr(os, "fstat", longer)

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path)

        assert str(caught.value) == "the file ended before tensor 'layer' did"


@pytest.mark.parametrize(
    ("header", "data", "message"),
    [
        ({"a": _packed([1], 1, 2)}, b"\x55\x55", "bytes 0 to 1 of the data belong to no tensor"),
        (
            {"a": _packed([1], 0, 1), "b": _packed([1], 3, 4)},
            b"\x55\x55\x55\x55",
            "bytes 1 to 3 of the data belong to no tensor",
        ),
        (
            {"a": _packed([1], 0, 1)},
            b"\x55" + b"\xff" * 10,
            "bytes 1 to 11 of the data belong to no tensor",
        ),
        ({}, b"\x55\x55", "bytes 0 to 2 of the data belong to no tensor"),
    ],
    ids=["before the first", "between two", "after the last", "no tensors"],
)
def test_refuses_data_that_belongs_to_no_tensor(
    tmp_path: Path, header: dict[str, Any], data: bytes, message: str
) -> None:
    # safetensors requires the tensors to cover the data exactly, with no gap.
    path = _write(tmp_path / "model.safetensors", header, data)

    with pytest.raises(InvalidFileError) as caught:
        read_safetensors(path)

    assert str(caught.value) == message


# Far more bytes than Python reads ahead (8 KiB, and 128 KiB from 3.14), so that bytes
# written while the file is read are the ones read.
_CHANGING = 1 << 20


def _changing_file(tmp_path: Path) -> Path:
    header = {"layer": _packed([1, _CHANGING], 0, _CHANGING)}
    return _write(tmp_path / "model.safetensors", header, b"\x55" * _CHANGING)


def _written_over(path: Path, byte: bytes = b"\xaa") -> None:
    # The same header, and every byte of weights written over: by default, all 1.
    path.write_bytes(path.read_bytes()[:-_CHANGING] + byte * _CHANGING)


def _replaced(path: Path) -> None:
    # As a download does: the same bytes written beside it, then put in its place.
    fresh = path.with_name(path.name + ".new")
    fresh.write_bytes(path.read_bytes())
    fresh.replace(path)


# Every change the system notes for the file is refused, not only a write: a file whose
# permissions changed, or that was replaced or removed at its path, may have been read
# whole, as one version, but it is no longer the file at that path.
@pytest.mark.parametrize(
    "change",
    [
        _written_over,
        pytest.param(lambda path: path.chmod(0o600), marks=_POSIX_ONLY),
        pytest.param(_replaced, marks=_POSIX_ONLY),
        pytest.param(Path.unlink, marks=_POSIX_ONLY),
    ],
    ids=["written over", "permissions", "replaced", "removed"],
)
def test_refuses_a_file_that_changes_while_it_is_read(
    tmp_path: Path,
    changed_while_read: Callable[[Path, Callable[[], object]], None],
    change: Callable[[Path], object],
) -> None:
    path = _changing_file(tmp_path)
    changed_while_read(path, lambda: change(path))

    with pytest.raises(InvalidFileError) as caught:
        read_safetensors(path)

    assert str(caught.value) == "the file changed while it was read"


def test_blames_the_change_rather_than_the_bytes_it_brought(
    tmp_path: Path, changed_while_read: Callable[[Path, Callable[[], object]], None]
) -> None:
    path = _changing_file(tmp_path)
    changed_while_read(path, lambda: _written_over(path, b"\xff"))

    with pytest.raises(InvalidFileError) as caught:
        read_safetensors(path)

    assert str(caught.value) == "the file changed while it was read"
    # The bytes written were read, and refused, before the change was found.
    assert type(caught.value.__context__) is NotTernaryError
