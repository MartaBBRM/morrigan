import os
import struct
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

import morrigan._files
import morrigan._gguf
from morrigan import InvalidFileError, NotTernaryError, Tensor, Weights, read_gguf


def _counts(tensors: dict[str, Tensor]) -> dict[str, Weights]:
    """Keep only the counts of each tensor, for tests about counting."""
    return {name: tensor.weights for name, tensor in tensors.items()}


_POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX pipes or signals")

_TQ1_0, _TQ2_0, _I2_S, _Q2_0, _PQ2_0, _PTQ1_0, _F32 = 34, 35, 36, 42, 142, 143, 0
_UINT8, _UINT32, _FLOAT32, _BOOL, _TEXT, _ARRAY, _UINT64 = 0, 4, 6, 7, 8, 9, 10

# Weights 1, 0, -1, 0 in one byte, stored plus one, lowest bits first.
_ONE_ZERO_MINUS_ZERO = 0b01_00_01_10
_FOUR_ZEROS = 0b01_01_01_01
# A byte whose lowest 2 bits are 3, the code for 2: three zeros and a weight of 2.
_A_WEIGHT_OF_TWO = 0b01_01_01_11
# Bytes that are no weights at all: a scale, or padding, made of them shows it is skipped.
_NOT_WEIGHTS = 0xFF


def _text(value: str | bytes) -> bytes:
    raw = value.encode() if isinstance(value, str) else value
    return struct.pack("<Q", len(raw)) + raw


def _entry(key: str | bytes, kind: int, value: bytes) -> bytes:
    return _text(key) + struct.pack("<I", kind) + value


def _tensor(name: str | bytes, shape: Sequence[int], kind: int, offset: int) -> bytes:
    dimensions = struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", n) for n in shape)
    return _text(name) + dimensions + struct.pack("<IQ", kind, offset)


def _gguf(
    tensors: Sequence[bytes],
    data: bytes = b"",
    *,
    entries: Sequence[bytes] = (),
    alignment: int = 32,
    version: int = 3,
) -> bytes:
    """Build a GGUF file: its start, metadata, tensors, padding up to the data, the data."""
    header = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(entries))
    header += b"".join(entries) + b"".join(tensors)
    return header + bytes(-len(header) % alignment) + data


def _write(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def _pack(weights: Sequence[int]) -> bytes:
    """Pack weights four to a byte, in order, each stored plus one."""
    codes = [weight + 1 for weight in weights]
    return bytes(
        sum(code << (2 * place) for place, code in enumerate(codes[at : at + 4]))
        for at in range(0, len(codes), 4)
    )


def _i2_s(packed: bytes) -> bytes:
    """Follow weights packed for I2_S with the 32 bytes of its scale and padding."""
    return packed + bytes([_NOT_WEIGHTS]) * 32


def _tq2_0(packed: bytes) -> bytes:
    """Put weights packed for TQ2_0 in blocks of 64 bytes, each followed by its scale."""
    return b"".join(
        packed[at : at + 64] + bytes([_NOT_WEIGHTS]) * 2 for at in range(0, len(packed), 64)
    )


def _scale_first(packed: bytes, codes: int) -> bytes:
    """Put weights packed four to a byte in blocks of Q2_0 or PQ2_0: a scale, then codes."""
    return b"".join(
        bytes([_NOT_WEIGHTS]) * 2 + packed[at : at + codes] for at in range(0, len(packed), codes)
    )


def _q2_0(packed: bytes) -> bytes:
    return _scale_first(packed, 16)


def _pq2_0(packed: bytes) -> bytes:
    return _scale_first(packed, 32)


def _packed_trits(weights: Sequence[int]) -> int:
    """Pack up to five weights into a byte as llama.cpp does, in TQ1_0 and PTQ1_0 alike.

    The weights, stored plus one, are the digits of a number in base 3, the first one
    most significant; fewer than five are shifted up to the most significant digits.
    That number, below 243, is scaled to a byte, 256/243 of it rounded up.
    """
    value = 0
    for weight in weights:
        value = value * 3 + weight + 1
    for _ in range(5 - len(weights)):
        value *= 3
    return -(-value * 256 // 243)


def _trit_blocks(weights: Sequence[int], stages: Sequence[int], fours: int) -> bytes:
    """Put weights in blocks of TQ1_0 or PTQ1_0, as llama.cpp's quantize_row_tq1_0_ref and
    quantize_row_ptq1_0_ref do.

    In each stage of `stage` bytes, byte m holds weights m, m + stage, ... m + 4 * stage
    of the stage's 5 * stage weights. The last `4 * fours` weights take `fours` bytes, four
    to a byte the same way. Each block ends with two bytes of scale.
    """
    size = 5 * sum(stages) + 4 * fours
    blocks = b""
    for at in range(0, len(weights), size):
        block = weights[at : at + size]
        packed = []
        for stage in stages:
            part, block = block[: 5 * stage], block[5 * stage :]
            packed += [_packed_trits(part[m::stage]) for m in range(stage)]
        packed += [_packed_trits(block[h::fours]) for h in range(fours)]
        blocks += bytes(packed) + bytes([_NOT_WEIGHTS]) * 2
    return blocks


def _tq1_0(weights: Sequence[int]) -> bytes:
    return _trit_blocks(weights, [32, 16], 4)


def _ptq1_0(weights: Sequence[int]) -> bytes:
    return _trit_blocks(weights, [16, 8], 2)


class TestShapes:
    @pytest.mark.parametrize(
        ("shape", "kind", "data", "expected"),
        [
            ([8], _I2_S, _i2_s(_pack([0] * 8)), (1, 1)),
            ([8, 3], _I2_S, _i2_s(_pack([0] * 24)), (3, 3)),
            ([4, 2, 3], _I2_S, _i2_s(_pack([0] * 24)), (6, 6)),
            ([256, 3], _TQ2_0, _tq2_0(_pack([0] * 768)), (3, 3)),
            ([512, 1], _TQ1_0, _tq1_0([0] * 512), (1, 2)),
            ([128, 3], _PTQ1_0, _ptq1_0([0] * 384), (3, 3)),
            ([128, 2, 1, 2], _Q2_0, _q2_0(_pack([0] * 512)), (4, 8)),
            ([256, 2], _PQ2_0, _pq2_0(_pack([0] * 512)), (2, 4)),
        ],
    )
    def test_gives_each_tensor_its_outputs_and_scales(
        self,
        tmp_path: Path,
        shape: list[int],
        kind: int,
        data: bytes,
        expected: tuple[int, int],
    ) -> None:
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", shape, kind, 0)], data))

        tensor = read_gguf(path)["w"]

        assert (tensor.outputs, tensor.scaled_sums) == expected
        assert tensor.weights.count == expected[0] * shape[0]

    @pytest.mark.parametrize(
        ("shape", "kind", "outputs"),
        [
            ([0, 5], _I2_S, 5),
            ([8, 0], _I2_S, 0),
            ([0, 5], _TQ2_0, 5),
            ([256, 0], _TQ2_0, 0),
        ],
    )
    def test_gives_an_empty_tensor_its_shape(
        self, tmp_path: Path, shape: list[int], kind: int, outputs: int
    ) -> None:
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", shape, kind, 0)]))

        assert read_gguf(path) == {
            "w": Tensor(Weights(plus=0, zeros=0, minus=0), outputs=outputs, scaled_sums=0)
        }


class TestCounting:
    def test_counts_an_i2_s_tensor(self, tmp_path: Path) -> None:
        data = _i2_s(bytes([_ONE_ZERO_MINUS_ZERO, _FOUR_ZEROS]))
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [8], _I2_S, 0)], data))

        assert _counts(read_gguf(path)) == {"w": Weights(plus=1, zeros=6, minus=1)}

    def test_counts_a_tq2_0_tensor(self, tmp_path: Path) -> None:
        packed = bytes([_ONE_ZERO_MINUS_ZERO]) * 64
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [256], _TQ2_0, 0)], _tq2_0(packed)))

        assert _counts(read_gguf(path)) == {"w": Weights(plus=64, zeros=128, minus=64)}

    def test_counts_a_tq2_0_tensor_of_several_blocks(self, tmp_path: Path) -> None:
        packed = bytes([_ONE_ZERO_MINUS_ZERO]) * 64 + bytes([_FOUR_ZEROS]) * 128
        data = _tq2_0(packed)
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [256, 3], _TQ2_0, 0)], data))

        assert _counts(read_gguf(path)) == {"w": Weights(plus=64, zeros=640, minus=64)}

    def test_counts_a_tq1_0_tensor(self, tmp_path: Path) -> None:
        # The weights packed five to a byte, then the 16 packed four to a byte.
        weights = [1] * 100 + [0] * 100 + [-1] * 40 + [-1] * 10 + [1] * 6
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [256], _TQ1_0, 0)], _tq1_0(weights)))

        assert _counts(read_gguf(path)) == {"w": Weights(plus=106, zeros=100, minus=50)}

    def test_counts_a_ptq1_0_tensor_of_several_blocks(self, tmp_path: Path) -> None:
        weights = ([1] * 120 + [-1] * 8) + ([0] * 120 + [1] * 8)
        data = _ptq1_0(weights)
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [128, 2], _PTQ1_0, 0)], data))

        assert _counts(read_gguf(path)) == {"w": Weights(plus=128, zeros=120, minus=8)}

    def test_finds_the_byte_size_of_tq1_0_and_ptq1_0(self, tmp_path: Path) -> None:
        # 16 blocks of TQ1_0 take 864 bytes and 8 of PTQ1_0 take 224, both multiples of
        # the alignment: each next tensor begins right after, with no padding that could
        # hide a size that is off by a few bytes.
        first = [1, 0, -1, 0] * 1024
        second = [0, 1, 1, -1] * 256
        tensors = [
            _tensor("a", [4096], _TQ1_0, 0),
            _tensor("b", [128, 8], _PTQ1_0, 864),
            _tensor("c", [4], _I2_S, 1088),
        ]
        data = _tq1_0(first) + _ptq1_0(second) + _ONE_DATA
        path = _write(tmp_path / "m.gguf", _gguf(tensors, data))

        assert _counts(read_gguf(path)) == {
            "a": Weights(plus=1024, zeros=2048, minus=1024),
            "b": Weights(plus=512, zeros=256, minus=256),
            "c": Weights(plus=0, zeros=4, minus=0),
        }

    def test_reads_a_small_tensor_of_ik_llama_cpps_old_type_143_in_the_wrong_layout(
        self, tmp_path: Path
    ) -> None:
        # In 2024, ik_llama.cpp gave 143 to IQ1_TN: 256 weights in 54 bytes. Read as PTQ1_0,
        # 256 weights take 56 bytes, which the padding up to the next tensor still holds,
        # so the tensor is counted in the wrong layout: here, as 256 weights of 0.
        tensors = [_tensor("w", [256], _PTQ1_0, 0), _tensor("c", [4], _I2_S, 64)]
        data = bytes([0x80]) * 54 + bytes(10) + _ONE_DATA
        path = _write(tmp_path / "m.gguf", _gguf(tensors, data))

        assert _counts(read_gguf(path)) == {
            "w": Weights(plus=0, zeros=256, minus=0),
            "c": Weights(plus=0, zeros=4, minus=0),
        }

    def test_counts_a_q2_0_tensor(self, tmp_path: Path) -> None:
        packed = bytes([_ONE_ZERO_MINUS_ZERO]) * 16
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [64], _Q2_0, 0)], _q2_0(packed)))

        assert _counts(read_gguf(path)) == {"w": Weights(plus=16, zeros=32, minus=16)}

    def test_counts_a_pq2_0_tensor_of_several_blocks(self, tmp_path: Path) -> None:
        packed = bytes([_ONE_ZERO_MINUS_ZERO]) * 32 + bytes([_FOUR_ZEROS]) * 32
        data = _pq2_0(packed)
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [128, 2], _PQ2_0, 0)], data))

        assert _counts(read_gguf(path)) == {"w": Weights(plus=32, zeros=192, minus=32)}

    def test_finds_the_byte_size_of_q2_0_and_pq2_0(self, tmp_path: Path) -> None:
        # 16 blocks of Q2_0 take 288 bytes and 16 of PQ2_0 take 544, both multiples of the
        # alignment, laid one right after the other.
        first = bytes([_ONE_ZERO_MINUS_ZERO]) * 256
        second = bytes([_FOUR_ZEROS, _ONE_ZERO_MINUS_ZERO]) * 256
        tensors = [
            _tensor("a", [1024], _Q2_0, 0),
            _tensor("b", [128, 16], _PQ2_0, 288),
            _tensor("c", [4], _I2_S, 832),
        ]
        data = _q2_0(first) + _pq2_0(second) + _ONE_DATA
        path = _write(tmp_path / "m.gguf", _gguf(tensors, data))

        assert _counts(read_gguf(path)) == {
            "a": Weights(plus=256, zeros=512, minus=256),
            "b": Weights(plus=256, zeros=1536, minus=256),
            "c": Weights(plus=0, zeros=4, minus=0),
        }

    def test_counts_each_tensor_and_leaves_out_the_rest(self, tmp_path: Path) -> None:
        first = _i2_s(bytes([_FOUR_ZEROS]))
        second = _tq2_0(bytes([_ONE_ZERO_MINUS_ZERO]) * 64)
        tensors = [
            _tensor("norm", [3], _F32, 0),
            _tensor("first", [4], _I2_S, 32),
            _tensor("unknown", [5], 99, 96),
            _tensor("second", [256], _TQ2_0, 128),
        ]
        data = bytes(32) + first + bytes(31) + bytes(32) + second
        path = _write(tmp_path / "m.gguf", _gguf(tensors, data))

        assert _counts(read_gguf(path)) == {
            "first": Weights(plus=0, zeros=4, minus=0),
            "second": Weights(plus=64, zeros=128, minus=64),
        }

    def test_gives_the_tensors_in_the_order_of_the_file(self, tmp_path: Path) -> None:
        tensors = [_tensor("b", [4], _I2_S, 0), _tensor("a", [4], _I2_S, 64)]
        data = _i2_s(bytes([_FOUR_ZEROS])) + bytes(31) + _i2_s(bytes([_FOUR_ZEROS]))
        path = _write(tmp_path / "m.gguf", _gguf(tensors, data))

        assert list(read_gguf(path)) == ["b", "a"]

    def test_counts_nothing_in_a_file_without_tensors(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "m.gguf", _gguf([]))

        assert _counts(read_gguf(path)) == {}

    def test_counts_an_empty_i2_s_tensor_which_takes_no_bytes(self, tmp_path: Path) -> None:
        tensors = [_tensor("empty", [0, 8], _I2_S, 0), _tensor("w", [4], _I2_S, 0)]
        path = _write(tmp_path / "m.gguf", _gguf(tensors, _i2_s(bytes([_FOUR_ZEROS]))))

        assert _counts(read_gguf(path)) == {
            "empty": Weights(plus=0, zeros=0, minus=0),
            "w": Weights(plus=0, zeros=4, minus=0),
        }

    def test_reads_a_tensor_of_four_dimensions(self, tmp_path: Path) -> None:
        content = _gguf([_tensor("w", [1, 2, 1, 2], _I2_S, 0)], _i2_s(bytes([_FOUR_ZEROS])))

        assert _counts(read_gguf(_write(tmp_path / "m.gguf", content))) == {
            "w": Weights(plus=0, zeros=4, minus=0)
        }

    def test_uses_the_alignment_the_metadata_sets(self, tmp_path: Path) -> None:
        alignment = _entry("general.alignment", _UINT32, struct.pack("<I", 64))
        tensors = [_tensor("a", [4], _I2_S, 0), _tensor("b", [4], _I2_S, 64)]
        data = _i2_s(bytes([_FOUR_ZEROS])) + bytes(31) + _i2_s(bytes([_ONE_ZERO_MINUS_ZERO]))
        content = _gguf(tensors, data, entries=[alignment], alignment=64)
        path = _write(tmp_path / "m.gguf", content)

        assert _counts(read_gguf(path)) == {
            "a": Weights(plus=0, zeros=4, minus=0),
            "b": Weights(plus=1, zeros=2, minus=1),
        }

    def test_passes_over_metadata_of_every_type(self, tmp_path: Path) -> None:
        entries = [
            _entry("u8", _UINT8, b"\x07"),
            _entry("i8", 1, b"\xff"),
            _entry("u16", 2, bytes(2)),
            _entry("i16", 3, bytes(2)),
            _entry("u32", _UINT32, bytes(4)),
            _entry("i32", 5, bytes(4)),
            _entry("f32", _FLOAT32, struct.pack("<f", 1.5)),
            _entry("bool", _BOOL, b"\x01"),
            _entry("name", _TEXT, _text("bitnet")),
            _entry("u64", _UINT64, bytes(8)),
            _entry("i64", 11, bytes(8)),
            _entry("f64", 12, bytes(8)),
            _entry("texts", _ARRAY, struct.pack("<IQ", _TEXT, 2) + _text("a") + _text("bc")),
            _entry("numbers", _ARRAY, struct.pack("<IQ", _FLOAT32, 3) + bytes(12)),
            _entry("longs", _ARRAY, struct.pack("<IQ", _UINT64, 2) + bytes(16)),
            _entry("empty", _ARRAY, struct.pack("<IQ", _UINT8, 0)),
            # Not UTF-8: texts among the values are not decoded, as no count needs them.
            _entry("raw", _TEXT, _text(b"\xff")),
        ]
        content = _gguf([_tensor("w", [4], _I2_S, 0)], _i2_s(bytes([_FOUR_ZEROS])), entries=entries)
        path = _write(tmp_path / "m.gguf", content)

        assert _counts(read_gguf(path)) == {"w": Weights(plus=0, zeros=4, minus=0)}

    @pytest.mark.parametrize(
        "last",
        [
            _entry("u8", _UINT8, b"\x01"),
            _entry("name", _TEXT, _text("bitnet")),
            _entry("bytes", _ARRAY, struct.pack("<IQ", _UINT8, 3) + bytes(3)),
            _entry("longs", _ARRAY, struct.pack("<IQ", _UINT64, 2) + bytes(16)),
            # Empty texts, 8 bytes each, the fewest an item of an array can take.
            _entry("texts", _ARRAY, struct.pack("<IQ", _TEXT, 3) + _text("") * 3),
            _entry("general.alignment", _UINT32, struct.pack("<I", 32)),
        ],
        ids=["number", "text", "bytes", "numbers", "empty texts", "alignment"],
    )
    def test_reads_a_value_that_ends_the_file(self, tmp_path: Path, last: bytes) -> None:
        # No padding and no data: the file ends with the last byte of its last value.
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + last

        assert _counts(read_gguf(_write(tmp_path / "m.gguf", content))) == {}

    def test_reads_metadata_entries_that_end_the_file(self, tmp_path: Path) -> None:
        # 14 bytes each, the fewest an entry takes: a key of 1 byte and a value of 1.
        entries = _entry("a", _UINT8, b"\x01") + _entry("b", _UINT8, b"\x02")
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + entries

        assert _counts(read_gguf(_write(tmp_path / "m.gguf", content))) == {}

    @pytest.mark.parametrize("length", [1, 65_535])
    def test_reads_a_key_as_long_as_gguf_allows(self, tmp_path: Path, length: int) -> None:
        content = _gguf([], entries=[_entry("k" * length, _UINT8, b"\x01")])

        assert _counts(read_gguf(_write(tmp_path / "m.gguf", content))) == {}

    def test_reads_a_tensor_name_as_long_as_gguf_allows(self, tmp_path: Path) -> None:
        name = "n" * 64
        content = _gguf([_tensor(name, [4], _I2_S, 0)], _ONE_DATA)

        assert _counts(read_gguf(_write(tmp_path / "m.gguf", content))) == {
            name: Weights(plus=0, zeros=4, minus=0)
        }

    def test_reads_the_largest_dimension_gguf_allows(self, tmp_path: Path) -> None:
        # A tensor of a type Morrigan does not read: only its shape is checked.
        content = _gguf([_tensor("w", [2**63 - 1], _F32, 0)])

        assert _counts(read_gguf(_write(tmp_path / "m.gguf", content))) == {}

    def test_reads_a_tensor_description_that_ends_the_file(self, tmp_path: Path) -> None:
        # 24 bytes, the fewest a description takes, of a tensor that is not counted.
        content = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + _tensor("", [], _F32, 0)

        assert _counts(read_gguf(_write(tmp_path / "m.gguf", content))) == {}

    def test_accepts_an_alignment_of_1(self, tmp_path: Path) -> None:
        alignment = _entry("general.alignment", _UINT32, struct.pack("<I", 1))
        tensors = [_tensor("a", [4], _I2_S, 0), _tensor("b", [4], _I2_S, 33)]
        data = _i2_s(bytes([_FOUR_ZEROS])) * 2
        path = _write(tmp_path / "m.gguf", _gguf(tensors, data, entries=[alignment], alignment=1))

        assert _counts(read_gguf(path)) == {
            "a": Weights(plus=0, zeros=4, minus=0),
            "b": Weights(plus=0, zeros=4, minus=0),
        }

    def test_reads_tq1_0_a_piece_at_a_time(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(morrigan._files, "CHUNK", 100)  # noqa: SLF001
        weights = [1] * 256 + [0] * 256 + [-1] * 256
        data = _tq1_0(weights)
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [768], _TQ1_0, 0)], data))

        assert _counts(read_gguf(path)) == {"w": Weights(plus=256, zeros=256, minus=256)}

    def test_reads_a_large_tensor_a_piece_at_a_time(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Pieces of two blocks, then one: a block never straddles two pieces.
        monkeypatch.setattr(morrigan._files, "CHUNK", 140)  # noqa: SLF001
        packed = bytes([_ONE_ZERO_MINUS_ZERO]) * 64 + bytes([_FOUR_ZEROS]) * 128
        data = _tq2_0(packed)
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [768], _TQ2_0, 0)], data))

        assert _counts(read_gguf(path)) == {"w": Weights(plus=64, zeros=640, minus=64)}

    def test_reads_a_whole_block_even_when_pieces_are_smaller(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(morrigan._files, "CHUNK", 2)  # noqa: SLF001
        packed = bytes([_ONE_ZERO_MINUS_ZERO]) * 64 + bytes([_FOUR_ZEROS]) * 64
        data = _tq2_0(packed)
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [512], _TQ2_0, 0)], data))

        assert _counts(read_gguf(path)) == {"w": Weights(plus=64, zeros=384, minus=64)}

    def test_accepts_a_path_given_as_text(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "m.gguf", _gguf([]))

        assert _counts(read_gguf(str(path))) == {}


_WEIGHTS = st.sampled_from([-1, 0, 1])


@given(st.lists(_WEIGHTS, min_size=64, max_size=512).map(lambda w: w[: len(w) // 64 * 64]))
def test_counts_every_q2_0_weight_once(weights: list[int]) -> None:
    data = _q2_0(_pack(weights))
    with tempfile.TemporaryDirectory() as folder:
        tensor = _tensor("w", [len(weights)], _Q2_0, 0)
        path = _write(Path(folder) / "m.gguf", _gguf([tensor], data))

        assert _counts(read_gguf(path)) == {"w": Weights.of(weights)}


@given(st.lists(_WEIGHTS, min_size=128, max_size=512).map(lambda w: w[: len(w) // 128 * 128]))
def test_counts_every_pq2_0_weight_once(weights: list[int]) -> None:
    data = _pq2_0(_pack(weights))
    with tempfile.TemporaryDirectory() as folder:
        tensor = _tensor("w", [len(weights)], _PQ2_0, 0)
        path = _write(Path(folder) / "m.gguf", _gguf([tensor], data))

        assert _counts(read_gguf(path)) == {"w": Weights.of(weights)}


@given(st.lists(_WEIGHTS, min_size=256, max_size=768).map(lambda w: w[: len(w) // 256 * 256]))
def test_counts_every_tq1_0_weight_once(weights: list[int]) -> None:
    data = _tq1_0(weights)
    with tempfile.TemporaryDirectory() as folder:
        tensor = _tensor("w", [len(weights)], _TQ1_0, 0)
        path = _write(Path(folder) / "m.gguf", _gguf([tensor], data))

        assert _counts(read_gguf(path)) == {"w": Weights.of(weights)}


@given(st.lists(_WEIGHTS, min_size=128, max_size=512).map(lambda w: w[: len(w) // 128 * 128]))
def test_counts_every_ptq1_0_weight_once(weights: list[int]) -> None:
    data = _ptq1_0(weights)
    with tempfile.TemporaryDirectory() as folder:
        tensor = _tensor("w", [len(weights)], _PTQ1_0, 0)
        path = _write(Path(folder) / "m.gguf", _gguf([tensor], data))

        assert _counts(read_gguf(path)) == {"w": Weights.of(weights)}


@given(st.lists(_WEIGHTS, min_size=256, max_size=768).map(lambda w: w[: len(w) // 256 * 256]))
def test_counts_every_tq2_0_weight_once(weights: list[int]) -> None:
    data = _tq2_0(_pack(weights))
    with tempfile.TemporaryDirectory() as folder:
        path = _write(
            Path(folder) / "m.gguf", _gguf([_tensor("w", [len(weights)], _TQ2_0, 0)], data)
        )

        assert _counts(read_gguf(path)) == {"w": Weights.of(weights)}


@given(st.lists(_WEIGHTS, min_size=4, max_size=400).map(lambda w: w[: len(w) // 4 * 4]))
def test_counts_every_i2_s_weight_once(weights: list[int]) -> None:
    data = _i2_s(_pack(weights))
    with tempfile.TemporaryDirectory() as folder:
        path = _write(
            Path(folder) / "m.gguf", _gguf([_tensor("w", [len(weights)], _I2_S, 0)], data)
        )

        assert _counts(read_gguf(path)) == {"w": Weights.of(weights)}


# 64 bytes for 256 weights, the first holding the code for 2.
_WITH_A_TWO = bytes([_A_WEIGHT_OF_TWO]) + bytes([_FOUR_ZEROS]) * 63


class TestWeights:
    @pytest.mark.parametrize(
        ("kind", "data"),
        [
            (_I2_S, _i2_s(_WITH_A_TWO)),
            (_TQ2_0, _tq2_0(_WITH_A_TWO)),
            (_Q2_0, _q2_0(_WITH_A_TWO)),
            (_PQ2_0, _pq2_0(_WITH_A_TWO)),
        ],
        ids=["I2_S", "TQ2_0", "Q2_0", "PQ2_0"],
    )
    def test_refuses_a_byte_with_the_code_for_2(
        self, tmp_path: Path, kind: int, data: bytes
    ) -> None:
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [256], kind, 0)], data))

        with pytest.raises(NotTernaryError) as caught:
            read_gguf(path)

        assert (
            str(caught.value)
            == "tensor 'w' has a byte 0b01010111 with the code for 2, not a ternary weight"
        )

    @pytest.mark.parametrize("byte", range(256))
    def test_reads_every_byte_of_tq1_0_as_weights(self, tmp_path: Path, byte: int) -> None:
        # llama.cpp reads digit n of a byte as (byte * 3**n mod 256) * 3 // 256, which is
        # digit n + 1 of byte * 3**5 / 256 in base 3: any byte gives five digits.
        digits = [byte * 3 ** (n + 1) // 256 % 3 for n in range(5)]
        five = Weights.of(digit - 1 for digit in digits)
        four = Weights.of(digit - 1 for digit in digits[:4])
        block = bytes([byte]) * 52 + bytes([_NOT_WEIGHTS]) * 2
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [256], _TQ1_0, 0)], block))

        # 48 bytes of five weights, then 4 of four.
        assert _counts(read_gguf(path)) == {
            "w": Weights(
                plus=48 * five.plus + 4 * four.plus,
                zeros=48 * five.zeros + 4 * four.zeros,
                minus=48 * five.minus + 4 * four.minus,
            )
        }

    @pytest.mark.parametrize(
        ("byte", "weights"),
        [
            (0, Weights(plus=0, zeros=0, minus=256)),
            (0x80, Weights(plus=0, zeros=256, minus=0)),
            (0xFF, Weights(plus=256, zeros=0, minus=0)),
        ],
    )
    def test_reads_bytes_of_tq1_0_that_hold_one_weight_over_and_over(
        self, tmp_path: Path, byte: int, weights: Weights
    ) -> None:
        block = bytes([byte]) * 52 + bytes([_NOT_WEIGHTS]) * 2
        path = _write(tmp_path / "m.gguf", _gguf([_tensor("w", [256], _TQ1_0, 0)], block))

        assert _counts(read_gguf(path)) == {"w": weights}


def _refused(path: Path) -> str:
    with pytest.raises(InvalidFileError) as caught:
        read_gguf(path)
    return str(caught.value)


_ONE = [_tensor("w", [4], _I2_S, 0)]
_ONE_DATA = _i2_s(bytes([_FOUR_ZEROS]))


@pytest.mark.parametrize("kind", sorted(morrigan._gguf._BLOCKS))  # noqa: SLF001
def test_each_block_type_fills_its_block_exactly(kind: int) -> None:
    blocks = morrigan._gguf._BLOCKS[kind]  # noqa: SLF001
    places = [place for part in blocks.parts for place in part.places]

    # Every byte of the block but the 2 of its scale holds weights, each once, and they
    # hold every weight of the block.
    assert len(places) == len(set(places))
    assert all(0 <= place < blocks.size for place in places)
    assert len(places) + 2 == blocks.size
    assert sum(len(part.places) * part.holds for part in blocks.parts) == blocks.weights


class TestDamagedFiles:
    @pytest.mark.parametrize(
        "content",
        [b"", b"GGU", b"GGML" + bytes(20), b"gguf" + bytes(20)],
        ids=["empty", "short", "other", "lower"],
    )
    def test_refuses_a_file_that_does_not_begin_with_gguf(
        self, tmp_path: Path, content: bytes
    ) -> None:
        assert _refused(_write(tmp_path / "m.gguf", content)) == "the file does not begin with GGUF"

    def test_refuses_a_big_endian_file(self, tmp_path: Path) -> None:
        content = b"GGUF" + struct.pack(">IQQ", 3, 0, 0)

        assert (
            _refused(_write(tmp_path / "m.gguf", content))
            == "the file is a big-endian GGUF, which Morrigan does not read"
        )

    @pytest.mark.parametrize("version", [1, 2, 4])
    def test_refuses_another_version(self, tmp_path: Path, version: int) -> None:
        content = _gguf([], version=version)

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            f"the file is GGUF version {version}, and Morrigan reads version 3"
        )

    @pytest.mark.parametrize("cut", [5, 8, 16, 46, 52, 90])
    def test_refuses_a_header_cut_short(self, tmp_path: Path, cut: int) -> None:
        entries = [_entry("general.name", _TEXT, _text("bitnet"))]
        content = _gguf(_ONE, _ONE_DATA, entries=entries)[:cut]

        assert _refused(_write(tmp_path / "m.gguf", content)) == "the file ended inside its header"

    def test_refuses_a_value_cut_short(self, tmp_path: Path) -> None:
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _entry("n", _UINT64, bytes(4))

        assert _refused(_write(tmp_path / "m.gguf", content)) == "the file ended inside its header"

    def test_refuses_more_tensors_than_the_file_can_hold(self, tmp_path: Path) -> None:
        content = b"GGUF" + struct.pack("<IQQ", 3, 2**64 - 1, 0) + bytes(64)

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "the header claims 18446744073709551615 tensors, more than the file can hold"
        )

    def test_refuses_more_tensors_by_one_than_the_file_can_hold(self, tmp_path: Path) -> None:
        # One tensor described in 24 bytes, the fewest a description takes, claimed twice.
        content = b"GGUF" + struct.pack("<IQQ", 3, 2, 0) + _tensor("", [], _F32, 0) + bytes(23)

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "the header claims 2 tensors, more than the file can hold"
        )

    def test_refuses_one_tensor_the_file_cannot_hold(self, tmp_path: Path) -> None:
        content = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + bytes(23)

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "the header claims 1 tensor, more than the file can hold"
        )

    def test_refuses_one_metadata_entry_the_file_cannot_hold(self, tmp_path: Path) -> None:
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + bytes(13)

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "the header claims 1 metadata entry, more than the file can hold"
        )

    def test_refuses_more_metadata_entries_than_the_file_can_hold(self, tmp_path: Path) -> None:
        # One entry of 14 bytes, the fewest an entry takes, and 13 bytes: 1 too few for two.
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + _entry("a", _UINT8, b"\x00") + bytes(13)

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "the header claims 2 metadata entries, more than the file can hold"
        )

    def test_refuses_a_text_longer_than_the_rest_of_the_file(self, tmp_path: Path) -> None:
        value = struct.pack("<Q", 2**63) + bytes(16)
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _entry("t", _TEXT, value)

        assert _refused(_write(tmp_path / "m.gguf", content)) == "the file ended inside its header"

    @pytest.mark.parametrize(
        "content",
        [
            _gguf([], entries=[_entry(b"\xff", _UINT8, b"\x00")]),
            _gguf([_tensor(b"\xff", [1], _F32, 0)], bytes(4)),
        ],
        ids=["key", "tensor"],
    )
    def test_refuses_a_name_that_is_not_utf8(self, tmp_path: Path, content: bytes) -> None:
        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "the header has a name that is not UTF-8 text"
        )

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            (
                _gguf([], entries=[_entry("k" * 65_536, _UINT8, b"\x01")]),
                "the header has a key of 65536 bytes, more than the 65535 GGUF allows",
            ),
            (
                _gguf([_tensor("n" * 65, [4], _F32, 0)], bytes(16)),
                "the header has a tensor name of 65 bytes, more than the 64 GGUF allows",
            ),
        ],
        ids=["key", "tensor name"],
    )
    def test_refuses_a_name_longer_than_gguf_allows(
        self, tmp_path: Path, content: bytes, message: str
    ) -> None:
        assert _refused(_write(tmp_path / "m.gguf", content)) == message

    def test_refuses_a_huge_name_length_before_reading_it(self, tmp_path: Path) -> None:
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 2**64 - 1) + bytes(8)

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "the header has a key of 18446744073709551615 bytes, more than the 65535 GGUF allows"
        )

    def test_refuses_an_empty_metadata_key(self, tmp_path: Path) -> None:
        content = _gguf([], entries=[_entry("", _UINT8, b"\x01")])

        assert (
            _refused(_write(tmp_path / "m.gguf", content)) == "the header has an empty metadata key"
        )

    @pytest.mark.parametrize(
        "value",
        [
            struct.pack("<IQ", _ARRAY, 2) + (struct.pack("<IQ", _UINT8, 1) + b"\x01") * 2,
            # An empty array inside an array, followed by another entry.
            struct.pack("<IQ", _ARRAY, 1) + struct.pack("<IQ", _UINT8, 0),
        ],
        ids=["full", "empty"],
    )
    def test_refuses_an_array_of_arrays(self, tmp_path: Path, value: bytes) -> None:
        entries = [_entry("a", _ARRAY, value), _entry("b", _UINT8, b"\x01")]

        assert _refused(_write(tmp_path / "m.gguf", _gguf([], entries=entries))) == (
            "metadata 'a' is an array of arrays, which llama.cpp does not load"
        )

    def test_refuses_a_metadata_key_given_twice(self, tmp_path: Path) -> None:
        entries = [_entry("a", _UINT8, b"\x00"), _entry("a", _UINT8, b"\x01")]

        assert _refused(_write(tmp_path / "m.gguf", _gguf([], entries=entries))) == (
            "the header has the metadata key 'a' twice"
        )

    def test_refuses_a_tensor_named_twice(self, tmp_path: Path) -> None:
        tensors = [_tensor("w", [1], _F32, 0), _tensor("w", [1], _F32, 32)]

        assert _refused(_write(tmp_path / "m.gguf", _gguf(tensors, bytes(36)))) == (
            "the header names tensor 'w' twice"
        )

    @pytest.mark.parametrize("kind", [13, 2**32 - 1])
    def test_refuses_a_value_of_unknown_type(self, tmp_path: Path, kind: int) -> None:
        content = _gguf([], entries=[_entry("odd", kind, bytes(8))])

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            f"metadata 'odd' has a value of unknown type {kind}"
        )

    def test_refuses_an_array_of_unknown_type(self, tmp_path: Path) -> None:
        content = _gguf([], entries=[_entry("odd", _ARRAY, struct.pack("<IQ", 13, 0))])

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "metadata 'odd' has a value of unknown type 13"
        )

    @pytest.mark.parametrize(("kind", "size"), [(_UINT8, 1), (_UINT64, 8)])
    def test_refuses_an_array_of_numbers_longer_than_the_rest(
        self, tmp_path: Path, kind: int, size: int
    ) -> None:
        # Room for exactly 4 items: an array of 5 cannot fit.
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
        content += _entry("long", _ARRAY, struct.pack("<IQ", kind, 5)) + bytes(4 * size)

        assert _refused(_write(tmp_path / "m.gguf", content)) == "the file ended inside its header"

    def test_refuses_a_text_longer_than_the_rest_after_other_values(self, tmp_path: Path) -> None:
        # Room for the 8 bytes of the number, then for a text 1 byte shorter than claimed.
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + _entry("n", _UINT64, bytes(8))
        content += _entry("t", _TEXT, struct.pack("<Q", 4) + b"abc")

        assert _refused(_write(tmp_path / "m.gguf", content)) == "the file ended inside its header"

    def test_refuses_a_file_of_nothing_but_gguf(self, tmp_path: Path) -> None:
        assert _refused(_write(tmp_path / "m.gguf", b"GGUF")) == "the file ended inside its header"

    def test_refuses_an_array_of_texts_just_too_long_for_the_rest(self, tmp_path: Path) -> None:
        # 5 texts take at least 40 bytes, and only 39 are left. This is checked before the
        # texts are read, so a damaged count cannot run a long loop.
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
        content += _entry("texts", _ARRAY, struct.pack("<IQ", _TEXT, 5)) + bytes(39)

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "metadata 'texts' has an array longer than the rest of the file"
        )

    def test_refuses_a_text_in_an_array_longer_than_the_rest(self, tmp_path: Path) -> None:
        value = struct.pack("<IQ", _TEXT, 1) + struct.pack("<Q", 100)
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _entry("t", _ARRAY, value) + bytes(99)

        assert _refused(_write(tmp_path / "m.gguf", content)) == "the file ended inside its header"

    @pytest.mark.parametrize("kind", [_UINT8, _UINT64, 5, _TEXT])
    def test_refuses_an_alignment_that_is_not_a_32_bit_unsigned_number(
        self, tmp_path: Path, kind: int
    ) -> None:
        content = _gguf([], entries=[_entry("general.alignment", kind, _text("32"))])

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "general.alignment is not a 32-bit unsigned number"
        )

    @pytest.mark.parametrize("alignment", [0, 3, 48, 2**32 - 1])
    def test_refuses_an_alignment_that_is_not_a_power_of_2(
        self, tmp_path: Path, alignment: int
    ) -> None:
        entry = _entry("general.alignment", _UINT32, struct.pack("<I", alignment))

        assert _refused(_write(tmp_path / "m.gguf", _gguf([], entries=[entry]))) == (
            f"general.alignment is {alignment}, not a power of 2"
        )

    def test_refuses_a_tensor_of_more_than_four_dimensions(self, tmp_path: Path) -> None:
        content = _gguf([_tensor("w", [1, 1, 1, 1, 4], _I2_S, 0)], _ONE_DATA)

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "tensor 'w' has 5 dimensions, more than the 4 GGUF allows"
        )

    @pytest.mark.parametrize("row", [128, 257, 512 + 64])
    def test_refuses_tq2_0_rows_that_are_not_whole_blocks(self, tmp_path: Path, row: int) -> None:
        content = _gguf([_tensor("w", [row, 2], _TQ2_0, 0)], bytes(66 * 8))

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            f"tensor 'w' has rows of {row} weights, not whole blocks of 256"
        )

    @pytest.mark.parametrize(
        ("kind", "row", "block"),
        [
            (_TQ1_0, 128, 256),
            (_PTQ1_0, 64, 128),
            (_PTQ1_0, 129, 128),
            (_Q2_0, 32, 64),
            (_Q2_0, 65, 64),
            (_PQ2_0, 64, 128),
        ],
    )
    def test_refuses_rows_that_are_not_whole_blocks(
        self, tmp_path: Path, kind: int, row: int, block: int
    ) -> None:
        content = _gguf([_tensor("w", [row, 2], kind, 0)], bytes(54 * 4))

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            f"tensor 'w' has rows of {row} weights, not whole blocks of {block}"
        )

    def test_refuses_tq2_0_without_dimensions(self, tmp_path: Path) -> None:
        content = _gguf([_tensor("w", [], _TQ2_0, 0)], bytes(66))

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "tensor 'w' has rows of 1 weight, not whole blocks of 256"
        )

    # A tensor of no dimensions holds one value, too few for I2_S.
    @pytest.mark.parametrize("shape", [[], [1], [6], [7, 1], [2**62 + 1, 3]])
    def test_refuses_i2_s_weights_that_do_not_fill_whole_bytes(
        self, tmp_path: Path, shape: list[int]
    ) -> None:
        content = _gguf([_tensor("w", shape, _I2_S, 0)], _i2_s(bytes(2)))

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "tensor 'w' has a number of weights that is not a multiple of 4"
        )

    @pytest.mark.parametrize("kind", [_I2_S, _F32])
    def test_refuses_a_tensor_that_is_not_aligned(self, tmp_path: Path, kind: int) -> None:
        tensors = [_tensor("a", [4], _I2_S, 0), _tensor("b", [4], kind, 48)]
        data = _ONE_DATA + bytes(15) + _ONE_DATA

        assert _refused(_write(tmp_path / "m.gguf", _gguf(tensors, data))) == (
            "tensor 'b' begins at byte 48 of the data, not a multiple of 32"
        )

    @pytest.mark.parametrize(
        ("missing", "left"), [(1, "32 bytes"), (32, "1 byte"), (33, "0 bytes")]
    )
    def test_refuses_a_tensor_that_reaches_beyond_the_data(
        self, tmp_path: Path, missing: int, left: str
    ) -> None:
        content = _gguf(_ONE, _ONE_DATA[:-missing])

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            f"tensor 'w' reaches beyond the {left} of data"
        )

    def test_refuses_a_tensor_past_the_end_of_a_file_without_data(self, tmp_path: Path) -> None:
        header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + _tensor("w", [4], _I2_S, 0)

        assert _refused(_write(tmp_path / "m.gguf", header)) == (
            "tensor 'w' reaches beyond the 0 bytes of data"
        )

    def test_reads_a_tensor_that_ends_exactly_with_the_data(self, tmp_path: Path) -> None:
        assert _counts(read_gguf(_write(tmp_path / "m.gguf", _gguf(_ONE, _ONE_DATA)))) == {
            "w": Weights(plus=0, zeros=4, minus=0)
        }

    @pytest.mark.parametrize("kind", [_I2_S, _F32])
    def test_refuses_bytes_before_the_first_tensor(self, tmp_path: Path, kind: int) -> None:
        content = _gguf([_tensor("w", [4], kind, 64)], bytes(64) + _ONE_DATA)

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "bytes 0 to 64 of the data belong to no tensor"
        )

    @pytest.mark.parametrize("shape", [[2**63], [4, 2**64 - 1]])
    def test_refuses_a_dimension_larger_than_gguf_allows(
        self, tmp_path: Path, shape: list[int]
    ) -> None:
        content = _gguf([_tensor("w", shape, _F32, 0)])

        assert _refused(_write(tmp_path / "m.gguf", content)) == (
            "tensor 'w' has a dimension of 2**63 or more"
        )

    @pytest.mark.parametrize(
        ("kind", "message"),
        [
            # 16 blocks of IQ2_TN take 1056 bytes; read as PQ2_0, the same 4096 weights
            # take 1088, and the next tensor begins inside them.
            (_PQ2_0, "tensor 'c' begins at byte 1056, inside tensor 'w'"),
            # TL2 takes 1056 bytes too for 16 rows of 256 weights, by bitnet.cpp's formula;
            # read as Q2_0, they take 1152, more than all the data.
            (_Q2_0, "tensor 'w' reaches beyond the 1089 bytes of data"),
        ],
        ids=["IQ2_TN as PQ2_0", "TL2 as Q2_0"],
    )
    def test_refuses_a_large_tensor_of_another_type_numbered_42_or_142(
        self, tmp_path: Path, kind: int, message: str
    ) -> None:
        tensors = [_tensor("w", [256, 16], kind, 0), _tensor("c", [4], _I2_S, 1056)]
        data = bytes([_FOUR_ZEROS]) * 1056 + _ONE_DATA

        assert _refused(_write(tmp_path / "m.gguf", _gguf(tensors, data))) == message

    def test_refuses_a_large_tensor_of_ik_llama_cpps_old_type_143(self, tmp_path: Path) -> None:
        # 16 blocks of IQ1_TN take 864 bytes; read as PTQ1_0, the same 4096 weights take 896.
        tensors = [_tensor("w", [4096], _PTQ1_0, 0), _tensor("c", [4], _I2_S, 864)]
        data = bytes([0x80]) * 864 + _ONE_DATA

        assert _refused(_write(tmp_path / "m.gguf", _gguf(tensors, data))) == (
            "tensor 'c' begins at byte 864, inside tensor 'w'"
        )

    def test_refuses_tensors_out_of_order(self, tmp_path: Path) -> None:
        tensors = [
            _tensor("a", [4], _F32, 0),
            _tensor("b", [4], _F32, 64),
            _tensor("c", [4], _F32, 32),
        ]

        assert _refused(_write(tmp_path / "m.gguf", _gguf(tensors, bytes(80)))) == (
            "tensor 'c' begins at byte 32, before tensor 'b' at byte 64"
        )

    @pytest.mark.parametrize("offset", [0, 32])
    def test_refuses_a_tensor_that_begins_inside_a_counted_one(
        self, tmp_path: Path, offset: int
    ) -> None:
        tensors = [_tensor("a", [256], _I2_S, 0), _tensor("b", [4], _F32, offset)]

        assert _refused(_write(tmp_path / "m.gguf", _gguf(tensors, _i2_s(bytes(64))))) == (
            f"tensor 'b' begins at byte {offset}, inside tensor 'a'"
        )

    def test_lets_tensors_of_other_types_begin_at_the_same_byte(self, tmp_path: Path) -> None:
        # Their sizes depend on types Morrigan does not read, so only their order is checked.
        tensors = [
            _tensor("a", [0], _F32, 0),
            _tensor("b", [4], _F32, 0),
            _tensor("w", [4], _I2_S, 32),
        ]

        assert _counts(
            read_gguf(_write(tmp_path / "m.gguf", _gguf(tensors, bytes(32) + _ONE_DATA)))
        ) == {"w": Weights(plus=0, zeros=4, minus=0)}

    def test_checks_the_tensors_that_follow_one_of_another_type(self, tmp_path: Path) -> None:
        tensors = [
            _tensor("norm", [4], _F32, 0),
            _tensor("a", [256], _I2_S, 32),
            _tensor("b", [4], _F32, 64),
        ]

        path = _write(tmp_path / "m.gguf", _gguf(tensors, bytes(32) + _i2_s(bytes(64))))

        assert _refused(path) == "tensor 'b' begins at byte 64, inside tensor 'a'"

    def test_refuses_bytes_after_a_counted_tensor_that_belong_to_no_tensor(
        self, tmp_path: Path
    ) -> None:
        tensors = [_tensor("a", [4], _I2_S, 0), _tensor("b", [4], _F32, 96)]

        assert _refused(_write(tmp_path / "m.gguf", _gguf(tensors, bytes(112)))) == (
            "bytes 64 to 96 of the data belong to no tensor"
        )

    def test_refuses_a_header_cut_inside_a_tensor_description(self, tmp_path: Path) -> None:
        # Cut inside the tensor's offset, after enough bytes for one description.
        content = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + _tensor("w", [4], _I2_S, 0)

        assert _refused(_write(tmp_path / "m.gguf", content[:54])) == (
            "the file ended inside its header"
        )


class TestFiles:
    def test_refuses_a_folder(self, tmp_path: Path) -> None:
        with pytest.raises(OSError):  # noqa: PT011
            read_gguf(tmp_path)

    @_POSIX_ONLY
    @pytest.mark.usefixtures("no_hang")
    def test_refuses_a_named_pipe_without_waiting(self, tmp_path: Path) -> None:
        path = tmp_path / "pipe"
        os.mkfifo(path)

        assert _refused(path) == "the path does not lead to a regular file"

    @_POSIX_ONLY
    @pytest.mark.usefixtures("no_hang")
    def test_refuses_a_header_that_shrank_while_being_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(tmp_path / "m.gguf", _gguf(_ONE, _ONE_DATA))
        real_fstat = os.fstat
        opened_as: list[os.stat_result] = []

        def stale(descriptor: int) -> os.stat_result:
            # The file as it was opened, on every look, though it then lost all but 10
            # bytes: the reading itself has to find it short.
            if not opened_as:
                opened_as.append(real_fstat(descriptor))
                path.write_bytes(path.read_bytes()[:10])
            return opened_as[0]

        monkeypatch.setattr(os, "fstat", stale)

        assert _refused(path) == "the file ended inside its header"

    @_POSIX_ONLY
    @pytest.mark.usefixtures("no_hang")
    @pytest.mark.parametrize(
        ("tensor", "data"),
        [
            (_tensor("w", [4], _I2_S, 0), _ONE_DATA),
            (_tensor("w", [256], _TQ2_0, 0), _tq2_0(bytes([_FOUR_ZEROS]) * 64)),
        ],
        ids=["I2_S", "TQ2_0"],
    )
    def test_refuses_a_file_that_shrank_while_being_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tensor: bytes, data: bytes
    ) -> None:
        path = _write(tmp_path / "m.gguf", _gguf([tensor], data))
        real_fstat = os.fstat
        opened_as: list[os.stat_result] = []

        def stale(descriptor: int) -> os.stat_result:
            # The file as it was opened, on every look, though it then lost its data: the
            # reading itself has to find it short.
            if not opened_as:
                opened_as.append(real_fstat(descriptor))
                path.write_bytes(path.read_bytes()[: -len(data)])
            return opened_as[0]

        monkeypatch.setattr(os, "fstat", stale)

        assert _refused(path) == "the file ended before tensor 'w' did"


def test_refuses_a_file_written_over_while_it_is_read(
    tmp_path: Path, changed_while_read: Callable[[Path, Callable[[], object]], None]
) -> None:
    path = _write(tmp_path / "m.gguf", _gguf(_ONE, _ONE_DATA))
    # The same header, and four weights of 1 where there were four zeros.
    changed_while_read(path, lambda: path.write_bytes(_gguf(_ONE, _i2_s(b"\xaa"))))

    assert _refused(path) == "the file changed while it was read"
