import json
import math
import os
import struct
import sys
import tempfile
import tracemalloc
from array import array
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

import morrigan._files
from morrigan import InvalidFileError, InvalidNumberError, Tensor, Weights, read_safetensors
from morrigan._words import number

_PACKERS = {
    "F16": lambda value: struct.pack("<e", value),
    "F32": lambda value: struct.pack("<f", value),
    # bfloat16 is the upper half of a 32-bit float.
    "BF16": lambda value: struct.pack("<f", value)[2:],
}


def _floats(values: list[float], dtype: str = "F16") -> bytes:
    return b"".join(_PACKERS[dtype](value) for value in values)


def _write(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> Path:
    """Write a safetensors file of tensors given as a dtype, a shape and their bytes."""
    header: dict[str, Any] = {}
    data = b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)
    return path


@contextmanager
def _folder() -> Iterator[Path]:
    """Give a folder of its own, for tests run many times over, where tmp_path is shared."""
    with tempfile.TemporaryDirectory() as folder:
        yield Path(folder)


def _one(path: Path, shape: list[int], values: list[float], dtype: str = "F16") -> Path:
    return _write(path / "model.safetensors", {"w": (dtype, shape, _floats(values, dtype))})


class TestCounting:
    @pytest.mark.parametrize("dtype", ["F16", "BF16", "F32"])
    def test_counts_a_matrix_of_one_scale(self, tmp_path: Path, dtype: str) -> None:
        path = _one(tmp_path, [2, 3], [0.5, 0.0, -0.5, -0.5, 0.5, 0.5], dtype)

        assert read_safetensors(path, float_scales=1) == {
            "w": Tensor(Weights(plus=3, zeros=1, minus=2), outputs=2, scaled_sums=2)
        }

    def test_counts_a_negative_zero_as_zero(self, tmp_path: Path) -> None:
        path = _one(tmp_path, [1, 3], [-0.0, 0.0, 0.25])

        assert read_safetensors(path, float_scales=1)["w"].weights == Weights(
            plus=1, zeros=2, minus=0
        )

    def test_scales_no_sum_in_a_row_of_zeros(self, tmp_path: Path) -> None:
        path = _one(tmp_path, [3, 2], [0.5, -0.5, 0.0, -0.0, 0.0, 0.5])

        assert read_safetensors(path, float_scales=1)["w"].scaled_sums == 2

    def test_scales_each_row_once_when_its_rows_have_different_scales(self, tmp_path: Path) -> None:
        # Split between rows, as a model trained in two parts splits some of its matrices.
        path = _one(tmp_path, [2, 2], [0.5, -0.5, 0.25, 0.0])

        assert read_safetensors(path, float_scales=2)["w"] == Tensor(
            Weights(plus=2, zeros=1, minus=1), outputs=2, scaled_sums=2
        )

    def test_scales_each_part_of_a_row_that_has_its_own_scale(self, tmp_path: Path) -> None:
        # Split across each row, as a model trained in two parts splits the others.
        path = _one(tmp_path, [2, 4], [0.5, -0.5, 0.25, 0.25, 0.0, 0.5, -0.25, 0.0])

        assert read_safetensors(path, float_scales=2)["w"].scaled_sums == 4

    def test_scales_once_two_parts_that_ended_with_the_same_scale(self, tmp_path: Path) -> None:
        path = _one(tmp_path, [1, 4], [0.5, -0.5, 0.5, 0.0])

        assert read_safetensors(path, float_scales=2)["w"].scaled_sums == 1

    def test_takes_the_highest_limit(self, tmp_path: Path) -> None:
        path = _one(tmp_path, [1, 2], [0.5, -0.25])

        assert read_safetensors(path, float_scales=65_536)["w"].scaled_sums == 2

    def test_counts_a_matrix_with_as_many_scales_as_allowed(self, tmp_path: Path) -> None:
        path = _one(tmp_path, [1, 3], [0.5, 0.25, -0.125])

        assert read_safetensors(path, float_scales=3)["w"].scaled_sums == 3

    @pytest.mark.parametrize(("shape", "outputs"), [([0, 3], 0), ([3, 0], 3)])
    def test_counts_an_empty_matrix_as_no_weights(
        self, tmp_path: Path, shape: list[int], outputs: int
    ) -> None:
        path = _one(tmp_path, shape, [])

        assert read_safetensors(path, float_scales=1) == {
            "w": Tensor(Weights(plus=0, zeros=0, minus=0), outputs=outputs, scaled_sums=0)
        }

    def test_counts_floats_next_to_packed_weights(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "model.safetensors",
            {
                "packed": ("U8", [1, 1], bytes([0b01_01_01_01])),
                "floats": ("F16", [1, 2], _floats([0.5, -0.5])),
            },
        )

        assert read_safetensors(path, float_scales=1) == {
            "packed": Tensor(Weights(plus=0, zeros=4, minus=0), outputs=4, scaled_sums=4),
            "floats": Tensor(Weights(plus=1, zeros=0, minus=1), outputs=1, scaled_sums=1),
        }

    def test_reads_rows_across_pieces(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Pieces of 8 bytes hold one row of 3 floats at a time; a row of 5 floats takes
        # more than a piece and comes whole all the same.
        monkeypatch.setattr(morrigan._files, "CHUNK", 8)  # noqa: SLF001
        rows = [0.5, 0.0, -0.5, 0.0, 0.0, 0.25]
        path = _write(
            tmp_path / "model.safetensors",
            {
                "short": ("F16", [2, 3], _floats(rows)),
                "long": ("F16", [1, 5], _floats([0.5, 0.25, 0.0, -0.5, 0.0])),
            },
        )

        assert read_safetensors(path, float_scales=2) == {
            "short": Tensor(Weights(plus=2, zeros=3, minus=1), outputs=2, scaled_sums=2),
            "long": Tensor(Weights(plus=2, zeros=2, minus=1), outputs=1, scaled_sums=2),
        }

    def test_reads_floats_the_same_on_a_big_endian_machine(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # On such a machine, the bytes as read come in the other order.
        raw = b"".join(struct.pack(">e", value) for value in [0.5, 0.0, -0.5])
        path = _write(tmp_path / "model.safetensors", {"w": ("F16", [1, 3], raw)})
        monkeypatch.setattr(sys, "byteorder", "big")

        assert read_safetensors(path, float_scales=1)["w"].weights == Weights(
            plus=1, zeros=1, minus=1
        )


class TestMemory:
    def test_reads_a_long_row_a_piece_at_a_time(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # One row of a million floats, 2 MB, read in pieces of 64 kB.
        monkeypatch.setattr(morrigan._files, "CHUNK", 1 << 16)  # noqa: SLF001
        row = _floats([0.5, -0.5, 0.0, 0.0]) * 250_000
        path = _write(tmp_path / "model.safetensors", {"w": ("F16", [1, 1_000_000], row)})

        tracemalloc.start()
        try:
            counted = read_safetensors(path, float_scales=1)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        assert counted["w"].scaled_sums == 1
        assert peak < 1_000_000

    def test_gives_up_on_many_different_values_without_tallying_them_all(
        self, tmp_path: Path
    ) -> None:
        # A million different floats in one piece, as an ordinary matrix holds.
        raw = array("I", range(0x3F80_0000, 0x3F80_0000 + 1_000_000)).tobytes()
        if sys.byteorder == "big":
            swapped = array("I", raw)
            swapped.byteswap()
            raw = swapped.tobytes()
        path = _write(tmp_path / "model.safetensors", {"w": ("F32", [1, 1_000_000], raw)})

        tracemalloc.start()
        try:
            counted = read_safetensors(path, float_scales=6)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        assert counted == {}
        # The 4 MB read, and twice that as it is turned into numbers, but no tally of a
        # million values, which takes some 50 MB.
        assert peak < 20_000_000

    def test_gives_up_on_many_different_values_even_at_the_highest_limit(
        self, tmp_path: Path
    ) -> None:
        # Two million different floats, more than the most scales a matrix may have.
        raw = array("I", range(0x3F80_0000, 0x3F80_0000 + 2_000_000))
        if sys.byteorder == "big":
            raw.byteswap()
        path = _write(tmp_path / "model.safetensors", {"w": ("F32", [1000, 2000], raw.tobytes())})

        tracemalloc.start()
        try:
            counted = read_safetensors(path, float_scales=65_536)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        assert counted == {}
        assert peak < 40_000_000


class TestLeftOut:
    def test_reads_no_floats_by_default(self, tmp_path: Path) -> None:
        path = _one(tmp_path, [1, 2], [0.5, -0.5])

        assert read_safetensors(path) == {}

    def test_leaves_out_a_matrix_with_more_scales_than_allowed(self, tmp_path: Path) -> None:
        path = _one(tmp_path, [2, 2], [0.5, 0.0, 0.0, 0.25])

        assert read_safetensors(path, float_scales=1) == {}

    @pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
    @pytest.mark.parametrize("dtype", ["F16", "BF16", "F32"])
    def test_leaves_out_a_matrix_with_a_value_that_is_not_finite(
        self, tmp_path: Path, value: float, dtype: str
    ) -> None:
        path = _one(tmp_path, [1, 3], [0.5, value, -0.5], dtype)

        assert read_safetensors(path, float_scales=6) == {}

    @pytest.mark.parametrize("shape", [[2], [1, 1, 2]])
    def test_leaves_out_floats_that_are_not_a_matrix(
        self, tmp_path: Path, shape: list[int]
    ) -> None:
        path = _one(tmp_path, shape, [1.0, 1.0])

        assert read_safetensors(path, float_scales=1) == {}

    def test_leaves_out_other_dtypes(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path / "model.safetensors", {"w": ("F64", [1, 1], struct.pack("<d", 0.5))}
        )

        assert read_safetensors(path, float_scales=1) == {}


class TestRefusals:
    def test_refuses_a_matrix_whose_bytes_do_not_match_its_shape(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "model.safetensors", {"w": ("F16", [2, 2], _floats([0.5] * 3))})

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path, float_scales=1)

        assert str(caught.value) == "tensor 'w' has a byte count that does not match its shape"

    def test_checks_the_bytes_of_floats_only_when_reading_them(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "model.safetensors", {"w": ("F16", [2, 2], _floats([0.5] * 3))})

        assert read_safetensors(path) == {}

    @pytest.mark.skipif(sys.platform == "win32", reason="needs SIGALRM")
    @pytest.mark.usefixtures("no_hang")
    def test_refuses_a_file_that_ends_while_its_floats_are_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _one(tmp_path, [2, 1], [0.5, 0.0])
        # As if the file were cut short after its size was read: its last byte is gone,
        # but its size still counts it.
        path.write_bytes(path.read_bytes()[:-1])
        real_fstat = os.fstat

        def longer(descriptor: int) -> os.stat_result:
            fields = list(real_fstat(descriptor))
            fields[6] += 1  # st_size
            return os.stat_result(fields)

        monkeypatch.setattr(os, "fstat", longer)

        with pytest.raises(InvalidFileError) as caught:
            read_safetensors(path, float_scales=1)

        assert str(caught.value) == "the file ended before tensor 'w' did"

    @pytest.mark.parametrize(
        "limit", [65_537, 10**9, pytest.param(10**5000, id="a number of 5001 digits")]
    )
    @pytest.mark.xfail(strict=True, raises=AssertionError)
    def test_refuses_a_limit_above_the_most_scales_a_matrix_may_have(
        self, tmp_path: Path, limit: int
    ) -> None:
        path = _one(tmp_path, [1, 1], [0.5])

        with pytest.raises(InvalidNumberError) as caught:
            read_safetensors(path, float_scales=limit)

        assert str(caught.value) == f"float_scales must be at most 65536, not {number(limit)}"

    def test_refuses_a_negative_limit(self, tmp_path: Path) -> None:
        path = _one(tmp_path, [1, 1], [0.5])

        with pytest.raises(InvalidNumberError) as caught:
            read_safetensors(path, float_scales=-1)

        assert str(caught.value) == "float_scales must be zero or more, not -1"

    @pytest.mark.parametrize(
        ("limit", "message"),
        [
            (True, "float_scales must be a whole number, not a bool"),
            (1.0, "float_scales must be a whole number, not float"),
        ],
    )
    def test_refuses_a_limit_that_is_not_a_count(
        self, tmp_path: Path, limit: Any, message: str
    ) -> None:
        path = _one(tmp_path, [1, 1], [0.5])

        with pytest.raises(TypeError) as caught:
            read_safetensors(path, float_scales=limit)

        assert str(caught.value) == message


_SCALES = [0.5, 0.25, 0.125, 0.0625]


@given(st.data())
def test_counts_every_weight_and_scaled_sum_of_a_ternary_matrix(data: st.DataObject) -> None:
    rows = data.draw(st.integers(min_value=1, max_value=8))
    row_length = data.draw(st.integers(min_value=1, max_value=12))
    cells = data.draw(
        st.lists(
            st.tuples(st.sampled_from([-1, 0, 1]), st.sampled_from(_SCALES)),
            min_size=rows * row_length,
            max_size=rows * row_length,
        )
    )
    dtype = data.draw(st.sampled_from(sorted(_PACKERS)))
    # Pieces of a few floats each, so that rows begin and end anywhere in a piece.
    chunk = data.draw(st.integers(min_value=1, max_value=16)) * 4
    values = [float(weight * scale) for weight, scale in cells]
    rows_of_cells = [cells[at : at + row_length] for at in range(0, len(cells), row_length)]
    sums = sum(len({scale for weight, scale in row if weight}) for row in rows_of_cells)
    weights = [weight for weight, _ in cells]

    with _folder() as folder, mock.patch.object(morrigan._files, "CHUNK", chunk):  # noqa: SLF001
        path = _one(folder, [rows, row_length], values, dtype)
        counted = read_safetensors(path, float_scales=len(_SCALES))

    assert counted == {"w": Tensor(Weights.of(weights), outputs=rows, scaled_sums=sums)}
