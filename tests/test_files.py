import io
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import morrigan._files
from morrigan import InvalidFileError, NotTernaryError
from morrigan._files import opened, pieces, tally


@pytest.mark.parametrize(
    ("chunk", "step", "sizes"),
    [
        (8, 1, [8, 8, 4]),
        (8, 3, [6, 6, 6, 2]),
        # A block larger than a piece is still read whole, one block to a piece.
        (2, 5, [5, 5, 5, 5]),
        (2, 20, [20]),
    ],
)
def test_reads_pieces_of_whole_blocks_and_no_larger_than_needed(
    monkeypatch: pytest.MonkeyPatch, chunk: int, step: int, sizes: list[int]
) -> None:
    monkeypatch.setattr(morrigan._files, "CHUNK", chunk)  # noqa: SLF001
    file = io.BytesIO(bytes(range(30)))

    read = list(pieces(file, 5, 20, "w", step))

    assert [len(piece) for piece in read] == sizes
    assert b"".join(read) == bytes(range(5, 25))


class _Watched(io.BytesIO):
    """A file in memory that notes how many bytes each read asks for."""

    def __init__(self, content: bytes) -> None:
        super().__init__(content)
        self.asked: list[int] = []

    def read(self, size: int | None = -1, /) -> bytes:
        self.asked.append(-1 if size is None else size)
        return super().read(size)


def test_tallies_bytes_reading_no_more_than_a_piece_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(morrigan._files, "CHUNK", 1)  # noqa: SLF001
    file = _Watched(b"\x00\x01\x01\x02")

    seen = tally(file, 1, 3, "w")

    assert seen == {1: 2, 2: 1}
    assert file.asked == [1, 1, 1]


class _Trickling(io.BytesIO):
    """A file that gives at most 3 bytes a read, as a slow disk or a network share may."""

    def read(self, size: int | None = -1, /) -> bytes:
        return super().read(3 if size is None or size < 0 else min(size, 3))


def test_reads_whole_pieces_from_a_file_that_gives_fewer_bytes_than_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(morrigan._files, "CHUNK", 8)  # noqa: SLF001
    file = _Trickling(bytes(range(30)))

    read = list(pieces(file, 5, 20, "w", 4))

    assert [len(piece) for piece in read] == [8, 8, 4]
    assert b"".join(read) == bytes(range(5, 25))


def _model(tmp_path: Path) -> Path:
    path = tmp_path / "model"
    path.write_bytes(b"\x55")
    return path


def _seen_changed(monkeypatch: pytest.MonkeyPatch, changed: str) -> None:
    """Make every look at a file after the first find `changed` moved, as a change would."""
    real_fstat = os.fstat
    looks: list[SimpleNamespace] = []

    def fstat(descriptor: int) -> SimpleNamespace:
        found = real_fstat(descriptor)
        look = SimpleNamespace(
            st_mode=found.st_mode,
            st_size=found.st_size,
            st_mtime_ns=found.st_mtime_ns,
            st_ctime_ns=found.st_ctime_ns,
        )
        if looks:
            setattr(look, changed, getattr(look, changed) + 1)
        looks.append(look)
        return look

    monkeypatch.setattr(os, "fstat", fstat)


@pytest.mark.parametrize("changed", ["st_size", "st_mtime_ns", "st_ctime_ns"])
def test_refuses_a_file_found_changed_once_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    path = _model(tmp_path)
    _seen_changed(monkeypatch, changed)

    with pytest.raises(InvalidFileError) as caught, opened(path):
        pass

    assert str(caught.value) == "the file changed while it was read"


def test_blames_a_change_before_an_error_found_in_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _model(tmp_path)
    _seen_changed(monkeypatch, "st_mtime_ns")
    found = NotTernaryError("a byte with the code for 2")

    with pytest.raises(InvalidFileError) as caught, opened(path):
        raise found

    assert str(caught.value) == "the file changed while it was read"
    assert caught.value.__context__ is found


def test_lets_an_error_through_from_a_file_that_did_not_change(tmp_path: Path) -> None:
    found = NotTernaryError("a byte with the code for 2")

    with pytest.raises(NotTernaryError) as caught, opened(_model(tmp_path)):
        raise found

    assert caught.value is found
