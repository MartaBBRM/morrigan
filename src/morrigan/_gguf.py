"""Counting the ternary weights in a GGUF file, as llama.cpp and bitnet.cpp write them."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import os

    from morrigan._weights import Weights


def read_gguf(path: str | os.PathLike[str]) -> dict[str, Weights]:
    """Count the ternary weights in every TQ2_0 and I2_S tensor of a GGUF file."""
    msg = "Morrigan cannot read GGUF files yet"
    raise NotImplementedError(msg)
