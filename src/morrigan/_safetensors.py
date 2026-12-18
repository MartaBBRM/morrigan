"""Counting the ternary weights packed in a safetensors file."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import os

    from morrigan._weights import Weights

# Weights are read this many bytes at a time, so a large tensor never fills the memory.
_CHUNK = 1 << 24


def read_safetensors(path: str | os.PathLike[str]) -> dict[str, Weights]:
    """Count the ternary weights in every packed tensor of a safetensors file."""
    raise NotImplementedError
