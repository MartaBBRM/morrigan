"""Count exactly what ternary weights cost: bits, operations and energy.

A ternary weight is -1, 0 or 1, so passing an input through it needs no multiplication:
add, subtract or skip. Morrigan counts what that saves, exactly: the bits the weights
take in each way of storing them, the fewest bits any way can use, and the operations
one input costs, next to those of as many ordinary weights.
"""

from morrigan._errors import InvalidFileError, InvalidNumberError, MorriganError, NotTernaryError
from morrigan._gguf import read_gguf
from morrigan._packing import (
    FIVE_PER_BYTE,
    FLOAT16,
    FLOAT32,
    INT8,
    PQ2_0,
    PTQ1_0,
    Q2_0,
    TQ1_0,
    TQ2_0,
    TWO_BITS,
    Packing,
    least_bits,
)
from morrigan._safetensors import read_safetensors
from morrigan._weights import Operations, Tensor, Weights

__version__ = "0.1.0.dev0"

__all__ = [
    "FIVE_PER_BYTE",
    "FLOAT16",
    "FLOAT32",
    "INT8",
    "PQ2_0",
    "PTQ1_0",
    "Q2_0",
    "TQ1_0",
    "TQ2_0",
    "TWO_BITS",
    "InvalidFileError",
    "InvalidNumberError",
    "MorriganError",
    "NotTernaryError",
    "Operations",
    "Packing",
    "Tensor",
    "Weights",
    "__version__",
    "least_bits",
    "read_gguf",
    "read_safetensors",
]

# Report errors as `morrigan.X` in tracebacks rather than `morrigan._errors.X`.
for _error in (MorriganError, NotTernaryError, InvalidNumberError, InvalidFileError):
    _error.__module__ = __name__
del _error
