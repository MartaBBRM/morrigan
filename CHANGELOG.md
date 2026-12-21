# Changelog

Notable changes to morrigan. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- The summary on PyPI names everything morrigan counts and the files it reads, as the
  repository's description does.

### Fixed

- `read_safetensors` and `read_gguf` refuse a file that changes while it is read with
  `InvalidFileError`, as far as its size and the times the system keeps for it show: a
  write, or any other change the system notes for the file, such as new permissions or
  the file replaced at its path. A file written over in place, at the same size, was
  counted part from before the write and part from after. The change is reported even
  when the bytes written would be refused, such as a code for 2.

## [0.1.0] - 2026-12-21

First public release.

### Added

- `Weights`: ternary weights, known by how many are 1, 0 and -1, and `Weights.of` to
  count them in any collection of numbers, each exactly -1, 0 or 1. Weights add up with
  `+`.
- `Weights.bits` and `least_bits`: the bits the weights take in a way of storing them,
  and the fewest any way can use. Ways of storing them: `TWO_BITS`, `FIVE_PER_BYTE`,
  `TQ1_0`, `TQ2_0`, `PTQ1_0`, `PQ2_0`, `Q2_0`, `INT8`, `FLOAT16` and `FLOAT32`, or your
  own with `Packing`.
- `Weights.operations` and `Weights.dense_operations`: the additions, subtractions,
  multiplications and skipped zeros of one input through the weights, and through as many
  ordinary weights. `Operations.energy` prices them with the costs you give, exactly.
- `Weights.read_energy`: the energy of reading the weights once from memory, at a cost a
  bit that you give.
- `Tensor`: weights with the number of outputs they feed and of sums multiplied by a scale.
  `Tensor.scale_operations` counts what the scales cost, and `Tensor.lut_operations` what
  a kernel that looks sums up in tables costs, with the fewest additions that build the
  tables and lookups priced at the cost you give.
- `read_safetensors`: count the ternary weights of every packed tensor (U8, four to a
  byte) in a safetensors file, as BitNet b1.58 models are published; with
  `float_scales`, also of every matrix of floats that holds them, as TriLM models are.
- `read_gguf`: count the ternary weights of every tensor of type TQ1_0, TQ2_0, I2_S,
  Q2_0, PQ2_0 or PTQ1_0 in a GGUF file.
- `MorriganError`, the base of `InvalidNumberError`, `NotTernaryError` and
  `InvalidFileError`, which are also `ValueError`. Values of the wrong type raise
  `TypeError`.
- Every count is exact: ints, floats, Fractions, Decimals and NumPy numbers are read at
  their exact value. NumPy is not a dependency; nothing is.

[Unreleased]: https://github.com/MartaBBRM/morrigan/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/MartaBBRM/morrigan/releases/tag/v0.1.0
