# Morrigan

Count exactly what ternary weights cost: bits, operations and energy.

> Status: alpha. The API may still change before 1.0.

## Install

```sh
pip install morrigan
```

or `uv add morrigan`. Requires Python 3.11 or newer. No dependencies.

## Weights that are -1, 0 or 1

Some neural networks are trained so that every weight in their large layers is -1, 0
or 1. Passing an input through such a weight needs no multiplication: a weight of 1 adds
the input, -1 subtracts it and 0 skips it. Storing it needs less than two bits.

How much less, and how many operations does that save? Morrigan counts it exactly, from
the weights you give it:

```python
>>> from morrigan import Weights
>>> weights = Weights.of([1, 0, -1, 0, 1, -1, 0, 0])
>>> weights
Weights(plus=2, zeros=4, minus=2)
>>> weights.operations
Operations(additions=2, subtractions=2, multiplications=0, skipped=4)
>>> weights.dense_operations
Operations(additions=8, subtractions=0, multiplications=8, skipped=0)

```

`operations` is what one input costs to pass through these weights; `dense_operations`
is what it would cost through as many ordinary weights, each multiplied and added.
Every zero is a skipped operation, which is why Morrigan counts real weights rather than
assuming an average.

`Weights.of` takes any collection of numbers whose exact value is -1, 0 or 1: ints,
floats such as `1.0`, Fractions, Decimals, NumPy numbers, or a NumPy array flattened with
`ravel()`. For a whole model, count the weights with your own tools and give the counts,
for example with NumPy:

```py
plus, zeros, minus = (np.count_nonzero(w == v) for v in (1, 0, -1))
layer = Weights(plus=plus, zeros=zeros, minus=minus)
```

The rest of this page uses a layer of 4096 × 4096 weights with made-up counts:

```python
>>> layer = Weights(plus=5_000_000, zeros=6_777_216, minus=5_000_000)
>>> layer.count
16777216

```

## Bits

A weight that can be one of three values carries log2(3) ≈ 1.585 bits. Real formats
spend a little more, to be quick to unpack or to store a shared scale. Morrigan knows
the common ones and gives the exact size, the padding of a last, partial block included:

```python
>>> from morrigan import FIVE_PER_BYTE, FLOAT16, TQ1_0, TQ2_0, TWO_BITS
>>> layer.bits(FLOAT16) // 8
33554432
>>> layer.bits(TWO_BITS) // 8
4194304
>>> layer.bits(TQ2_0) // 8
4325376
>>> layer.bits(TQ1_0) // 8
3538944
>>> layer.bits(FIVE_PER_BYTE) // 8
3355444
>>> layer.least_bits
26591259

```

`least_bits` is the fewest bits any way of storing these weights can use, exactly:
the smallest k with 2**k ≥ 3**count.

| Packing | Bits a weight | How |
|---|---|---|
| `TWO_BITS` | 2 | each weight in 2 bits, four to a byte |
| `FIVE_PER_BYTE` | 1.6 | five weights as one base-3 number: 3**5 = 243 fits in 256 |
| `TQ1_0` | 1.6875 | GGUF type: 256 weights in 54 bytes, a 16-bit scale included |
| `TQ2_0` | 2.0625 | GGUF type: 256 weights at 2 bits and a 16-bit scale, 66 bytes |
| `INT8`, `FLOAT16`, `FLOAT32` | 8, 16, 32 | one ordinary number a weight |

Describe any other way with `Packing(name, weights=..., bits=...)`: a block of
`weights` weights in `bits` bits. Morrigan refuses a block too small to hold every
value its weights can take.

## Energy

Energy depends on the chip, so Morrigan does not guess it: give it what one addition and
one multiplication cost, in any unit, and it adds them up exactly. A subtraction costs
what an addition does, and a skipped weight costs nothing.

For example, with the estimates for a 7 nm chip that papers on ternary networks quote
from Horowitz (ISSCC 2014) and Zhang et al. (2022), in picojoules: 8-bit integer
addition 0.007 and multiplication 0.07; 16-bit float addition 0.16 and multiplication
0.34. Here is one input through the ternary layer, and through as many ordinary
weights, both computing with 8-bit integers:

```python
>>> from fractions import Fraction
>>> int8 = {"add": Fraction("0.007"), "multiply": Fraction("0.07")}
>>> layer.operations.energy(**int8)
Fraction(70000, 1)
>>> layer.dense_operations.energy(**int8)
Fraction(161480704, 125)

```

About 70 nanojoules against 1.29 microjoules: some 18 times less, all of it from adding,
subtracting and skipping instead of multiplying. Ordinary weights are often 16-bit
floats instead:

```python
>>> layer.dense_operations.energy(add=Fraction("0.16"), multiply=Fraction("0.34"))
Fraction(8388608, 1)

```

That is 8.4 microjoules, some 120 times the ternary layer, but most of that gap comes
from the number format, 16-bit floats against 8-bit integers, not from the weights being
ternary. Compare in the same format to see what ternary weights alone save.

These are estimates of the arithmetic alone: moving weights from memory often costs more
than computing with them, and Morrigan does not count that.

## A real model

`read_safetensors` counts the weights of every packed tensor in a safetensors file, the
way models of the BitNet b1.58 family are published: four weights to a byte. It reads only
those bytes, a piece at a time, and leaves out the embeddings, norms and scales, which are
not ternary:

```py
from morrigan import Weights, read_safetensors

layers = read_safetensors("model.safetensors")
model = sum(layers.values(), Weights(plus=0, zeros=0, minus=0))
```

For [BitNet b1.58 2B4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T), this takes
about ten seconds on a laptop and finds:

- 2,084,044,800 ternary weights in 210 tensors: 42.2% zeros, 28.9% ones and 28.9% minus
  ones, so close to half of all the operations an input needs are skipped.
- From 36% zeros (the value projections of some attention layers) to 60% (the
  feed-forward layers of layer 1): an average hides how much they differ.
- 521,011,200 bytes in the file, at 2 bits a weight, against 412,891,608 bytes for
  `least_bits`, close to the 0.4 GB of memory the model's technical report gives.

## What Morrigan promises, and what it does not

- Every count is exact: whole numbers for bits and operations, Fractions for energy.
  Floats are read at their exact value and never rounded.
- A weight that is not exactly -1, 0 or 1 is refused with `NotTernaryError`, never
  rounded to the nearest one.
- It counts; it does not measure. Speed and energy on a real machine depend on the
  hardware, the kernels and the memory, which Morrigan does not model.
- Operations are counted the simple way: every output starts from zero and each weight
  adds its share. Scaling the outputs afterwards, and kernels that reuse partial sums
  through lookup tables, are not counted.

## Why base 3 never fits bits exactly

No power of 2 equals a power of 3: 2, 4, 8, 16, … and 3, 9, 27, 81, … never meet, because
one is always even and the other always odd. So log2(3) is not a fraction, its digits
never end or repeat in any base, and no way of packing ternary weights into bits
wastes nothing. Packing more weights together only comes closer: five in 8 bits is 1.6
bits a weight, 41 in 65 bits about 1.5854.

## Why the name Morrigan?

The Morrígan is a figure of Irish mythology, a goddess of war, fate and prophecy, often
appearing as a crow. She is frequently a trio of sisters, named in different sources as
Badb, Macha and Nemain, or Anand. Three figures in one, like the three values of a
ternary weight; and prophecy, like the predictions of the networks that use them. She is
still honoured in modern Celtic paganism, and the name is used here with respect.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
make install-hooks  # checks on commit, the full gate on push
make gate           # lint, strict type checks, tests with coverage and doctests
```

`make mutate` runs mutation testing and `make gate-matrix` runs the tests on every
supported Python.

## License

[MIT](https://github.com/MartaBBRM/morrigan/blob/main/LICENSE) © 2026 Marta Błahuta
