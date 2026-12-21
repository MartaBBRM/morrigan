# Morrigan

[![DOI](https://zenodo.org/badge/github/1501996095.svg)](https://doi.org/10.5281/zenodo.25483725)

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
Operations(additions=2, subtractions=2, multiplications=0, skipped=4, lookups=0)
>>> weights.dense_operations
Operations(additions=8, subtractions=0, multiplications=8, skipped=0, lookups=0)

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
>>> from morrigan import FIVE_PER_BYTE, FLOAT16, PTQ1_0, TQ1_0, TQ2_0, TWO_BITS
>>> layer.bits(FLOAT16) // 8
33554432
>>> layer.bits(TWO_BITS) // 8
4194304
>>> layer.bits(TQ2_0) // 8
4325376
>>> layer.bits(PTQ1_0) // 8
3670016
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
| `PTQ1_0` | 1.75 | GGUF type: 128 weights in 28 bytes, a 16-bit scale included |
| `TQ2_0` | 2.0625 | GGUF type: 256 weights at 2 bits and a 16-bit scale, 66 bytes |
| `PQ2_0` | 2.125 | GGUF type: a 16-bit scale and 128 weights at 2 bits, 34 bytes |
| `Q2_0` | 2.25 | GGUF type: a 16-bit scale and 64 weights at 2 bits, 18 bytes |
| `INT8`, `FLOAT16`, `FLOAT32` | 8, 16, 32 | one ordinary number a weight |

Describe any other way with `Packing(name, weights=..., bits=...)`: a block of
`weights` weights in `bits` bits. Morrigan refuses a block too small to hold every
value its weights can take.

## Energy

Energy depends on the chip, so Morrigan does not guess it: give it what one addition and
one multiplication cost, in any unit, and it adds them up exactly. A subtraction costs
what an addition does, and a skipped weight costs nothing.

For example, with the estimates for a 7 nm chip in Table 2 of
[BitNet](https://arxiv.org/abs/2310.11453), the 1-bit model that BitNet b1.58 builds on,
which cite Horowitz (ISSCC 2014) and Zhang et al. (2022), in picojoules: 8-bit integer
addition 0.007 and multiplication 0.07; 16-bit float addition 0.16 and multiplication
0.34. Here is one input through the ternary layer, and through as many ordinary weights,
both computing with 8-bit integers:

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
>>> fp16 = {"add": Fraction("0.16"), "multiply": Fraction("0.34")}
>>> layer.dense_operations.energy(**fp16)
Fraction(8388608, 1)

```

That is 8.4 microjoules, some 120 times the ternary layer, but most of that gap comes
from the number format, 16-bit floats against 8-bit integers, not from the weights being
ternary. Compare in the same format to see what ternary weights alone save.

Ternary weights are really -1, 0 or 1 times a scale, and each sum has to be multiplied by
its scale at the end. `Tensor` counts that apart, given how many outputs the layer has
and how many of its sums are scaled: one multiplication and one addition for each.
Apart, because scales are not ternary: the files Morrigan reads store them as floats, so
here they are priced as 16-bit floats while the weights stay 8-bit integers. One scale
for the whole layer, as in BitNet b1.58, still scales the sum of every output, so
`scaled_sums` is 4096, the number of outputs; one scale for every 128 weights of a row, as
in PTQ1_0, scales 32 sums in each, 131,072 in all:

```python
>>> from morrigan import Tensor
>>> weights = layer.operations.energy(**int8)
>>> weights + Tensor(layer, outputs=4096, scaled_sums=4096).scale_operations().energy(**fp16)
Fraction(72048, 1)
>>> weights + Tensor(layer, outputs=4096, scaled_sums=131_072).scale_operations().energy(**fp16)
Fraction(135536, 1)

```

The multiplications are few, 0.02% and 0.78% of the weights, but each is a float
multiplication, close to fifty times an 8-bit addition here. One scale for the layer
adds about 3% to its 70 nanojoules; a scale for every 128 weights almost doubles them, to
136 nanojoules, and ternary weights then save some 9.5 times against the ordinary 8-bit
weights above, counted without scales of their own, instead of 18.

Fast kernels can cut the additions another way: they split each row into groups of a few
weights and read the sum of each group, times its inputs, from a table built once for
each input and shared by every row. `Tensor.lut_operations` counts that: one lookup for
each group of each output, as many additions to gather them, and the fewest additions
that build the tables. Zeros are not skipped there, as a group of zeros is looked up too.
For groups of 2 weights, as in [bitnet.cpp](https://arxiv.org/abs/2502.11880)'s TL1, of 3
as in its TL2, and of 5 as in the [Platinum](https://arxiv.org/abs/2511.21910)
accelerator:

```python
>>> tensor = Tensor(layer, outputs=4096, scaled_sums=4096)
>>> for size in (2, 3, 5):
...     lut = tensor.lut_operations(weights_per_lookup=size)
...     print(size, lut.additions, lut.lookups)
2 8392704 8388608
3 5608786 5595136
5 3453724 3358720

```

Against 10,000,000 additions and subtractions, the larger the groups, the fewer the
additions, but each lookup reads from a table. What that costs depends on where the
table is kept, and the estimates above give no cost for it, so Morrigan asks for one and
never takes it as zero. What it can tell is how cheap a lookup has to be for the tables
to save energy: the energy saved on additions, divided by the lookups.

```python
>>> def most_a_lookup_may_cost(size):
...     lut = tensor.lut_operations(weights_per_lookup=size)
...     saved = layer.operations.energy(**int8) - lut.energy(**int8, lookup=0)
...     return saved / lut.lookups
>>> [f"{float(most_a_lookup_may_cost(size) / int8['add']):.0%}" for size in (2, 3, 5)]
['19%', '78%', '195%']

```

With groups of 2, a lookup has to cost less than a fifth of an 8-bit addition; of 3,
less than four fifths; of 5, less than twice one. A table kept in registers can be read
that cheaply, but not one kept further away: in the table of Horowitz that the next
section uses, at 45 nm, reading 64 bits from an 8 KB cache costs 10 picojoules, over 300
times an 8-bit addition at 0.03.

These are estimates of the arithmetic alone. Moving the weights from memory often costs
more than computing with them: that is the next section.

## Memory

When a model answers one input at a time and its weights do not fit in a cache, every
weight comes from memory once for each input. `read_energy` gives what that costs, from
the bits the weights take in a packing and what reading one bit costs, a number you give,
as for arithmetic. Horowitz, in
[Computing's Energy Problem](https://doi.org/10.1109/ISSCC.2014.6757323) (ISSCC 2014), gives
rough costs at 45 nm in one table, Figure 1.1.9: reading 64 bits from DRAM costs 1.3 to
2.6 nanojoules, 20.3 to 40.6 picojoules a bit, while an 8-bit addition costs 0.03
picojoules and an 8-bit multiplication 0.2. With the lower DRAM figure:

```python
>>> dram = Fraction(1300, 64)
>>> layer.read_energy(TWO_BITS, bit=dram)
Fraction(681574400, 1)
>>> int8_45nm = {"add": Fraction("0.03"), "multiply": Fraction("0.2")}
>>> layer.operations.energy(**int8_45nm)
Fraction(300000, 1)
>>> layer.dense_operations.energy(**int8_45nm)
Fraction(96468992, 25)

```

About 682 microjoules to read the layer at 2 bits a weight for one input, against 0.3
microjoules for its ternary arithmetic and 3.9 for as many ordinary weights in 8-bit
integers: some 2,300 and 180 times more, and twice that with the higher DRAM figure. All
these costs come from the same table and the same generation of chips, so they can be
compared, as the rough estimates the table says they are. They are higher than the 7 nm
figures of the section before, which come from elsewhere: compare costs from one source.

Comparing packings needs no cost at all: at any cost a bit, storing these weights in the
fewest bits possible would read this much less than storing them at 2 bits a weight:

```python
>>> f"{1 - layer.least_bits / layer.bits(TWO_BITS):.1%}"
'20.8%'

```

## A real model

`read_safetensors` counts the weights of every packed tensor in a safetensors file, the
way models of the BitNet b1.58 family are published: four weights to a byte. It takes
every tensor of bytes (dtype U8) for packed weights, so the file must hold no other: bytes
of another kind, such as a mask, would be counted as weights, or have the whole file
refused for a code for 2. It reads only those bytes, a piece at a time, and leaves out the
embeddings, norms and scales, which are not ternary. Each tensor comes as a `Tensor`: its
weights, how many outputs they feed and how many of their sums are scaled, read from the
file's shapes:

```py
from morrigan import Weights, read_safetensors

layers = read_safetensors("model.safetensors")
model = sum((layer.weights for layer in layers.values()), Weights(plus=0, zeros=0, minus=0))
scales = sum(layer.scale_operations().multiplications for layer in layers.values())
```

For [BitNet b1.58 2B4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T), it finds
2,084,044,800 ternary weights in 210 tensors:

```python
>>> from morrigan import TWO_BITS
>>> model = Weights(plus=602_187_821, zeros=879_693_294, minus=602_163_685)
>>> model.count
2084044800
>>> model.bits(TWO_BITS) // 8
521011200
>>> model.least_bits
3303132858
>>> -(-model.least_bits // 8)  # in whole bytes, rounded up
412891608
>>> [f"{part / model.count:.1%}" for part in (model.zeros, model.plus, model.minus)]
['42.2%', '28.9%', '28.9%']

```

- 42.2% of the weights are zeros, 28.9% ones and 28.9% minus ones, so about two in five
  of the additions an input needs in these tensors are skipped. The rest of the model,
  such as the embeddings, the attention scores between words and the final comparison
  with the whole vocabulary, is not ternary and is not counted.
- Counted tensor by tensor in the same file, zeros range from 36% (the value projections
  of some attention layers) to 60% (the feed-forward tensors of `model.layers.1`, the
  second layer): an average hides how much they differ.
- The model has one scale for each tensor, so `scales` is one multiplication for each
  output of each tensor: 683,520 for an input, next to 1,204,351,506 additions and
  subtractions.
- The file stores the weights in 521,011,200 bytes, at 2 bits a weight. The fewest
  possible, 3,303,132,858 bits, are 412,891,608 bytes rounded up to whole bytes, close to
  the 0.4 GB of non-embedding memory in Table 1 of the
  [BitNet b1.58 2B4T Technical Report](https://arxiv.org/abs/2504.12285).

## GGUF files

`read_gguf` does the same for a GGUF file, the format llama.cpp and bitnet.cpp run models
from. It counts the tensors of six types that hold ternary weights:

- TQ2_0, llama.cpp's, and I2_S, bitnet.cpp's, keep each weight in 2 bits.
- Q2_0, llama.cpp's, and PQ2_0, PrismML's, keep each weight in 2 bits too, in blocks of
  64 and 128 weights. Their fourth code stands for 2: a tensor that uses it is not
  ternary, and raises `NotTernaryError`. The quantizers of llama.cpp and PrismML never
  write that code, as they scale each block by its largest weight, so any model they
  store in these types is counted as ternary, whether or not it was trained to be.
- TQ1_0 and PTQ1_0, llama.cpp's, pack most weights five to a byte, as a number in base
  3: in blocks of 256 weights in 54 bytes, and of 128 weights in 28 bytes. A byte of five
  weights reads as five digits whatever its value, so none is refused, though llama.cpp
  writes only 243 of the 256 values; a byte of four weights, only 81.

The scales stored next to the weights are not read, nor is any other tensor, but each
tensor comes as a `Tensor` that knows how many of its sums are scaled: one for each
block, or in I2_S, with one scale for the tensor, one for each output.

```py
from morrigan import read_gguf

layers = read_gguf("model.gguf")
```

Microsoft also publishes BitNet b1.58 2B4T as a
[GGUF file](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf), with its weights in
I2_S. `read_gguf` finds the same 210 tensors there, under other names, and the same counts
as in the safetensors file, tensor by tensor.

PrismML publishes [Ternary Bonsai 2 2B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)
with the same weights in three files: PTQ1_0, PQ2_0 and Q2_0. `read_gguf` finds the same
1,880,096,768 ternary weights in all three, in 151 tensors, the embeddings among them,
with the same counts tensor by tensor, and a model unlike BitNet b1.58 2B4T:

```python
>>> bonsai = Weights(plus=632_755_984, zeros=613_637_416, minus=633_703_368)
>>> bonsai.count
1880096768
>>> [f"{part / bonsai.count:.1%}" for part in (bonsai.zeros, bonsai.plus, bonsai.minus)]
['32.6%', '33.7%', '33.7%']
>>> from morrigan import PQ2_0, Q2_0
>>> [bonsai.bits(packing) // 8 for packing in (PTQ1_0, PQ2_0, Q2_0)]
[411271168, 499400704, 528777216]

```

The PTQ1_0 file holds these weights in 411,271,168 bytes. The whole file is 429,183,456
bytes, the 0.43 GB the whitepaper gives for the language model: the rest is 6,913,280
bytes of tensors that are not ternary, such as norms, a header of 10,998,978 bytes that
holds the vocabulary among other things, and 30 bytes of padding that start the data at a
multiple of 32.

About a third of the weights are zeros, and every tensor is close to that, from 32.3% to
32.8%, where BitNet b1.58 2B4T has 42.2% overall and 36% to 60% by tensor. PrismML's
[whitepaper](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/bonsai-2-small-whitepaper.pdf)
describes the format and a Hadamard rotation of the weights, but not how each weight
becomes -1, 0 or 1: Morrigan shows what came out, not why.

Bonsai also has many more scales: one for every 128 weights in the PTQ1_0 file, so
14,688,256 scale multiplications for an input, some 21 times the 683,520 of BitNet b1.58
2B4T with its one scale for each tensor. 3,973,120 of them are in `token_embd`, which
Bonsai also uses as its output layer, ternary there where BitNet b1.58 2B4T keeps it in
16-bit floats; without it, Bonsai has some 16 times as many. With the 7 nm estimates from
the section on energy, weights as 8-bit integers and scales as 16-bit floats, the scales
add this much to the arithmetic of the weights:

```python
>>> from morrigan import Operations
>>> def scales(count):
...     return Operations(
...         additions=count, subtractions=0, multiplications=count, skipped=0, lookups=0
...     )
>>> [
...     f"{float(scales(count).energy(**fp16) / weights.operations.energy(**int8)):.0%}"
...     for count, weights in ((683_520, model), (14_688_256, bonsai))
... ]
['4%', '83%']

```

Finer scales let a model fit its weights more closely; here they cost more than four
fifths of the energy of the ternary weights themselves.

GGUF gives each type a number, and programs built on copies of llama.cpp's code, and
llama.cpp itself over time, give some of the numbers above 35 to different types.
bitnet.cpp's TL1, also ternary, is among them, so it is left out. I2_S is 36 in
bitnet.cpp and in [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp); llama.cpp
gave 36 to a type it has since taken out of files. Q2_0 is 42 and PTQ1_0 is 143 in
llama.cpp, in [PrismML](https://github.com/PrismML-Eng/llama.cpp)'s copy and in
ik_llama.cpp, and PQ2_0 is 142 in the last two. But bitnet.cpp gives 42 to TL2, and
in 2024 ik_llama.cpp gave 42 and then 142 to IQ2_TN, and 143 to IQ1_TN, ternary types it
has since dropped. Morrigan reads such a tensor as the type its number has here: a large
one is refused, as it takes a different number of bytes, but a small one can fit in the
padding before the next tensor and is then counted in the wrong layout. ik_llama.cpp
also repacks the ternary types for its own kernels, as PQ2_0_R8 and PTQ1_0_R8: Morrigan
does not read those, and leaves out a tensor of one, as it does any type it does not
count.

## Weights stored as floats

Some ternary models are published unpacked: each weight is an ordinary float, zero or plus
or minus a scale, so that programs for ordinary models can run them. `read_safetensors`
counts those too when given `float_scales`, the most different scales a matrix may have.
A limit is needed: any matrix of floats would hold ternary weights if each weight could
have a scale of its own. Matrices with more scales, such as the embeddings, are left out,
and so are vectors, such as norms. Reading floats reads each matrix of ternary weights
whole, so it takes longer than reading packed ones, and it is off unless asked for.

```py
from morrigan import read_safetensors

layers = read_safetensors("model.safetensors", float_scales=2)
```

[TriLM](https://huggingface.co/SpectraSuite) models, from the
[Spectra](https://arxiv.org/abs/2407.12327) suite, keep their weights in 16-bit floats.
They were trained in parts, each with its own scales: as many parts as
`pretraining_model_parallel` in each model's `config.json`, 1 up to TriLM 830M, 2 for
1.1B and 1.5B, 3 for 2.4B and 6 for 3.9B. That number is the limit to give: with a smaller
one, only the matrices whose parts ended with the same scale are counted, 9 of the 168 in
TriLM 1.1B. With 2, `read_safetensors` finds all 168, with 968,884,224 weights:

```python
>>> trilm = Weights(plus=288_905_845, zeros=391_312_498, minus=288_665_881)
>>> trilm.count
968884224
>>> [f"{part / trilm.count:.1%}" for part in (trilm.zeros, trilm.plus, trilm.minus)]
['40.4%', '29.8%', '29.8%']
>>> f"{float(scales(540_221).energy(**fp16) / trilm.operations.energy(**int8)):.1%}"
'6.7%'

```

- Some matrices are split between their rows, so each row has one scale, and the others
  across each row, so each row has one for each part: 540,221 scaled sums for an input.
  Rows of nothing but zeros need none, and where two parts ended with the same scale, a
  row needs one: Morrigan counts the fewest the values need. Priced as before, they add
  6.7% to the arithmetic of the weights.
- Zeros range from 24% to 97% by matrix. In the first layer, the matrices of queries and
  keys are 97% zeros: only 287 and 286 of their 1792 rows hold a weight other than zero.

## What Morrigan promises, and what it does not

- Every count is exact: whole numbers for bits and operations, Fractions for energy.
  Floats are read at their exact value and never rounded. A Decimal can be written
  short and still take billions of digits, as `1E+999999999`: one whose value takes
  more than 100,000 digits, its own and its exponent's, is refused with
  `InvalidNumberError` rather than built.
- A weight that is not exactly -1, 0 or 1 is refused with `NotTernaryError`, never
  rounded to the nearest one.
- A matrix of floats counts as ternary weights only when you ask, and only if every
  value is zero or plus or minus one of at most `float_scales` scales; any other matrix
  is left out, not rounded.
- A damaged or malformed model file is refused with `InvalidFileError`, and a packed
  weight of 2 with `NotTernaryError`. A file that ends or changes while it is read is
  refused with `InvalidFileError` too, so nothing is counted from it. A change is any the
  system notes for the file: a write, but also new permissions, or the file replaced or
  removed at its path, even when the bytes read were one whole version. It is seen by the
  file's size and the times the system keeps for it, so a write that keeps the size, in
  the same tick of a coarse clock as the change before it, can go unseen.
- It counts; it does not measure. Speed and energy on a real machine depend on the
  hardware, the kernels, the caches and how inputs are batched, which Morrigan does not
  model. Reading weights from memory is counted as one read of every weight, at a cost a
  bit that you give.
- Operations are counted the simple way: every output starts from zero and each weight
  adds its share; with `Tensor.scale_operations`, so does each scaled sum. Kernels
  that look sums up in tables are counted by `Tensor.lut_operations` with the fewest
  additions that build the tables, which real kernels can exceed, and a lookup costs
  what you give for it.

## Why base 3 never fits bits exactly

No power of 2 equals a power of 3: 2, 4, 8, 16, … and 3, 9, 27, 81, … never meet, because
one is always even and the other always odd. So log2(3) is not a fraction, its digits
never end or repeat in any base, and no way of packing ternary weights into bits
wastes nothing. Packing more weights together only comes closer: five in 8 bits is 1.6
bits a weight, 41 in 65 bits about 1.5854.

## Why the name Morrigan?

The Morrígan is a goddess of Irish mythology, of war, fate and prophecy, who often appears
as a crow. She is frequently three sisters in one, named in different sources Badb, Macha
and Nemain, or Anand. A ternary weight is three values in one, and the networks built from
such weights make predictions; Morrigan counts what each of those predictions costs. The
name is also a small personal tribute to her.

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
