# Neural-network operator contract

This document defines the bit-exact behavior shared by the independent
SystemVerilog, Chisel, and SpinalHDL operator implementations.  These blocks
do not define an external bus protocol and do not depend on the network or
standalone tiled-array top-level implementations.

## Numeric conventions

- `int8` values are signed two's-complement values in `[-128, 127]`.
- Accumulators and elementwise results are signed two's-complement `int32`.
- MAC overflow wraps to the low 32 bits.  It does not saturate.
- Combinational operators have no hidden state or latency.

## Primitive operators

The public module names are `Mac`, `DotProduct`, `Requantize`, and the other
UpperCamelCase names listed in [COMPONENTS.md](COMPONENTS.md). Historical `NN*`
names below describe the arithmetic contract rather than additional modules.

### `NNMac`

`result = acc + lhs * rhs`, where `lhs` and `rhs` are `int8` and `acc` and
`result` are `int32`.  The product is sign-extended before addition.

### `NNRequantize`

The input is signed `int32`; `shift` is in `0..63`.

- `round_nearest=0`: arithmetic right shift (round toward negative infinity).
- `round_nearest=1`: round the magnitude to nearest, with exact halves away
  from zero, then restore the sign.
- `unsigned_output=0`: saturate to signed int8 `[-128, 127]`.
- `unsigned_output=1`: saturate to unsigned uint8 `[0, 255]`.

The output is an eight-bit bit pattern.  Its signedness is selected by
`unsigned_output` at the consumer.

## Activation

`NNActivation` accepts and returns signed int8.  `mode` selects:

| mode | operation | parameter |
| ---: | --- | --- |
| 0 | Identity | ignored |
| 1 | ReLU | ignored |
| 2 | ReLU6 / clipped ReLU | positive quantized upper limit |
| 3 | LeakyReLU | unsigned Q0.7 negative slope |
| 4 | HardSwish | positive quantized value representing three |
| 5 | GELU approximation | positive quantized value representing two |

LeakyReLU uses an arithmetic right shift by seven.  ReLU6 is named after its
floating-point operation, but the caller supplies the integer value that
represents six for the selected tensor scale.

HardSwish computes `x * clamp(x + p, 0, 2*p) / (2*p)`, where `p` is the
quantized representation of three.  Signed division truncates toward zero;
`p=0` produces zero.  This definition makes the operation independent of a
hard-coded tensor scale.

Mode 5 is retained only for compatibility with the small legacy `Activation`
cell. New generated networks use `ActivationLut`: mode 0 is canonical Q4
GELU, mode 1 is Q0.7 Sigmoid, mode 2 is signed Q0.7 Tanh, and mode 3 is Q4
SiLU. The 256-entry tables and nearest-away rounding are part of IR ABI v4;
GELU does not reuse the HardSwish formula.

## Pooling

`NNPool2x2` consumes four signed int8 values.  `mode=0` selects maximum;
`mode=1` selects arithmetic mean.  Average pooling sums in int32 and signed
division by four truncates toward zero.

`PoolingEngine` is the tensor-memory core for arbitrary generation-time
kernel, stride and symmetric padding. It supports max and signed
nearest-away average pooling, emits one row-major write per result, and
pulses `done` after the final write.

## Elementwise

`NNElementwise` consumes two signed int8 values and returns signed int32:

| mode | operation |
| ---: | --- |
| 0 | Add |
| 1 | Multiply |
| 2 | Maximum |
| 3 | Minimum |

Keeping its output in int32 allows an explicit `NNRequantize` stage to define
the scale and saturation policy instead of hiding quantization in the
elementwise operator.

## Tensor-stream contract

Stateful operators added on top of these primitives use ready/valid transfer:
a value transfers only when `valid && ready` is true.  A producer must keep
`valid`, payload, and tensor-position metadata stable while stalled.  Tensor
elements are row-major; channel order is stated by each operator interface.

## Convolution and window generation

`NNTensorWindowBuffer` accepts one complete row-major single-channel image,
then emits all valid `KERNEL_SIZE x KERNEL_SIZE` windows in row-major window
order.  Window element zero occupies bits `[7:0]`; elements inside a window
are row-major.  The input image and all output windows are retained while the
downstream is stalled.

The three convolution cells all compute one signed int32 dot product plus a
signed int32 bias:

- `NNConv2D`: `IN_CHANNELS * KERNEL_SIZE * KERNEL_SIZE` taps.
- `NNDepthwiseConv2D`: one `KERNEL_SIZE * KERNEL_SIZE` channel kernel.
- `NNPointwiseConv2D`: one 1x1 dot product across `IN_CHANNELS`.
- `NNFullyConnected`: one dot product across `INPUTS` for an output neuron.

Packed activation and weight vectors place tap zero in bits `[7:0]`.  Each
MAC step wraps to signed int32, matching `NNMac`.

`ConvolutionEngine` generalizes these cells to standard, grouped, depthwise
and pointwise convolution. Kernel size, stride, padding, dilation and groups
are generation-time parameters. Its read addresses select CHW activations,
OIHW weights and per-output-channel biases; padded taps drive address zero but
are masked from the accumulator. Results are written in CHW row-major order.

## Pool and normalization streams

`NNGlobalAveragePool(ELEMENTS)` consumes exactly `ELEMENTS` signed int8
values and emits their signed arithmetic mean.  Division truncates toward
zero and the output remains stable under backpressure.

`LayerNorm(ELEMENTS, OUTPUT_SCALE)` buffers one vector. It computes:

```text
mean     = sum(x) / ELEMENTS
variance = sum((x - mean)^2) / ELEMENTS
denom    = max(1, floor(sqrt(variance)))
y        = saturate_int8((x - mean) * OUTPUT_SCALE / denom)
```

All divisions truncate toward zero.  This is an integer LayerNorm without
affine gamma/beta; a following multiply/add and `NNRequantize` can implement
the affine transform explicitly.

`AffineLayerNorm` applies Q6 gamma and Q4 beta. `BatchNorm` is inference-only
integer affine normalization using an int32 multiplier, int32 bias and an
explicit right shift. `Softmax` subtracts each row maximum, uses the canonical
Q0.15 exponential LUT and emits Q0.7 values in `[0, 127]`.

## Tensor plumbing

- `NNStreamFIFO(DEPTH)` is a signed int8 ready/valid FIFO.
- `NNConcat(A_ELEMENTS, B_ELEMENTS)` forwards one complete A tensor followed
  by one complete B tensor and then starts the next pair.
- `NNFlatten` is a shape-only ready/valid pass-through; row-major element
  order is unchanged.
- `NNLayoutConvert(CHANNELS, HEIGHT, WIDTH, CHW_TO_HWC)` buffers one tensor and
  converts between planar CHW and interleaved HWC order.  Its output is stable
  under backpressure.
- `Pad2D`, `Slice`, rank-1-to-4 `Permute`, and `ResizeNearest2D` buffer one
  complete static tensor and preserve output payload while stalled.
- `ElementwiseEngine` provides saturating Add/Maximum/Minimum and explicitly
  requantized Multiply. `ReduceEngine` provides sum/mean/max; `ArgMax` keeps
  the first index on ties.
- `TensorBuffer` is single-write/multi-read storage with a transaction-valid
  marker. `ParameterStore` keeps one implicit load counter per parameter ID.
- `SkidBuffer`, `StreamFork`, and `StreamArbiter` are backpressure-safe;
  arbitration is deterministic lowest-port-first.

## Regression top

`OperatorTestTop` is a verification-only aggregate and is not an accelerator
integration dependency. It wires the primitive, CNN, normalization, tensor,
and memory/stream family tops to the shared Verilator driver. The remaining
public components receive independent elaboration/lint plus component-network
coverage. Run one backend with `make operators BACKEND=<backend>`, one block
with `make component COMPONENT=<name>`, or all implementations with
`make components-all`.
