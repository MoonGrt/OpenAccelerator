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

The public module names are `Mac`, `DotProduct`, `Int4DotProduct`,
`MixedPrecisionDotProduct`, `Sparse2of4DotProduct`, `Requantize`,
`PerChannelRequantize`, and the other UpperCamelCase names listed in
[COMPONENTS.md](COMPONENTS.md). Historical `NN*` names below describe the
arithmetic contract rather than additional modules.

### `NNMac`

`result = acc + lhs * rhs`, where `lhs` and `rhs` are `int8` and `acc` and
`result` are `int32`.  The product is sign-extended before addition.

### `Int4DotProduct`

`Int4DotProduct` computes `bias + sum(lhs[i] * weight[i])`. Activations are
signed `DATA_WIDTH` values and weights are signed two's-complement int4 values
in `[-8, 7]`. The packed hardware weight port stores element zero in bits
`[3:0]`, element one in `[7:4]`, and so on. Every nibble is sign-extended before
multiplication; the result wraps to the low `ACC_WIDTH` bits and never saturates.

The core is combinational, so it has no ready/valid state or reset behavior.
The operator regression covers all 4096 possible int8×int4 scalar pairs plus
multi-element vectors and accumulator wraparound on all three HDL backends.

### `MixedPrecisionDotProduct`

This combinational core exposes both a dense signed `DATA_WIDTH` weight vector
and a packed signed int4 vector. `use_int4=0` selects the dense vector;
`use_int4=1` sign-extends every nibble and selects the compact vector. The two
paths share `lhs` and `bias`, evaluate every element, and wrap the accumulator
to `ACC_WIDTH`. Element zero occupies the least-significant field in both
weight ports.

### `Sparse2of4DotProduct`

This combinational core processes one four-element group. In dense mode it
computes all four products and ignores sparse metadata. In sparse mode,
`sparse_weights[0]` multiplies `lhs[sparse_indices[0]]` and weight one uses
index one. The encoding is canonical only when `index0 < index1`, covering the
six legal 2-of-4 patterns exactly once. Invalid sparse encodings set
`pattern_valid=0` and return `bias`; legal sparse and all dense transactions set
`pattern_valid=1`. Arithmetic is signed and wraps to `ACC_WIDTH`.

### Broadcast elementwise addressing

`tensor_add`, `tensor_mul`, `tensor_max`, and `tensor_min` use NumPy-style
trailing-axis broadcasting for static rank-1..4 shapes. Input ranks are padded
with leading dimensions of one. For every aligned axis, dimensions must be
equal or one operand must have size one. A size-one source axis always reads
coordinate zero; no expanded tensor is materialized. `BroadcastAddressGenerator`
produces independent row-major offsets for the two operands, while the existing
`TensorNode` performs the bit-exact arithmetic.

Static transpose does not require a separate arithmetic opcode. It is a
`permute` node whose `order` exchanges the requested axes; `Permute` implements
the same rank-1..4 row-major mapping as the software golden.

The standalone `Split` stream component accepts one row-major tensor and routes
each transferred element to one of two to four output streams. Generation-time
`AXIS_DIMENSION`, `INNER_SIZE`, and split sizes determine the selected output.
An input transfer occurs only when that selected output is ready; unselected
outputs remain invalid. Reset returns the input element counter to zero.

At network level, schema-v2 represents Split with `outputs`, `output_shapes`,
`attrs.axis`, and `attrs.split_sizes`. Validation requires two to four unique
outputs, positive sizes that exactly cover the selected axis, and unchanged
dtype/fractional bits. The compiler deterministically lowers this multi-output
node to one static `slice` IR node per partition. This keeps the execution IR's
single-output transaction contract while preserving explicit Split semantics in
`network.json`.

### `NNRequantize`

The input is signed `int32`; `shift` is in `0..63`.

- `round_nearest=0`: arithmetic right shift (round toward negative infinity).
- `round_nearest=1`: round the magnitude to nearest, with exact halves away
  from zero, then restore the sign.
- `unsigned_output=0`: saturate to signed int8 `[-128, 127]`.
- `unsigned_output=1`: saturate to unsigned uint8 `[0, 255]`.

The output is an eight-bit bit pattern.  Its signedness is selected by
`unsigned_output` at the consumer.

### `PerChannelRequantize`

This combinational component accepts a signed accumulator `value`, signed
int32 `multiplier`, and unsigned six-bit `shift`. It computes

```text
saturate_int8(round_nearest_away((value * multiplier) / 2^shift))
```

The product is evaluated in a signed width large enough for a 64-bit
accumulator and int32 multiplier. Exact halves round away from zero; the final
value saturates to `[-128, 127]`. A network selects the channel for row-major
output element `i` with
`channel = (i / inner_size) % channel_count`, where `inner_size` is the product
of dimensions following the configured channel axis.

Schema-v2 uses `requantize: {multipliers, shifts, axis, round}`. `multipliers`
references an int32-le parameter tensor of shape `[channel_count]`, `shifts`
references a uint8 tensor with the same shape, and `round` must be
`nearest_away`. Per-channel scaling is valid on convolution, Linear, MatMul,
and standalone Requantize nodes. The older scalar shift, constant
multiplier/right-shift, and divisor modes remain supported and are mutually
exclusive with per-channel mode.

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
SiLU. The 256-entry tables and nearest-away rounding are part of IR ABI v5;
GELU does not reuse the HardSwish formula.

`ActivationNode` is the network-mapping arithmetic boundary for ReLU, ReLU6,
LeakyReLU, HardSwish, GELU, Sigmoid, Tanh, and SiLU. The scheduler supplies the
resolved tensor element and activation parameter; the component owns rounding
and LUT selection. Structural mappings instantiate one stable node per graph
activation, while shared and generic mappings use one runtime-selected node.

## Pooling

`NNPool2x2` consumes four signed int8 values.  `mode=0` selects maximum;
`mode=1` selects arithmetic mean.  Average pooling sums in int32 and signed
division by four truncates toward zero.

`PoolingEngine` is the tensor-memory core for arbitrary generation-time
kernel, stride and symmetric padding. It supports max and signed
nearest-away average pooling, emits one row-major write per result, and
pulses `done` after the final write.

`PoolNode` is the network-mapping reduction datapath. The scheduler supplies
one signed int32 sample, the signed int64 partial accumulator, a `first` flag
and the window divisor. It returns both the next accumulator and the final
nearest-away average/max result. Structural mappings instantiate one named
`PoolNode` per pooling graph node; shared and generic mappings instantiate one
runtime-selected node.

`ReductionNode` applies the same accumulator contract to global average,
axis mean, sum and maximum reductions. Mean operations use signed
nearest-away division; sum and maximum return the unscaled accumulator.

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

`LinearNode` is the dense-layer arithmetic boundary used by network mapping.
For each reduction step it selects `bias` when `first=1`, otherwise the
existing signed int64 accumulator, then adds the signed int32 activation times
signed int32 weight. Address generation and final requantization belong to the
scheduler. CNN structural mappings instantiate one stable `LinearNode` per
Linear graph node; shared mappings instantiate one for the linear family.
SystemVerilog structural Linear nodes additionally use `MatMulEngine` for
blocked execution, while the Scala schedulers retain scalar traversal until
the Phase 4 matrix-engine migration.

`ConvolutionEngine` generalizes these cells to standard, grouped, depthwise
and pointwise convolution. Kernel size, stride, padding, dilation and groups
are generation-time parameters. Its read addresses select CHW activations,
OIHW weights and per-output-channel biases; padded taps drive address zero but
are masked from the accumulator. Results are written in CHW row-major order.

`DepthwiseChannelEngine(CHANNEL_LANES, KERNEL_TAPS)` is the parallel arithmetic
core for depthwise scheduling. Each lane receives its own packed taps, weights,
and int32 bias and computes

```text
output[lane] = bias[lane] + sum(input[lane][tap] * weight[lane][tap])
```

All active lanes are accepted and published in one ready/valid transaction.
Lane zero occupies the least-significant packed slice. `lane_mask=0` produces
zero for that tail lane. A full output stage deasserts `input_ready`; while
stalled, `output_valid` and every lane remain stable. Reset discards a pending
result. The standalone core is complete; network-level depthwise scheduling
will bind channel groups to it in the next mapping ABI update.

`ConvNode` is the mapping-level signed MAC step shared by standard, grouped,
depthwise, and pointwise convolution scheduling. It selects bias on the first
tap and masks padded taps with `sampleValid`. Structural mappings instantiate
one stable component per convolution graph node; shared mappings instantiate
one component for the convolution family.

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

`MaskedSoftmax(ELEMENTS)` captures one mask bit with each input sample. A set
mask includes the sample; a clear mask excludes it from the row maximum and
exponential sum and forces the corresponding output to zero. An all-masked row
emits exactly `ELEMENTS` zeros. Output data remains stable under backpressure.

`RMSNorm(ELEMENTS)` buffers one vector and the matching per-element Q6 gamma:

```text
mean_square = sum(x * x) / ELEMENTS
denom       = max(1, floor(sqrt(mean_square)))
normalized  = trunc_toward_zero(x * 16 / denom)
y           = saturate_int8(round_nearest_away(normalized * gamma / 64))
```

The sample and gamma share one input transfer. This makes the complete output
payload independent of input changes while `output_valid && !output_ready`.
Reset abandons the partially loaded or partially emitted vector.

`RotaryNode` is the combinational arithmetic core for one adjacent feature
pair. `RotaryPositionEmbedding` wraps it in a one-entry elastic stream stage:

```text
even' = saturate_int8(round_nearest_away((even*cos - odd*sin) / 2^14))
odd'  = saturate_int8(round_nearest_away((even*sin + odd*cos) / 2^14))
```

Cosine and sine are signed 16-bit Q1.14. A transfer captures the complete
even/odd pair and both coefficients; the registered pair remains stable while
`output_valid && !output_ready`. Reset discards a pending pair. The schema
`rope` operator applies the same pair rule across an even final tensor axis
and broadcasts a coefficient table over all leading dimensions.

`NormalizationNode` provides the mapping-level arithmetic boundary for these
families. It exposes LayerNorm/RMSNorm sum-of-squares accumulation, normalized
and affine output, plus BatchNorm's nearest-away shifted affine result. The network
scheduler retains tensor traversal, row state, integer square root, and the
zero-denominator guard.

`SoftmaxNode` is the mapping-level arithmetic boundary for row Softmax and
masked Softmax. During
the scheduler's three passes it updates the signed row maximum, accumulates the
selected Q0.15 exponential LUT values, and converts one LUT value to a clamped
Q0.7 probability. The scheduler retains row traversal and LUT addressing; the
component ignores disabled samples and returns zero when disabled or when the
accumulated sum is zero, so an all-masked or interrupted transaction cannot
cause division by zero.

## Tensor plumbing

- `StreamFIFO(DEPTH, DATA_WIDTH)` is a ready/valid FIFO with simultaneous
  push/pop support. `DEPTH` may be any positive generation-time value.
- `RoundRobinArbiter(DATA_WIDTH, INPUTS)` grants the first valid port found
  from a rotating priority pointer. The pointer changes only after an output
  handshake, so persistent requesters receive bounded, cyclic service. Reset
  restores port-zero priority; output data and selected index remain stable
  under backpressure when upstream obeys ready/valid.
- `ReferenceCountBuffer(ELEMENTS, CONSUMERS, DATA_WIDTH)` accepts explicitly
  addressed writes until one tensor transaction is complete, then raises one
  valid reference per consumer. Consumers read with independent addresses and
  release independently; the producer remains blocked until every reference
  has been released. Reset discards both partial writes and published data.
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
  the first index on ties. Generic and component-mapped network tops feed each
  accepted score into `ArgMax`, then expose its result through the class stream.
- `TensorNode` is the mapping-level bit-exact datapath for Add, Multiply,
  Maximum, Minimum, and explicit Requantize. Layout nodes use its identity
  fallback after the scheduler resolves their source address. Structural CNNs
  instantiate one stable node per tensor operation; shared/generic mappings
  instantiate one runtime-selected tensor datapath.
- `TensorBuffer(ELEMENTS, READ_PORTS, WRITE_PORTS, BANKS, DATA_WIDTH)` is
  transaction-tagged, bank-interleaved storage. Logical address `A` maps to
  bank `A % BANKS` and row `A / BANKS`; `BANKS` must be a positive power of
  two. Different banks accept writes in parallel. If multiple valid ports
  target one bank, the lowest port wins, losing ports observe `ready=0`, and
  `write_conflict` is asserted. Rewriting an address updates its value without
  advancing the unique-address completion count. `transaction_valid` rises
  only after every logical address has been written and remains high until
  `clear` or reset. Reads are asynchronous and must be consumed only when the
  transaction marker is valid. Internal assertions check range, availability,
  and one-accepted-write-per-bank invariants; the shared driver checks reset,
  repeated transactions, collisions, retry and parallel reads.
- `ParameterStore` keeps one implicit load counter per parameter ID,
  performs signed/unsigned byte extension while loading, and exposes a
  generation-time number of asynchronous read-address/data ports. Each port
  returns both the logical decoded value and the raw 32-bit storage word plus
  its two-bit encoding. The raw path lets a 2:4 consumer receive
  `{pattern, value1, value0}` once per four logical weights without first
  materializing the two zeros. A design
  with no parameter tensors reports `full=1` and never accepts parameter data.
  The SystemVerilog instance receives parameter bases, counts, byte widths,
  and signedness as module parameters; Chisel and SpinalHDL receive the same
  immutable tables through their constructors.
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
