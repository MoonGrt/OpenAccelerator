# Reusable component library

OpenAccel provides matching, backend-native components in SystemVerilog,
Chisel, and SpinalHDL. The files use the same UpperCamelCase names and the
same fixed-point rules, but no backend imports another backend's source or
generated RTL.

## Component index

| Family | Components | Purpose |
| --- | --- | --- |
| Arithmetic | `Mac`, `DotProduct`, `Int4DotProduct`, `MixedPrecisionDotProduct`, `Sparse2of4DotProduct`, `Requantize`, `PerChannelRequantize` | Signed multiply-accumulate, mixed-precision and structured-sparse vector dot products, scalar/per-channel rounding and saturation |
| Activation | `Activation`, `ActivationLut` | ReLU family plus canonical Q4 GELU/SiLU and Q0.7 sigmoid/tanh lookup tables |
| CNN | `ConvolutionEngine`, `DepthwiseChannelEngine`, `PoolingEngine`, `Conv2D`, `DepthwiseConv2D`, `PointwiseConv2D`, `FullyConnected`, `GlobalAveragePool` | Static-shape standard/group/depthwise/pointwise convolution, channel-parallel depthwise dots, dense layers and pooling |
| Normalization | `LayerNorm`, `AffineLayerNorm`, `RMSNorm`, `BatchNorm`, `Softmax`, `MaskedSoftmax` | Integer normalization, inference BatchNorm affine and row Softmax |
| Transformer | `RotaryNode`, `RotaryPositionEmbedding`, `EmbeddingNode`, `EmbeddingLookup`, `GatherNode` | RoPE arithmetic plus checked token-embedding and arbitrary-axis Gather cores |
| Reduction | `ReduceEngine`, `ArgMax` | Sum, mean, maximum and lowest-index-wins classification |
| Tensor | `ElementwiseEngine`, `BroadcastAddressGenerator`, `Concat`, `Flatten`, `Pad2D`, `Slice`, `Split`, `Permute`, `ResizeNearest2D`, `LayoutConvert` | Saturating arithmetic, NumPy-compatible broadcast addressing and static row-major tensor transforms |
| Storage | `TensorBuffer`, `ReferenceCountBuffer`, `KvTensorBuffer`, `TensorWindowBuffer`, `ParameterStore` | Transaction-tagged activation/KV storage, convolution windows, per-ID parameter loading and explicit multi-port reads |
| Stream | `SkidBuffer`, `StreamFIFO`, `StreamFork`, `StreamArbiter`, `RoundRobinArbiter` | Backpressure-safe buffering, broadcast, fixed-priority and fair rotating arbitration |
| Matrix | `SystolicPe`, `SystolicArray`, `MatMulEngine`, `TiledSystolicArray` | Output-stationary matrix multiplication and joinable physical tile grids |

The configuration-driven accelerator uses `DATA_WIDTH=8` and
`ACC_WIDTH=32`. Arithmetic, convolution, pooling, reduction and buffer cores
accept generation-time data widths from 4 to 16 bits and accumulator widths
from 16 to 64 bits where an accumulator is present. `ActivationLut` and
`Softmax` and `MaskedSoftmax` intentionally require int8 because their Q-format ROM contents are
part of the network ABI.

## Interface layers

Compute engines use a tensor-memory protocol:

- `start` is accepted while idle; `busy` remains asserted through execution;
- `input_address` and parameter addresses select one synchronous scheduling
  position, with data returned through the matching data input;
- `write_valid`, `write_address`, and `write_data` publish completed tensor
  elements; `done` pulses after the final element;
- dimensions, stride, padding, dilation and grouping are generation-time
  constants, so no dynamic divider is required for shape configuration.

Stream-facing components use ready/valid. A transfer occurs only on
`valid && ready`; payload remains stable during output backpressure. Buffered
tensor transforms accept one complete row-major tensor, retain it locally,
then emit the transformed tensor. Reset abandons the current transaction.

## Numeric rules

- `DotProduct` sign-extends every product and wraps at `ACC_WIDTH`.
- `Int4DotProduct` multiplies signed `DATA_WIDTH` activations by packed signed
  int4 weights. Element zero occupies the least-significant nibble; each
  nibble is independently sign-extended from `[-8, 7]`, and accumulation wraps
  at `ACC_WIDTH` exactly like `DotProduct`.
- `MixedPrecisionDotProduct` selects dense `DATA_WIDTH` weights or packed int4
  weights at runtime. Both modes use the same activations and bias, and both
  wrap at `ACC_WIDTH`; this provides a bit-exact dense fallback without changing
  the component instance.
- `Sparse2of4DotProduct` selects a dense four-element dot product or a structured
  2:4 encoding with two weights and two two-bit indices. Sparse indices must be
  strictly increasing. An invalid sparse pattern deasserts `pattern_valid` and
  returns the bias without a partial accumulation; dense mode always accepts
  and ignores the sparse metadata.
- `PerChannelRequantize` multiplies an accumulator by the selected signed
  int32 channel multiplier, rounds a power-of-two right shift to nearest with
  ties away from zero, and saturates to signed `DATA_WIDTH`.
- `ActivationLut` mode 0/1/2/3 selects GELU, sigmoid, tanh, or SiLU.
- `BatchNorm` computes `round_away((x * multiplier + bias) / 2^shift)` and
  saturates to `DATA_WIDTH`.
- `AffineLayerNorm` uses Q6 gamma and Q4 beta after integer LayerNorm.
- `RMSNorm` computes `x / max(1, floor(sqrt(mean(x*x))))`, applies a
  per-element Q6 gamma with nearest-away rounding, and saturates the result.
  Input samples and gamma values are captured by the same ready/valid transfer,
  so the output remains stable during backpressure.
- `Softmax` subtracts the row maximum, reads a Q0.15 exponential ROM, and
  emits Q0.7 probabilities clamped to 127.
- `MaskedSoftmax` uses the same numeric rule but excludes mask-zero elements
  from both maximum and denominator. Excluded elements, including every
  element of an all-masked row, produce zero.
- `RotaryNode` applies RoPE to adjacent even/odd features. Input/output data is
  signed int8 Q4 in network builds; cosine and sine are signed Q1.14. Each
  product sum is rounded to nearest with ties away from zero and saturated to
  int8. `RotaryPositionEmbedding` adds a one-entry elastic ready/valid wrapper.
- `EmbeddingLookup` loads a row-major signed table, rejects lookup traffic until
  loading completes, reports out-of-range tokens, and serializes one embedding
  while preserving output state during backpressure.
- `ElementwiseEngine` saturates Add/Maximum/Minimum and applies explicit
  nearest-away requantization to Multiply.
- `BroadcastAddressGenerator` right-aligns two rank-1..4 input shapes with the
  output shape. Every size-one input axis selects coordinate zero; other axes
  reuse the corresponding output coordinate. It emits independent row-major
  source offsets, so either operand may broadcast without copying a tensor.
- `Permute` covers static Transpose: swapping any two axes is represented by a
  generation-time rank-1..4 permutation and produces row-major output order.
- `Split` routes a row-major input tensor to two to four independent ready/valid
  outputs along a generation-time axis. Split sizes must be positive and sum to
  the axis dimension. Only the selected output controls input backpressure;
  each output preserves the row-major order of its own tensor partition. A
  schema-level multi-output Split is lowered to disjoint `Slice` IR nodes; use
  the standalone stream component when the physical outputs must remain
  independent.
- `DepthwiseChannelEngine` computes one independent signed depthwise dot
  product per physical channel lane. `laneMask` disables unused lanes in the
  final channel group, and a one-entry elastic output register supports
  consume-and-replace without losing backpressure stability.
- `ArgMax` updates only on a strictly greater value, so ties select the lowest
  input index.
- `StreamFIFO` has generation-time depth and data width. It accepts a push and
  pop in the same cycle without changing occupancy.
- `RoundRobinArbiter` searches cyclically from its registered priority and
  advances priority only after `output_valid && output_ready`; reset restores
  port zero. A stalled transfer therefore keeps both index and data stable.
- `ReferenceCountBuffer` publishes a completed tensor transaction to every
  configured consumer. Each consumer owns an independent valid reference and
  release input; storage becomes writable again only after all references have
  been released. Reset abandons partial writes and published references.
- `TensorBuffer` maps logical addresses across a power-of-two bank count and
  accepts one write per bank per cycle. Same-bank requests use deterministic
  lowest-port priority; duplicate-address overwrites do not complete a tensor
  twice. A transaction becomes readable only after every logical address has
  been written. Clear begins a new transaction without physically erasing the
  storage arrays.
- `KvTensorBuffer` stores paired K/V elements and publishes only complete
  tokens. Independent read responses are elastic; clear resets logical length
  without physically erasing the arrays.
- `MatMulEngine` accepts `NETWORK_WEIGHT_WIDTH=8` (default) or `4`. Width four
  stores and transports B as signed nibbles all the way through the native
  systolic array; it does not expand a second int8 weight matrix. The external
  B stream width and build-cache key both follow the selected width.

Detailed legacy operator arithmetic remains in
[OPERATOR_INTERFACE.md](OPERATOR_INTERFACE.md); network parameter and stream
contracts are documented in [RUNTIME.md](RUNTIME.md).
Embedding and KV-buffer details are documented in
[EMBEDDING_KV_INTERFACE.md](EMBEDDING_KV_INTERFACE.md).

## Build and verify

Generate and strictly lint one component with small demonstration parameters:

```bash
make component COMPONENT=ConvolutionEngine BACKEND=verilog
make component COMPONENT=Softmax BACKEND=chisel TOOL=mill
make component COMPONENT=MaskedSoftmax BACKEND=spinal TOOL=sbt
make component COMPONENT=RotaryPositionEmbedding BACKEND=chisel TOOL=mill
make component COMPONENT=ParameterStore BACKEND=spinal TOOL=sbt
make component COMPONENT=DotProduct BACKEND=verilog \
  COMPONENT_DATA_WIDTH=16 COMPONENT_ACC_WIDTH=64
make component COMPONENT=Int4DotProduct BACKEND=chisel TOOL=mill
make component COMPONENT=MixedPrecisionDotProduct BACKEND=spinal TOOL=mill
make component COMPONENT=Sparse2of4DotProduct BACKEND=verilog
make component COMPONENT=BroadcastAddressGenerator BACKEND=chisel TOOL=mill
make component COMPONENT=Split BACKEND=spinal TOOL=mill
make component COMPONENT=PerChannelRequantize BACKEND=spinal TOOL=mill
```

Run all public component elaboration/lint checks plus the bit-exact operator,
matrix-engine, and tiled-array regressions:

```bash
make components BACKEND=verilog
make components-all TOOL=mill
```

The no-training component-network fixture also executes the newly added
schema-v2 operators through the real generated RTL and host runtime. Its
TextEncoder graph covers Embedding, RoPE, masked attention, residual addition,
reduction and classification in one end-to-end transaction. The per-channel
fixture additionally verifies channel-axis address selection,
signed multipliers, independent shifts, and exact logits through generic,
structural, and shared mappings. Run them with:

```bash
make -C tests/unit component-network BACKEND=verilog
make -C tests/unit component-network BACKEND=chisel TOOL=mill
make -C tests/unit component-network BACKEND=spinal TOOL=sbt
```

Generated examples are written below `hw/build/rtl/<backend>/component/` and
are build artifacts, not cross-backend implementation dependencies.

The cross-backend regression is organized into five family tops:
`PrimitiveTestTop`, `CnnTestTop`, `NormalizationTestTop`, `TensorTestTop`, and
`MemoryStreamTestTop`. `OperatorTestTop` is only a compatibility aggregate
that wires these family tops to the shared C++ driver; it contains no operator
algorithm of its own.

## Minimal SystemVerilog example

```systemverilog
DotProduct #(
  .DATA_WIDTH(8), .ACC_WIDTH(32), .ELEMENTS(4)
) dot_product (
  .lhs(lhs), .rhs(rhs), .bias(bias), .result(result)
);
```

Chisel and SpinalHDL expose the same constructor parameters through their
native `DotProduct` classes.

For compact weights, replace the instance with `Int4DotProduct`; its `weights`
port packs `ELEMENTS` signed nibbles from least-significant to most-significant.
Use `MixedPrecisionDotProduct` when one generated core must accept either dense
or compact weights, or `Sparse2of4DotProduct` when every group of four weights
has exactly two canonical nonzero positions.
