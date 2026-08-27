# Reusable component library

OpenAccel provides matching, backend-native components in SystemVerilog,
Chisel, and SpinalHDL. The files use the same UpperCamelCase names and the
same fixed-point rules, but no backend imports another backend's source or
generated RTL.

## Component index

| Family | Components | Purpose |
| --- | --- | --- |
| Arithmetic | `Mac`, `DotProduct`, `Requantize` | Signed multiply-accumulate, vector dot product, rounding and saturation |
| Activation | `Activation`, `ActivationLut` | ReLU family plus canonical Q4 GELU/SiLU and Q0.7 sigmoid/tanh lookup tables |
| CNN | `ConvolutionEngine`, `PoolingEngine`, `Conv2D`, `DepthwiseConv2D`, `PointwiseConv2D`, `FullyConnected`, `GlobalAveragePool` | Static-shape standard/group/depthwise/pointwise convolution, dense layers and pooling |
| Normalization | `LayerNorm`, `AffineLayerNorm`, `BatchNorm`, `Softmax` | Integer normalization, inference BatchNorm affine and row Softmax |
| Reduction | `ReduceEngine`, `ArgMax` | Sum, mean, maximum and lowest-index-wins classification |
| Tensor | `ElementwiseEngine`, `Concat`, `Flatten`, `Pad2D`, `Slice`, `Permute`, `ResizeNearest2D`, `LayoutConvert` | Saturating arithmetic and static row-major tensor transforms |
| Storage | `TensorBuffer`, `TensorWindowBuffer`, `ParameterStore` | Transaction-tagged activation storage, convolution windows and per-ID parameter loading |
| Stream | `SkidBuffer`, `StreamFIFO`, `StreamFork`, `StreamArbiter` | Backpressure-safe buffering, broadcast and lowest-port-priority arbitration |
| Matrix | `SystolicPe`, `SystolicArray`, `MatMulEngine`, `TiledSystolicArray` | Output-stationary matrix multiplication and joinable physical tile grids |

The configuration-driven accelerator uses `DATA_WIDTH=8` and
`ACC_WIDTH=32`. Arithmetic, convolution, pooling, reduction and buffer cores
accept generation-time data widths from 4 to 16 bits and accumulator widths
from 16 to 64 bits where an accumulator is present. `ActivationLut` and
`Softmax` intentionally require int8 because their Q-format ROM contents are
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
- `ActivationLut` mode 0/1/2/3 selects GELU, sigmoid, tanh, or SiLU.
- `BatchNorm` computes `round_away((x * multiplier + bias) / 2^shift)` and
  saturates to `DATA_WIDTH`.
- `AffineLayerNorm` uses Q6 gamma and Q4 beta after integer LayerNorm.
- `Softmax` subtracts the row maximum, reads a Q0.15 exponential ROM, and
  emits Q0.7 probabilities clamped to 127.
- `ElementwiseEngine` saturates Add/Maximum/Minimum and applies explicit
  nearest-away requantization to Multiply.
- `ArgMax` updates only on a strictly greater value, so ties select the lowest
  input index.

Detailed legacy operator arithmetic remains in
[OPERATOR_INTERFACE.md](OPERATOR_INTERFACE.md); network parameter and stream
contracts are documented in [RUNTIME.md](RUNTIME.md).

## Build and verify

Generate and strictly lint one component with small demonstration parameters:

```bash
make component COMPONENT=ConvolutionEngine BACKEND=verilog
make component COMPONENT=Softmax BACKEND=chisel TOOL=mill
make component COMPONENT=ParameterStore BACKEND=spinal TOOL=sbt
make component COMPONENT=DotProduct BACKEND=verilog \
  COMPONENT_DATA_WIDTH=16 COMPONENT_ACC_WIDTH=64
```

Run all public component elaboration/lint checks plus the bit-exact operator,
matrix-engine, and tiled-array regressions:

```bash
make components BACKEND=verilog
make components-all TOOL=mill
```

The no-training component-network fixture also executes the newly added
schema-v2 operators through the real generated RTL and host runtime:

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
