# Transformer examples and implementation

## Network

`tests/transformer/TinyTransformer/network.json` is the schema-v2 source of truth for a
batch-one MNIST Encoder:

```text
28x28x1 --Conv 7x7/7--> 16 tokens x 16 channels
  + learned position[16,16]
  -> affine LayerNorm -> Q/K/V Linear
  -> reshape/permute -> two-head QK^T -> Softmax -> probability x V
  -> merge heads -> output Linear -> saturated residual Add
  -> affine LayerNorm -> Linear 16x32 -> GELU -> Linear 32x16
  -> saturated residual Add -> token mean -> Linear 16x10 logits
```

There is no dedicated, dimension-specific Transformer top. The compiler lowers
the graph to IR v2 descriptors and the generic `OpenAccelNetwork` scheduler
executes the same DAG on every backend.

## Example portfolio

| Model | Dataset | Encoder | Purpose |
| --- | --- | --- | --- |
| TinyTransformer | MNIST | 16-wide, two heads, FFN 32 | Baseline complete Encoder |
| AttentionOnly | MNIST | 8-wide, one head, no FFN | Isolated attention datapath |
| MicroTransformer | MNIST | 8-wide, one head, FFN 16 | Narrow complete Encoder |
| HybridTransformer | CIFAR-10 | Conv stem, 16-wide, two heads | RGB CNN/Transformer composition |

The two narrow MNIST examples use a flattened token readout so spatial patch
information is retained despite the 8-element token width. TinyTransformer and
HybridTransformer use token-mean classification.

## Fixed-point rules

- Input pixels are non-negative signed int8 Q7. Internal activations and
  learned position values are signed int8 Q4.
- Weights use per-tensor symmetric int8 power-of-two scaling. Bias values are
  signed int32 in the corresponding accumulator domain.
- LayerNorm first computes an integer Q4 normalized value. Affine gamma is Q6,
  beta is Q4, and the output uses nearest-away rounding and int8 saturation.
- Attention scores approximate `1/sqrt(8)` with a compile-time multiplier and
  right shift, then return to Q4.
- Row Softmax subtracts the maximum and indexes the canonical 256-entry
  `round(exp(-d/16) * 32767)` LUT. Probabilities are unsigned Q0.7 in 0..127.
- Probability×V divides by 128 with nearest-away rounding. Residual Add
  saturates both positive and negative overflow. Final logits remain int32.

## Matrix engine

Each HDL backend owns its own `MatMulEngine` and `SystolicArray`. The array is
output-stationary and has `EXPORT_BOUNDARY=false`; it accepts compact runtime
M×K and K×N streams and emits row-major signed int32 results with output
backpressure. The network scheduler tiles matrices larger than the generated
`NETWORK_ARRAY_M`, `NETWORK_ARRAY_N`, and `NETWORK_ARRAY_MAX_K` limits. K blocks
are accumulated before bias and requantization are applied.

The default 4×4×K32 engine executes a blocked 16×16×16 multiplication in 1840
measured RTL cycles, including configuration, loading, fill/drain, output and
deliberate output stalls. This is below the 4096-cycle scalar-MAC baseline.

## Build and verification

```bash
make run MODEL=TinyTransformer BACKEND=verilog WAVE=n
make run MODEL=TinyTransformer BACKEND=chisel TOOL=mill WAVE=n
make run MODEL=TinyTransformer BACKEND=spinal TOOL=sbt WAVE=n
make run MODEL=AttentionOnly BACKEND=verilog WAVE=n
make run MODEL=MicroTransformer BACKEND=chisel TOOL=mill WAVE=n
make run MODEL=HybridTransformer BACKEND=spinal TOOL=mill WAVE=n

make run MODEL=TinyTransformer BACKEND=verilog \
  NETWORK_ARRAY_M=2 NETWORK_ARRAY_N=3 NETWORK_ARRAY_MAX_K=16 WAVE=n

make -C tests/unit matmul-engine BACKEND=verilog
make -C tests/unit transformer-ops
make -C tests/unit compiler
```

Each complete-network regression compares ten int32 logits and the final class
for ten deterministic class-balanced samples against the bit-exact software
model. Full-dataset accuracy and the parameter/network SHA values are recorded
in each model's committed manifest.
