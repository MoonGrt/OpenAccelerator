# Compiler and software-runtime tests

This directory contains opt-in tests for the network compiler and software
runtime:

- `compiler/compiler_test.py` covers schema-v2 DAG operators, tensor lifetime
  reuse, dense parameter IDs, structural mappings, and malformed
  graph/manifest rejection.
- `transformer_ops/transformer_ops_test.py` fixes Softmax, affine LayerNorm,
  nearest-away rounding and matrix arithmetic boundary behavior.
- `dag_runtime/` runs a small branch graph through the actual RTL runtime to
  cover activation-arena reuse, arbitrary-axis Concat and transposed MatMul.
- `component_network/` runs current-opcode-ABI component fixtures through the
  actual RTL runtime. It covers padding, nearest resize, slicing, integer
  BatchNorm, Sigmoid/Tanh/SiLU, elementwise arithmetic, sum/max reductions,
  token Embedding, arbitrary-axis Gather, and a complete tiny masked-attention
  TextEncoder without requiring a trained model. `network_per_channel.json`
  covers signed per-channel multiplier/shift addressing through generic,
  structural, and shared network mappings.

Run these tests with:

```bash
make -C tests/unit run BACKEND=verilog
make -C tests/unit compiler
make -C tests/unit transformer-ops
make -C tests/unit dag-runtime BACKEND=verilog
make -C tests/unit component-network BACKEND=verilog
```

Hardware component testbenches live under `hw/common/tests` and are run
through the independent `hw/common/Makefile`.

The repository's default `make` and `make run` continue to execute LeNet5;
they do not invoke this directory. `MODEL=...` selects another network.
