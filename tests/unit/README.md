# Compiler and software-runtime tests

This directory contains opt-in tests for the network compiler and software
runtime:

- `compiler/compiler_test.py` covers schema-v2 DAG operators, tensor lifetime
  reuse, dense parameter IDs, malformed graph/manifest rejection, and the
  external schema-v1 compatibility parser.
- `transformer_ops/transformer_ops_test.py` fixes Softmax, affine LayerNorm,
  nearest-away rounding and matrix arithmetic boundary behavior.
- `dag_runtime/` runs a small branch graph through the actual RTL runtime to
  cover activation-arena reuse, arbitrary-axis Concat and transposed MatMul.

Run these tests with:

```bash
make -C tests/unit run BACKEND=verilog
make -C tests/unit compiler
make -C tests/unit transformer-ops
make -C tests/unit dag-runtime BACKEND=verilog
```

Hardware component testbenches live under `hw/common/tests` and are run
through the independent `hw/common/Makefile`.

The repository's default `make` and `make run` continue to execute LeNet5;
they do not invoke this directory. `MODEL=...` selects another network.
