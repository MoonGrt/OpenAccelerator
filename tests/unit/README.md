# Low-level tests

This directory contains opt-in tests below the complete-network level:

- `operators/operators_main.cpp` drives the independently implemented neural
  network operators through Verilator and compares their integer behavior.
- `systolic_array/systolic_array_main.cpp` drives the tiled systolic-array TPU
  top, covering independent tiles, joined arrays, runtime matrix dimensions,
  signed matrix multiplication, backpressure, invalid configuration, and
  reset behavior.
- `compiler/compiler_test.py` covers schema-v2 DAG operators, tensor lifetime
  reuse, dense parameter IDs, malformed graph/manifest rejection, and the
  external schema-v1 compatibility parser.
- `matmul_engine/matmul_engine_main.cpp` directly drives each backend's native
  blocked matrix engine, including non-square edges, simultaneous A/B loading,
  invalid configuration, signed limits, output backpressure, and a measured
  16×16×16 blocked run below the 4096-cycle scalar baseline.
- `transformer_ops/transformer_ops_test.py` fixes Softmax, affine LayerNorm,
  nearest-away rounding and matrix arithmetic boundary behavior.
- `dag_runtime/` runs a small branch graph through the actual RTL runtime to
  cover activation-arena reuse, arbitrary-axis Concat and transposed MatMul.

Run the operator test with:

```bash
make -C tests/unit run BACKEND=verilog
make -C tests/unit operators BACKEND=spinal TOOL=sbt
make -C tests/unit matmul-engine BACKEND=chisel TOOL=mill
make -C tests/unit dag-runtime BACKEND=verilog
make -C tests/unit systolic-array BACKEND=chisel TOOL=mill
```

The repository's default `make` and `make run` continue to execute LeNet5;
they do not invoke this directory. `MODEL=...` selects another network.
