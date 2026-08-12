# Low-level tests

This directory contains opt-in tests below the complete-network level:

- `operators/operators_main.cpp` drives the independently implemented neural
  network operators through Verilator and compares their integer behavior.
- `systolic_array/systolic_array_main.cpp` drives the tiled systolic-array TPU
  top, covering independent tiles, joined arrays, runtime matrix dimensions,
  signed matrix multiplication, backpressure, invalid configuration, and
  reset behavior.
- `compiler/compiler_test.py` covers all 15 schema-v1 opcodes, neutral-IR
  lowering, zero-sized parameter banks, contiguous offsets, and malformed
  configuration/manifest rejection.

Run the operator test with:

```bash
make -C tests/unit run BACKEND=verilog
make -C tests/unit operators BACKEND=spinal TOOL=sbt
make -C tests/unit systolic-array BACKEND=chisel TOOL=mill
```

The repository's default `make` and `make run` continue to execute LeNet5;
they do not invoke this directory. `MODEL=...` selects another network.
