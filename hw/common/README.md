# Common hardware tests

This directory contains backend-neutral C++ testbenches for hardware
components. Each Verilog, Chisel, and SpinalHDL backend compiles the same
driver against its independently implemented RTL.

- `tests/operators/operators_main.cpp` checks neural-network operators.
- `tests/matmul_engine/matmul_engine_main.cpp` checks the blocked matrix engine.
- `tests/systolic_array/systolic_array_main.cpp` checks independent and joined
  systolic-array tiles.
- `tests/operators.cpp` is the original minimal C++ arithmetic smoke test.

The Makefile is independent from the repository's default network regression:

```bash
make -C hw/common run
make -C hw/common operators BACKEND=verilog
make -C hw/common matmul-engine BACKEND=chisel TOOL=mill
make -C hw/common systolic-array BACKEND=spinal TOOL=sbt
make -C hw/common components BACKEND=verilog
```

The array test defaults to a 2×2 tile grid with 4×4 PEs per tile. Override it
with `ARRAY_TILE_M`, `ARRAY_TILE_N`, `ARRAY_GRID_M`, `ARRAY_GRID_N`, and
`ARRAY_MAX_K`. These component parameters are intentionally not part of the
top-level Kconfig.
