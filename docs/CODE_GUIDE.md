# Code guide

This guide explains where behavior lives and how to extend OpenAccel without
coupling the three HDL backends. Generated files under `hw/build` and
`sw/build` are build artifacts; edit the sources listed below instead.

## From model to simulation

```text
tests/<family>/<model>/network.json
              |
              v
sw/runtime/config.py  -- schema and manifest validation
sw/runtime/ir.py      -- topology, shapes, tensor lifetime and addresses
              |
              +--> CNN structure metadata
              `--> neutral network_ir.json
                         |
          +--------------+---------------+
          |              |               |
   SystemVerilog       Chisel        SpinalHDL
          |              |               |
          +--------------+---------------+
                         |
                 Verilator static library
                         |
                    sw/launch.cpp
```

`network.json` describes the trained graph. `network_ir.json` is a validated,
lower-level build contract: it contains numeric opcodes, row-major strides,
activation-arena offsets and parameter-memory offsets. The JSON is read only
during RTL generation. Generated hardware contains constant descriptor tables,
not a JSON parser.

## Source map

| Responsibility | Main source |
| --- | --- |
| Schema validation and neutral IR | `sw/runtime/config.py`, `sw/runtime/ir.py` |
| Opcode registry | `sw/runtime/opcodes.json` |
| Opcode loader/generated definitions | `sw/runtime/opcodes.py`, each backend's `accel/NetworkOpcode.*`, and `OpenAccelOpcodePkg.sv` |
| Runtime C API and stream driving | `sw/runtime/runtime.cpp`, `sw/include/openaccel/runtime.h` |
| CLI and result-file format | `sw/launch.cpp` |
| Model export and bit-exact golden | `sw/framework/` |
| SystemVerilog network tops | `hw/verilog/src/main/systemverilog/accel/` |
| Chisel network top and IR parser | `hw/chisel/src/main/scala/accel/` |
| SpinalHDL network top and IR parser | `hw/spinal/src/main/scala/accel/` |
| Reusable arithmetic and arrays | each backend's `compute/` tree |
| Reusable operators | each backend's `operators/` tree |
| Buffers and stream control | each backend's `memory/` tree |
| Shared component testbenches | `hw/common/tests/` |
| Compiler/runtime fixtures | `tests/unit/` |

The Chisel and SpinalHDL `NetworkIr.scala` files intentionally contain the same
parser structure. Each is backend-local so either backend can build without
reading another backend's source tree.

## Generated network controller

`OpenAccelNetwork` has four visible phases:

1. Load parameter tensors using independent counters selected by `param_id`.
2. Accept one complete input tensor into the compiler-allocated activation
   arena.
3. Execute nodes in topological order using addresses frozen in the IR.
4. Stream every int32 score, then stream the lowest-index argmax class.

Within the Scala implementations, `outputIndex` selects the destination tensor
element and `innerIndex` walks a convolution tap, matrix K dimension, pooling
window, reduction axis or normalization row. Comments are placed at those
algorithmic boundaries instead of repeating individual assignments.

## Backend independence

Each HDL backend must implement an operator in its own source language. It may
share the schema, neutral IR, interface documentation and test vectors, but it
must not read or package another backend's source or generated RTL. The
isolation regression checks this rule.

Matching names express matching contracts, not shared implementations:

```text
hw/verilog/src/main/systemverilog/operators/tensor/Concat.sv
hw/chisel/src/main/scala/operators/tensor/Concat.scala
hw/spinal/src/main/scala/operators/tensor/Concat.scala
```

## Adding an operator

Add a new operator in this order:

1. Define its integer arithmetic, tensor layout and ready/valid behavior in
   `docs/OPERATOR_INTERFACE.md`.
2. Add one stable opcode in `sw/runtime/opcodes.json`, then run
   `python3 scripts/generate_opcodes.py`. Never renumber an existing opcode or
   edit a generated backend definition by hand.
3. Extend schema validation, shape inference and IR serialization.
4. Implement the component independently in all three backend source trees.
5. Connect it to the CNN mapper or DAG controller as appropriate.
6. Add bit-exact golden vectors and backpressure/reset tests under
   `hw/common/tests` or `tests/unit`.
7. Run formatting, lint, component tests and at least one generated-network
   regression.

## Naming and comments

- Files, public modules and Scala classes use `UpperCamelCase`.
- Scala signals and C/C++ variables use descriptive `lowerCamelCase`; RTL ports
  retain the documented `snake_case` ABI.
- Use `valid`/`ready` only for handshake signals. A transfer occurs on
  `valid && ready`.
- Use `*Index` for tensor positions, `*Count` for accepted item counts and
  `*Address`/`*Base` for memory locations.
- Explain protocols, fixed-point rules, state transitions and non-obvious
  address calculations. Avoid comments that only restate the next assignment.
- Keep lint suppressions local and explain why the suppressed condition is
  safe.

## Local quality checks

```bash
make format-check
make lint BACKEND=verilog
make components BACKEND=verilog
make unit
make run MODEL=LeNet5 BACKEND=verilog WAVE=n
```

Use `make components-all` and `make networks-all` before changes that affect a
public contract across all three backends.
