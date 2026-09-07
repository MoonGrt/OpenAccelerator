# Configuration-driven runtime

The host runtime turns a committed network description into a native RTL
model for the selected backend, compiles that model with Verilator, and
exposes it through a backend-independent C API. It is a host simulation
runtime: it does not contain AXI, DMA, an operating-system driver, or FPGA
deployment support.

## Build flow

```text
PyTorch model --FX/ShapeProp--> network.json
                                  |
                         schema validation + IR
                                  |
                +-----------------+------------------+
                |                                    |
      CNN structural/shared graph         Transformer DAG executor
                |                                    |
             SystemVerilog | Chisel | SpinalHDL backend RTL
                                  |
                              Verilator
                                  |
                   libopenaccel.a + openaccel-launch
```

The runtime accepts schema version 2 only. It records explicit tensor IDs,
static shape/dtype/quantization, a topologically ordered DAG, parameter tensor
IDs and int32 logits. Branches, two-input nodes and residual edges are valid;
validation rejects cycles/future references, duplicate producers, illegal
broadcasts, shape mismatches and malformed parameter tensors. Parameters use
one aligned `parameters.bin`; split legacy parameter files are not accepted.
The machine-readable structural contract is
`sw/runtime/schema/network-v2.schema.json`; operation names are generated from
the stable `sw/runtime/opcodes.json` registry. Existing opcode values are never
renumbered. Opcode ABI v2 added `rms_norm`, opcode ABI v3 added
`masked_softmax`, opcode ABI v4 adds `rope`, and opcode ABI v5 adds
`embedding`; opcode ABI v6 adds `gather`, and opcode ABI v7 adds the schema-level
`split` macro. The ABI value is part of the build cache key. A schema-version
change means the input document contract changed,
an opcode or IR ABI change invalidates generated RTL/runtime caches, and a
structure ABI change invalidates only CNN structural/shared mapping caches.

The schema recognizes standard/group/depthwise/pointwise convolution with
static stride, padding and dilation; arbitrary static max/average pooling;
global average pooling; fully connected and MatMul; Identity, ReLU, ReLU6,
LeakyReLU, HardSwish, GELU, Sigmoid, Tanh and SiLU; integer, affine and
BatchNorm normalization; Softmax; tensor Add/Multiply/Maximum/Minimum;
sum/mean/maximum reduction; Flatten, reshape, rank-1-to-4 permute, padding,
static slicing and integer nearest-neighbor resize. The generic DAG path also
supports RMSNorm with per-element Q6 gamma and pair-wise RoPE with broadcast
Q1.14 cosine/sine parameter tables, token Embedding, and static-axis Gather
with a one-dimensional runtime index tensor. A schema Split has two to four
named outputs and is validated, then lowered deterministically to disjoint
single-output Slice nodes before IR allocation. Inference-time Dropout is
lowered to Identity. IR ABI v6 records tensor strides, producer/last-use
positions, zero-copy Identity/Flatten/Reshape aliases and statically reused
arena offsets, plus an aligned parameter table,
all static operator attributes and a workload-derived timeout. It also records
per-channel requantization parameter bases, channel count and row-major inner
stride. IR ABI v7 adds canonical packed signed-int4 parameter metadata, and
IR ABI v8 adds canonical 2:4 sparse-int8 storage metadata. IR ABI v9 derives
the physical matrix weight width: an all-int4 Linear graph uses a signed 4-bit
B datapath, while dense, sparse, MatMul, and mixed-encoding graphs use the
explicit 8-bit fallback. IR ABI v10 marks all-sparse matrix graphs so the
generic `MatMulEngine` consumes each packed 2:4 group directly and performs
two products for every four logical weights. Packed values remain packed on
the unchanged 32-bit parameter stream and are exposed as both decoded logical
values and raw storage words by the backend-local `ParameterStore`.
CNN structure ABI v7 carries the matching native-node parameter read
ports; ABI v8 adds generation-time depthwise channel lanes and the matching
parallel activation/weight/bias read ports. Structure ABI changes invalidate
only structural/shared generated RTL. ABI v9 makes each activation-memory bank
a true single-write resource and adds deterministic write retry/backpressure so
a node cannot report completion before its last result is accepted.

Linear and MatMul nodes are split into M/N/K blocks using the generated
`NETWORK_ARRAY_M`, `NETWORK_ARRAY_N`, and `NETWORK_ARRAY_MAX_K` limits. Partial
K results remain int32 until the final block, where bias and requantization are
applied. Batched attention heads and non-square edge blocks use the same path.
The selected 4/8-bit matrix width is part of generated metadata and is checked
against generated RTL for CNN structural/shared mappings.

Requantization supports four mutually exclusive modes: a scalar shift tensor,
a constant multiplier/right-shift pair, a constant divisor, or per-channel
int32 multipliers plus uint8 shifts. Per-channel selection is derived from the
configured output axis; arithmetic rounds nearest with exact halves away from
zero and saturates to signed int8. Invalid axes, parameter dtypes/shapes, mixed
modes, and unsupported node types are rejected before RTL generation.

GELU and SiLU use canonical signed-int8 Q4 LUTs. Sigmoid emits unsigned Q0.7
and Tanh emits signed Q0.7. The LUTs are generated once by the compiler and
embedded into each backend's native descriptor source. They are independent
of the HardSwish datapath. ReLU6 uses Q4 threshold 96, LeakyReLU uses 13/128,
and HardSwish uses the Q4 half-interval 48.

`network.json` contains no backend or mapping selection.
`BACKEND=verilog|chisel|spinal`
chooses an independent emitter; `auto` follows `.config`. Chisel and
SpinalHDL support `TOOL=mill|sbt`.

The three CNN examples accept `NETWORK_MAPPING=structural|shared`. Structural is
the Kconfig default and gives every network node a stable component instance.
Shared preserves the static tensor/dependency graph but arbitrates ready nodes
onto one engine per operator family. Transformer examples always use the DAG
executor (`generic`) and reject CNN mappings.

The SystemVerilog emitter and both Scala elaborators consume
`network_structure.json` directly. Chisel and SpinalHDL use native
`CnnMappedNetwork` and `CnnNodeEngine` implementations; generated CNN RTL is
checked for the exact controller/component instances and rejected if the old
global node-index descriptor loop reappears.

Activation storage is also an explicit module boundary. Chisel and
SystemVerilog use a multi-read `TensorArena`; SpinalHDL keeps the same
asynchronous-read contract in its backend-local arena. The SystemVerilog DAG
controller registers one arena write and uses a final flush state, so node
completion and score streaming cannot observe an uncommitted tensor value.
All three generic backends also instantiate a stateless `NetworkDispatcher`.
It owns the stable opcode-to-execution-family classification, while each
backend controller retains its cycle-level phase schedule. Boundary and next
values for its output/reduction counters come from a zero-safe
`ExecutionCounter`.
Rank-1 through rank-4 row-major coordinate decoding is a separate
`TensorCoordinateDecoder` component. `TensorTransformAddressGenerator` handles
Permute, Concat, Pad2D, Slice, and Resize. `MatrixAddressGenerator` handles
Linear and rank-2/rank-3 MatMul coordinates, transpose rules, and operand
offsets; the SystemVerilog tiled engine uses the same contract for its real A/B
load streams, while the Scala generic paths place scalar matrix arithmetic in
their native `MatMulNode` boundary.
Iterative convolution and pooling use a backend-native
`SpatialWindowAddressGenerator` for grouped-channel, kernel-tap, stride,
padding, and dilation calculations.
GAP and arbitrary-axis reductions use `ReductionAddressGenerator`, which
reinserts the reduction coordinate and produces both the row-major source
offset and the exact reduction length.

Generated RTL is cached below
`hw/build/rtl/<backend>/network-<mapping>/<tool>/<network-key>/`.
`network-key` includes the first 16 hexadecimal characters of the canonical
network SHA-256, IR ABI, mapping ABI and network matrix-engine shape; generated
metadata and runtime validation retain the complete 64-character digest.
Keeping the Scala tool in this path prevents Mill and sbt output from
overwriting or reusing one another.

Each metadata directory also contains `network_report.json`. This compact
report lists nodes, tensor shapes and lifetimes, arena offsets, parameter
offsets, the selected mapping/array, and estimated scalar work. Report schema
v2 adds per-node MACs, integer parts-per-million MAC utilization, arithmetic
operations, logical arena/parameter reads, arena writes and scheduler-cycle
estimates. These are deterministic static
counts; launcher metrics schema v2 supplies the measured end-to-end RTL clock
count, including dispatch, streaming and deliberate output backpressure. The
report is intended for review and build diagnostics; hardware generators
continue to consume the complete `network_ir.json`.

## Generated top

Every generated model is named `OpenAccelNetwork`. It has synchronous,
active-high `reset`, `clk`, and these ready/valid streams:

| Stream | Payload | Meaning |
| --- | --- | --- |
| `param` | `id[15:0]`, signed `data[31:0]` | tensor ID with an independent implicit element counter |
| `input` | signed `data[7:0]` | one complete CHW tensor per inference |
| `score` | unsigned `index[15:0]`, signed `data[31:0]` | logits in class order |
| `class` | unsigned `data[15:0]` | lowest-index argmax after all logits |

The producer holds its payload stable while valid is asserted and ready is
low. Tensor IDs may be interleaved; an invalid ID, a full tensor or an extra
element is rejected. Parameters remain resident across samples; reset
invalidates all per-ID counters.

## Static library and C API

The public header is `sw/include/openaccel/runtime.h`. It deliberately exposes
no Verilator type. The API consists of:

- `oa_model_create` and `oa_model_destroy`;
- `oa_model_load` for JSON/manifest/SHA-checked parameter loading;
- `oa_model_reset`;
- `oa_model_infer` for one complete input and all logits/class output;
- `oa_model_metrics` for parameter-load, last-inference and cumulative RTL
  clock counts;
- `oa_model_error`, `oa_model_input_count`, and `oa_model_score_count`.

The optional launcher `--metrics FILE` output uses metrics schema v2. Wall-clock
fields remain available for host-build diagnostics, while `rtl_cycles` reports
deterministic clock counts independent of host load. Parameter loading and
inference are counted separately; `completed_inferences` makes cumulative
statistics unambiguous across multi-sample input files.

The archive directly contains the generated model, Verilator runtime, and C
wrapper object files; it does not embed another archive. It is stored at:

```text
sw/build/lib/<backend>/<tool>/<network-key>/<trace>/<verilator-version>/libopenaccel.a
```

RTL and the library rebuild only when the network or backend implementation
changes. Parameters are loaded from one aligned `parameters.bin`, so
weight-only updates reuse the compiled model but must match the manifest
tensor table and SHA256. Trace and
non-trace libraries have separate cache entries.

## Launcher and output format

```bash
openaccel-launch --network network.json --params params \
  --input inputs.i8 --output results.bin [--wave trace.vcd]
```

The input is one or more raw, contiguous int8 CHW tensors. Its size must be a
non-zero multiple of the configured input element count. The output is
little-endian:

```text
"OAO1" | u32 sample_count | u32 logit_count |
for each sample: i32 logits[logit_count] | u16 class | u16 reserved
```

The runtime compares the launch-time network bytes with the SHA embedded in
the library and checks the manifest network SHA plus every parameter file
size and SHA256 before reset or parameter transfer. Any mismatch aborts
without starting inference.
