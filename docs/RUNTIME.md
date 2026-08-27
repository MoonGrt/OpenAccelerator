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

The schema recognizes standard/group/depthwise/pointwise convolution with
static stride, padding and dilation; arbitrary static max/average pooling;
global average pooling; fully connected and MatMul; Identity, ReLU, ReLU6,
LeakyReLU, HardSwish, GELU, Sigmoid, Tanh and SiLU; integer, affine and
BatchNorm normalization; Softmax; tensor Add/Multiply/Maximum/Minimum;
sum/mean/maximum reduction; Flatten, reshape, rank-1-to-4 permute, padding,
static slicing and integer nearest-neighbor resize. Inference-time Dropout is
lowered to Identity. IR ABI v4 records tensor strides, producer/last-use
positions and statically reused arena offsets, plus an aligned parameter table,
all static operator attributes and a workload-derived timeout.

Linear and MatMul nodes are split into M/N/K blocks using the generated
`NETWORK_ARRAY_M`, `NETWORK_ARRAY_N`, and `NETWORK_ARRAY_MAX_K` limits. Partial
K results remain int32 until the final block, where bias and requantization are
applied. Batched attention heads and non-square edge blocks use the same path.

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

Generated RTL is cached below
`hw/build/rtl/<backend>/network-<mapping>/<tool>/<network-key>/`.
`network-key` includes the first 16 hexadecimal characters of the canonical
network SHA-256, IR ABI, mapping ABI and network matrix-engine shape; generated
metadata and runtime validation retain the complete 64-character digest.
Keeping the Scala tool in this path prevents Mill and sbt output from
overwriting or reusing one another.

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
- `oa_model_error`, `oa_model_input_count`, and `oa_model_score_count`.

The archive directly contains the generated model, Verilator runtime, and C
wrapper object files; it does not embed another archive. It is stored at:

```text
sw/build/lib/<backend>/<tool>/<network-key>/<trace>/libopenaccel.a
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
