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
                    schema validation + scheduling metadata
                                  |
             SystemVerilog | Chisel | SpinalHDL native source
                                  |
                              Verilator
                                  |
                   libopenaccel.a + openaccel-launch
```

Each `tests/<MODEL>/network.json` uses schema version 1. It records batch-one CHW
int8 input shape, a strictly sequential list of layers, every input/output
shape, parameter bindings and requantization slots, an int32 logits output,
and the relative manifest path. Validation rejects unknown operators,
branches, shape discontinuities, invalid groups, padding, pooling modes, and
incorrect parameter counts before RTL generation.

The schema recognizes standard/depthwise/pointwise convolution, Identity,
ReLU, ReLU6, LeakyReLU, HardSwish, integer GELU approximation, 2x2 max/average
pooling, global average pooling, Flatten, fully connected, and integer
LayerNorm. The validator lowers every accepted graph to a backend-neutral IR
containing opcodes, tensor capacities, parameter offsets and scheduling data.
All three native executors consume that IR at generation/elaboration time and
reuse one signed MAC with double-buffered activation storage.

The canonical GELU is a committed 256-entry signed-int8 Q4 LUT generated from
the tanh approximation with nearest-away rounding. It is independent of the
HardSwish datapath. ReLU6 uses Q4 threshold 96, LeakyReLU uses 13/128, and
HardSwish uses the Q4 half-interval 48.

`network.json` contains no backend selection. `BACKEND=verilog|chisel|spinal`
chooses an independent emitter; `auto` follows `.config`. Chisel and
SpinalHDL support `TOOL=mill|sbt`.

Generated RTL is cached below
`hw/build/rtl/<backend>/network/<tool>/<network-sha>/`. Keeping the Scala tool
in this path prevents Mill and sbt output from overwriting or reusing one
another.

## Generated top

Every generated model is named `OpenAccelNetwork`. It has synchronous,
active-high `reset`, `clk`, and these ready/valid streams:

| Stream | Payload | Meaning |
| --- | --- | --- |
| `param` | `kind[1:0]`, signed `data[31:0]` | 0 kernel, 1 dense weight, 2 bias, 3 shift |
| `input` | signed `data[7:0]` | one complete CHW tensor per inference |
| `score` | unsigned `index[15:0]`, signed `data[31:0]` | logits in class order |
| `class` | unsigned `data[15:0]` | lowest-index argmax after all logits |

The producer holds its payload stable while valid is asserted and ready is
low. Parameters remain resident across samples; reset invalidates them.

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
sw/build/lib/<backend>/<tool>/<network-sha>/<trace>/libopenaccel.a
```

RTL and the library rebuild only when the network or backend implementation
changes. Parameters are loaded at runtime, so weight-only updates reuse the
compiled model but must match the manifest size and SHA256. Trace and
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
