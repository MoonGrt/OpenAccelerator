# OpenAccel

[![License](https://img.shields.io/github/license/MoonGrt/OpenAccel.svg)](LICENSE)
[![Issues](https://img.shields.io/github/issues/MoonGrt/OpenAccel.svg)](https://github.com/MoonGrt/OpenAccel/issues)

OpenAccel is a hardware-acceleration playground with independent
SystemVerilog, Chisel, and SpinalHDL implementations. It currently provides a
bit-exact configuration-driven neural-network accelerator and reusable,
joinable systolic-array components. Shared files define interfaces, test vectors, and
transaction-level verification only; one HDL backend never wraps or consumes
another backend's generated RTL.

## Features

- Three independent HDL backends with matching source layouts.
- A configuration-driven host runtime: network JSON to native backend RTL,
  Verilator static library, stable C API, and one `openaccel-launch` program.
- Two static CNN mappings: dedicated per-node component dataflow (default), or
  deterministic per-family shared engines. Transformer graphs retain the DAG
  executor because attention requires branching and tensor transforms.
- Five configuration-driven network regressions over MNIST and CIFAR-10:
  three CNN examples and two complete Transformer examples.
- Committed int8 weights, int32 biases, power-of-two shifts, and a safe NPZ
  floating-point model.
- All seven committed models meet their accuracy gates on their complete
  10,000-image MNIST or CIFAR-10 test split.
- Shared Verilator regression comparing every int32 logit and final class
  against the bit-exact NumPy golden model.
- A cross-backend neural-network operator library with shared bit-exact tests.
- A configurable grid of systolic-array tiles for component-level regression;
  tiles can execute independently or join into one larger physical array.
- Kconfig flow with default and interactive configuration, Mill/sbt selection,
  backend override, waveform generation, and incremental simulation builds.

## Architecture

```mermaid
flowchart LR
    CFG["Kconfig / Make"] --> V["SystemVerilog<br/>network accelerator"]
    CFG --> C["Chisel<br/>network accelerator"]
    CFG --> S["SpinalHDL<br/>network accelerator"]

    SPEC["Common interfaces<br/>and test vectors"] -. contract .-> V
    SPEC -. contract .-> C
    SPEC -. contract .-> S

    NET["PyTorch FX<br/>network.json"] --> CFG
    V --> LIB["Verilator model<br/>libopenaccel.a"]
    C --> LIB
    S --> LIB
    LIB --> RUN["sw/launch.cpp<br/>batch inference"]
    GOLDEN["NumPy bit-exact<br/>golden model"] --> TEST["seven network regressions"]
    RUN --> TEST
```

The three HDL paths implement the same external contracts independently. They
share configuration, vectors, and verification infrastructure, but no backend
uses another backend's source code or generated RTL.

## Repository layout

```text
OpenAccel/
├── docs/                       # network and systolic-array specifications
├── hw/
│   ├── common/                 # backend-neutral component testbenches
│   ├── verilog/                # independent SystemVerilog implementation
│   ├── chisel/                 # independent Chisel implementation
│   └── spinal/                 # independent SpinalHDL implementation
├── sw/
│   ├── include/openaccel/      # stable public C runtime API
│   ├── runtime/                # validation, generation and Verilator wrapper
│   ├── framework/              # FX export, quantization, golden model and regression
│   └── launch.cpp              # generic command-line entry point
├── tests/
│   ├── data/MNIST/             # downloaded shared MNIST IDX files
│   ├── data/CIFAR10/           # downloaded safe RGB binary batches
│   ├── cnn/                    # convolutional network regressions
│   │   ├── LeNet5/             # default network configuration and parameters
│   │   ├── DepthwiseCNN/       # depthwise/pointwise and HardSwish coverage
│   │   ├── SqueezeNet/         # Fire branches and channel Concat
│   │   ├── ResidualCNN/        # residual Add and tensor lifetime coverage
│   │   └── MobileNetBlock/     # BatchNorm and separable-convolution coverage
│   ├── transformer/
│   │   ├── TinyTransformer/    # two-head complete Encoder
│   │   └── HybridTransformer/  # CIFAR-10 CNN/Transformer hybrid
│   └── unit/                   # compiler and software-runtime tests
│       ├── transformer_ops/    # fixed-point Transformer arithmetic vectors
│       ├── compiler/           # schema/IR/DAG rejection and lifetime tests
│       ├── dag_runtime/        # minimal generated-DAG runtime regression
│       └── component_network/  # Current-ABI generated component fixtures
├── scripts/                    # build/configuration integration
└── tools/                      # Kconfig and fixdep sources
```

## LeNet-5

LeNet5 is the default schema-v2 network mapped to `OpenAccelNetwork`.
Parameters are streamed once and retained across images. For every image, the
accelerator emits ten signed int32 logits in class order, followed by the
winning class. Score and class interfaces both support backpressure; equal
scores select the lowest class index.

![LeNet-5 CNN data flow](docs/images/cnn-overview.svg)

```text
28x28x1
  -> Conv 1->6, 5x5 -> ReLU -> MaxPool 2x2
  -> Conv 6->16, 5x5 -> ReLU -> MaxPool 2x2
  -> FC 256->120 -> ReLU
  -> FC 120->84  -> ReLU
  -> FC 84->10
```

See the [runtime contract](docs/RUNTIME.md) and
[LeNet-5 test guide](tests/cnn/LeNet5/README.md) for stream ordering,
configuration, quantization, training, and parameter formats.
For contributors, the [code guide](docs/CODE_GUIDE.md) maps the compiler,
runtime, generated-network controllers, components, and regression sources.

## Joinable systolic array

The standalone component regression has two generation-time configuration
levels:

- `ARRAY_TILE_M` / `ARRAY_TILE_N`: PE dimensions of each tile.
- `ARRAY_GRID_M` / `ARRAY_GRID_N`: physical tile-grid dimensions.
- `ARRAY_MAX_K`: maximum runtime reduction depth.

Each lane can run an independent matrix multiplication. Lane 0 can instead
join the full tile grid into one continuous output-stationary array. Runtime
configuration selects active `M`, `N`, and `K` within the generated physical
limits. See [the systolic-array interface contract](docs/SYSTOLIC_ARRAY_INTERFACE.md).

![Configurable tiled systolic array](docs/images/systolic-array-overview.svg)

## Neural-network operator library

Each HDL backend independently provides the same reusable building blocks:

| Category | Choices |
| --- | --- |
| Arithmetic | signed int8/int32 MAC, int8×int4 and runtime mixed-precision dot products, canonical 2:4 sparse/dense fallback, power-of-two requantization and saturation |
| Activation | Identity, ReLU, clipped ReLU/ReLU6, LeakyReLU, HardSwish, integer GELU approximation |
| Convolution / dense | Standard, depthwise, pointwise, fully connected, parameterized tensor window buffer |
| Pooling | 2x2 max, 2x2 average, global average |
| Tensor | broadcast Add/multiply/max/min, Concat, Flatten, rank-1..4 Permute/Transpose, CHW/HWC conversion |
| Normalization | integer LayerNorm and affine LayerNorm with Q6 gamma/Q4 beta |
| Transformer | blocked MatMul, row/masked Softmax Q0.7, RoPE, reshape/permute, residual Add and axis mean |
| Flow control | parameterized ready/valid FIFO and backpressure-safe tensor streams |

The expanded public library also includes group/dilated convolution, arbitrary
static pooling, BatchNorm, affine LayerNorm, canonical activation LUTs,
sum/mean/max reduction, ArgMax, Pad/Slice/Permute/nearest resize, transaction
buffers, skid buffers, stream fork and deterministic arbitration. See the
[component index and standalone examples](docs/COMPONENTS.md).

The exact integer arithmetic and stream rules are defined in
[the operator contract](docs/OPERATOR_INTERFACE.md). Test the selected backend
or all three implementations without changing the configured network:

```bash
make operators BACKEND=verilog
make operators BACKEND=chisel TOOL=mill
make operators BACKEND=spinal TOOL=sbt
make operators-all TOOL=mill
make component COMPONENT=Softmax BACKEND=chisel TOOL=mill
make component COMPONENT=MaskedSoftmax BACKEND=spinal TOOL=sbt
make component COMPONENT=RotaryPositionEmbedding BACKEND=verilog
make component COMPONENT=Sparse2of4DotProduct BACKEND=verilog
make components BACKEND=verilog
make components-all TOOL=mill
```

`OperatorTestTop` exists only for regression. Accelerator tops instantiate
the library components they need; no generated RTL crosses backend boundaries.

## Transformer examples

`TinyTransformer` is a static, batch-one MNIST Encoder used to exercise DAG
graphs and Transformer arithmetic end to end. It maps 28×28 input into sixteen
7×7 patch tokens, applies learned position data, one two-head Pre-Norm Encoder
block, token mean, and a ten-class linear head. Linear, QKᵀ and probability×V
operations are tiled onto the selected backend's `MatMulEngine`; the default
physical engine is 4×4 with a maximum K block of 32.

`HybridTransformer` combines a CIFAR-10 convolution stem with a two-head
Encoder. Both examples lower to ordinary schema-v2 DAG nodes rather than a
dimension-specific Transformer top. Narrow operator variants are covered by
unit tests instead of duplicate trained models.

See [the Transformer implementation contract](docs/TRANSFORMER.md) for graph,
quantization, matrix tiling and test details.

## Requirements

- GNU Make, GCC/G++, Flex, Bison, and ncurses development headers.
- Verilator for lint and shared simulation.
- Java plus Mill or sbt for Chisel and SpinalHDL.
- GTKWave to open generated VCD files.
- Python and NumPy for the default LeNet-5 vector preparation and comparison.
- PyTorch only for retraining, FX configuration export, or full verification.

## Configure and build

Configure the project interactively, then build or run a network:

```bash
make menuconfig
make                         # default: build and run tests/cnn/LeNet5
make rtl                     # validate network.json and generate native RTL
make build                   # build libopenaccel.a and openaccel-launch
make run WAVE=n              # run ten bit-exact LeNet-5 samples
```

The command line can temporarily override `.config`:

```bash
make run BACKEND=verilog WAVE=n
make run BACKEND=chisel TOOL=mill WAVE=n
make run BACKEND=spinal TOOL=sbt WAVE=n
make run MODEL=DepthwiseCNN BACKEND=chisel TOOL=mill WAVE=n
make run MODEL=DepthwiseCNN BACKEND=verilog \
  NETWORK_DEPTHWISE_CHANNEL_LANES=4 WAVE=n
make run MODEL=SqueezeNet BACKEND=spinal TOOL=mill WAVE=n
make run MODEL=LeNet5 BACKEND=verilog \
  NETWORK_MAPPING=shared WAVE=n
make run MODEL=TinyTransformer BACKEND=spinal TOOL=mill WAVE=n
make run MODEL=HybridTransformer BACKEND=spinal TOOL=mill WAVE=n
make networks BACKEND=verilog WAVE=n       # seven models, one backend
make networks-all TOOL=mill WAVE=n         # seven models, all backends

make run BACKEND=chisel BUILD_JOBS=8 WAVE=n # limit compilation to eight jobs
make benchmark MODEL=LeNet5 BACKEND=verilog WAVE=n
make cache-check MODEL=LeNet5 BACKEND=verilog
python3 scripts/check_model_baselines.py       # verify all committed result hashes

make -C hw/common systolic-array BACKEND=spinal TOOL=mill \
  ARRAY_TILE_M=4 ARRAY_TILE_N=4 ARRAY_GRID_M=2 ARRAY_GRID_N=3 \
  ARRAY_MAX_K=32 WAVE=n
```

For configured networks, the build cache is keyed by backend, Scala tool, the
first 16 characters of the canonical network SHA-256, IR ABI, CNN mapping and
mapping ABI, matrix-array shape (`NETWORK_ARRAY_M/N/MAX_K`), convolution reduction lanes,
depthwise channel lanes, and trace mode. The complete
digest remains embedded for runtime validation. Parameter-only updates are
checked at launch time and do not rebuild RTL. Standalone array-component
builds remain separated by backend, tile/grid shape, and trace mode. Repeating
an unchanged `make run` reuses generated RTL and the Verilator static library.

Configuration-driven Chisel and SpinalHDL builds use a lean Scala module that
compiles only the network elaboration sources; standalone components keep
using the full backend module. Verilator C++ is split for parallel compilation
and optimized for repeated inference. Its static-library build is tracked per
object, so changing only the runtime no longer recompiles the RTL model.
`BUILD_JOBS` defaults to the logical CPU count reported by `nproc`; override it
with a lower value when memory is limited. Use `WAVE=n` for performance runs
because VCD dumping is kept out of the non-trace cache.

For the three models under `tests/cnn`, the structure compiler assigns every
node a stable instance name (`u_n00_*`, `u_n01_*`, ...), component type, tensor
buffer, and dependency set. `NETWORK_MAPPING=shared` also emits one
lowest-node-ID arbitration contract per operator family. All three backends
consume this graph directly. Chisel and SpinalHDL elaborate native
dependency-driven node controllers: structural builds create one controller
per graph node, while shared builds create one controller per operator family
plus zero-copy view controllers. Neither Scala CNN path uses the generic
`nodeIndex` descriptor loop. Their arithmetic and parameter-memory components
remain native to each language. `auto` reads the Kconfig choice and defaults
to `structural`; Transformer models continue to use `generic`.

## Waveforms

Enable `Generate VCD waveform` in `menuconfig`, or override it directly:

```bash
make run BACKEND=verilog WAVE=y
make wave
```

Waveform generation defaults to off because tracing materially slows long RTL
simulations. An existing `.config` keeps its selected value until reconfigured.
`make wave` only opens an existing VCD and never reruns simulation. If the
selected model has no waveform yet, it exits with the exact `make run ...
WAVE=y` command to run first.

The generated runtime writes the trace below the selected categorized model
directory, for example `tests/cnn/LeNet5/build/OpenAccelNetwork.vcd` or
`tests/transformer/TinyTransformer/build/OpenAccelNetwork.vcd`;
the component-level array regression writes its trace under
`hw/build/wave/<backend>/`. The top-level `wave` target opens the selected
network trace with GTKWave without invoking the simulator.

## Software model

Ordinary hardware regression uses committed parameters and does not invoke
PyTorch or access the network. Reproduce or verify the model explicitly from
its own directory:

| Model | Floating point | Fixed point |
| --- | ---: | ---: |
| LeNet5 | 98.97% | 98.96% |
| DepthwiseCNN | 97.85% | 97.81% |
| SqueezeNet | 46.23% | 44.30% |
| ResidualCNN | 98.59% | 98.57% |
| MobileNetBlock | 98.45% | 98.29% |
| TinyTransformer | 95.07% | 93.92% |
| HybridTransformer | 46.52% | 43.76% |

```bash
python3 -m pip install -r tests/cnn/LeNet5/requirements.txt
make -C tests/cnn/LeNet5 train
make -C tests/cnn/LeNet5 config
make -C tests/cnn/LeNet5 export
make -C tests/cnn/LeNet5 verify
```

`config` traces the PyTorch model with FX and writes deterministic
`network.json`; `export` binds quantized parameters to that network SHA.
Ordinary `make`/`make run` never performs either operation and fails before
RTL generation if configuration, manifest, parameters, or selected dataset are
missing.

MNIST and CIFAR-10 are intentionally not stored in Git. Install the exact,
SHA-256-verified versions used by the regressions before the first run:

```bash
python3 tests/data/download.py all
```

The download URLs, dataset versions, archive hashes, and installed-file hashes
are recorded in `tests/data/datasets.json`. Use `--verify-only` to check an
existing installation without network access.

The component tests under `hw/common` are intentionally opt-in. Run the
operator regression with `make -C hw/common run`; the repository's default
network regression does not invoke the `hw/common` Makefile.

## Cleaning

```bash
make clean
make clean-all
```

`clean` removes normal RTL, Verilator, waveform, and software-report outputs.
`clean-all` additionally removes Mill, sbt, Chisel, and SpinalHDL intermediate
directories. Neither target deletes downloaded MNIST/CIFAR-10 data or committed
model parameters.

## License

Distributed under the [MIT License](LICENSE).
