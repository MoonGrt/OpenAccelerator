# OpenAccel

[![License](https://img.shields.io/github/license/MoonGrt/OpenAccel.svg)](LICENSE)
[![Issues](https://img.shields.io/github/issues/MoonGrt/OpenAccel.svg)](https://github.com/MoonGrt/OpenAccel/issues)

OpenAccel is a hardware-acceleration playground with independent
SystemVerilog, Chisel, and SpinalHDL implementations. It currently provides a
bit-exact configuration-driven neural-network accelerator and a configurable,
joinable systolic-array TPU. Shared files define interfaces, test vectors, and
transaction-level verification only; one HDL backend never wraps or consumes
another backend's generated RTL.

## Features

- Three independent HDL backends with matching source layouts.
- A configuration-driven host runtime: network JSON to native backend RTL,
  Verilator static library, stable C API, and one `openaccel-launch` program.
- Ten configuration-driven network regressions over MNIST and CIFAR-10:
  six CNN/MLP examples and four Transformers ranging from attention-only to a
  CIFAR-10 convolution/Transformer hybrid.
- Committed int8 weights, int32 biases, power-of-two shifts, and a safe NPZ
  floating-point model.
- All ten committed models meet their accuracy gates on their complete
  10,000-image MNIST or CIFAR-10 test split.
- Shared Verilator regression comparing every int32 logit and final class
  against the bit-exact NumPy golden model.
- A cross-backend neural-network operator library with shared bit-exact tests.
- TPU composed from a configurable grid of configurable systolic-array tiles;
  tiles can execute independently or join into one larger physical array.
- OpenGPU-style Kconfig flow with `menuconfig`, defconfigs, Mill/sbt selection,
  backend override, waveform generation, and incremental simulation builds.

## Architecture

```mermaid
flowchart LR
    CFG["Kconfig / Make"] --> V["SystemVerilog<br/>CNN + TPU"]
    CFG --> C["Chisel<br/>CNN + TPU"]
    CFG --> S["SpinalHDL<br/>CNN + TPU"]

    SPEC["Common interfaces<br/>and test vectors"] -. contract .-> V
    SPEC -. contract .-> C
    SPEC -. contract .-> S

    NET["PyTorch FX<br/>network.json"] --> CFG
    V --> LIB["Verilator model<br/>libopenaccel.a"]
    C --> LIB
    S --> LIB
    LIB --> RUN["sw/launch.cpp<br/>batch inference"]
    GOLDEN["NumPy bit-exact<br/>golden model"] --> TEST["ten network regressions"]
    RUN --> TEST
```

The three HDL paths implement the same external contracts independently. They
share configuration, vectors, and verification infrastructure, but no backend
uses another backend's source code or generated RTL.

## Repository layout

```text
OpenAccel/
├── configs/                    # CNN backend defconfigs
├── docs/                       # LeNet-5 and TPU interface specifications
├── hw/
│   ├── common/                 # isolated minimal C++ operator smoke test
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
│   ├── cnn/                    # convolutional and MLP network regressions
│   │   ├── LeNet5/             # default network configuration and parameters
│   │   ├── TinyMLP/            # LayerNorm and independent Q4 GELU coverage
│   │   ├── TinyCNN/            # convolution and mixed pooling coverage
│   │   ├── DepthwiseCNN/       # depthwise/pointwise and HardSwish coverage
│   │   ├── CNN4/               # RGB input, padding and global pooling
│   │   └── SqueezeNet/         # Fire branches and channel Concat
│   ├── transformer/
│   │   ├── TinyTransformer/    # two-head complete Encoder
│   │   ├── AttentionOnly/      # minimal one-head attention path
│   │   ├── MicroTransformer/   # narrow complete Encoder
│   │   └── HybridTransformer/  # CIFAR-10 CNN/Transformer hybrid
│   └── unit/                   # opt-in low-level tests
│       ├── operators/          # full operator Verilator driver
│       ├── systolic_array/     # tiled-array/TPU Verilator driver
│       ├── matmul_engine/      # blocked network matrix-engine regression
│       ├── transformer_ops/    # fixed-point Transformer arithmetic vectors
│       └── compiler/           # schema/IR/DAG rejection and lifetime tests
├── scripts/                    # build/configuration integration
└── tools/                      # Kconfig and fixdep sources
```

## LeNet-5

The common hardware top is `LeNet5`. Parameters are streamed once and retained
across images. For every image, the accelerator emits ten signed int32 logits
in class order, followed by the winning class. Score and class interfaces both
support backpressure; equal scores select the lowest class index.

![LeNet-5 CNN data flow](docs/images/cnn-overview.svg)

```text
28x28x1
  -> Conv 1->6, 5x5 -> ReLU -> MaxPool 2x2
  -> Conv 6->16, 5x5 -> ReLU -> MaxPool 2x2
  -> FC 256->120 -> ReLU
  -> FC 120->84  -> ReLU
  -> FC 84->10
```

See [the LeNet-5 interface contract](docs/LENET5_INTERFACE.md),
[runtime contract](docs/RUNTIME.md), and
[LeNet-5 test guide](tests/cnn/LeNet5/README.md) for stream ordering,
configuration, quantization, training, and parameter formats.

## TPU

The TPU has two generation-time configuration levels:

- `TPU_TILE_M` / `TPU_TILE_N`: PE dimensions of each systolic-array tile.
- `TPU_GRID_M` / `TPU_GRID_N`: physical tile-grid dimensions.
- `TPU_MAX_K`: maximum runtime reduction depth.

Each lane can run an independent matrix multiplication. Lane 0 can instead
join the full tile grid into one continuous output-stationary array. Runtime
configuration selects active `M`, `N`, and `K` within the generated physical
limits. See [the TPU interface contract](docs/TPU_INTERFACE.md).

![Configurable tiled TPU](docs/images/tpu-overview.svg)

## Neural-network operator library

Each HDL backend independently provides the same reusable building blocks:

| Category | Choices |
| --- | --- |
| Arithmetic | signed int8/int32 MAC, power-of-two requantization, signed or unsigned saturation |
| Activation | Identity, ReLU, clipped ReLU/ReLU6, LeakyReLU, HardSwish, integer GELU approximation |
| Convolution / dense | Standard, depthwise, pointwise, fully connected, parameterized tensor window buffer |
| Pooling | 2x2 max, 2x2 average, global average |
| Tensor | Add/multiply/max/min, Concat, Flatten, CHW/HWC conversion |
| Normalization | integer LayerNorm and affine LayerNorm with Q6 gamma/Q4 beta |
| Transformer | blocked MatMul, row Softmax Q0.7, reshape/permute, residual Add and axis mean |
| Flow control | parameterized ready/valid FIFO and backpressure-safe tensor streams |

The exact integer arithmetic and stream rules are defined in
[the operator contract](docs/OPERATOR_INTERFACE.md). Test the selected backend
or all three implementations without changing the configured CNN/TPU design:

```bash
make operators BACKEND=verilog
make operators BACKEND=chisel TOOL=mill
make operators BACKEND=spinal TOOL=sbt
make operators-all TOOL=mill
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

`AttentionOnly` removes the FFN to isolate self-attention, `MicroTransformer`
uses a complete single-head 8-wide Encoder, and `HybridTransformer` combines a
CIFAR-10 convolution stem with a two-head Encoder. All four lower to ordinary
schema-v2 DAG nodes rather than a dimension-specific Transformer top.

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

Select a checked-in CNN configuration:

```bash
make cnn_verilog_defconfig
# or: make cnn_chisel_defconfig
# or: make cnn_spinal_defconfig

make menuconfig              # optional interactive changes
make                         # default: build and run tests/cnn/LeNet5
make rtl                     # validate network.json and generate native RTL
make build                   # build libopenaccel.a and openaccel-launch
make run WAVE=n              # run ten bit-exact LeNet-5 samples
```

The command line can temporarily override `.config`:

```bash
make run DESIGN=cnn BACKEND=verilog WAVE=n
make run DESIGN=cnn BACKEND=chisel TOOL=mill WAVE=n
make run DESIGN=cnn BACKEND=spinal TOOL=sbt WAVE=n
make run DESIGN=cnn MODEL=TinyMLP BACKEND=verilog WAVE=n
make run DESIGN=cnn MODEL=TinyCNN BACKEND=chisel TOOL=mill WAVE=n
make run DESIGN=cnn MODEL=CNN4 BACKEND=verilog WAVE=n
make run DESIGN=cnn MODEL=SqueezeNet BACKEND=spinal TOOL=mill WAVE=n
make run DESIGN=cnn MODEL=TinyTransformer BACKEND=spinal TOOL=mill WAVE=n
make run DESIGN=cnn MODEL=AttentionOnly BACKEND=verilog WAVE=n
make run DESIGN=cnn MODEL=MicroTransformer BACKEND=chisel TOOL=mill WAVE=n
make run DESIGN=cnn MODEL=HybridTransformer BACKEND=spinal TOOL=mill WAVE=n
make networks BACKEND=verilog WAVE=n       # ten models, one backend
make networks-all TOOL=mill WAVE=n         # ten models, all backends

make run DESIGN=tpu BACKEND=spinal TOOL=mill \
  TPU_TILE_M=4 TPU_TILE_N=4 TPU_GRID_M=2 TPU_GRID_N=3 TPU_MAX_K=32 WAVE=n
```

For configured networks, the build cache is keyed by backend, Scala tool, the
first 16 characters of the canonical network SHA-256, IR ABI, matrix-array
shape (`NETWORK_ARRAY_M/N/MAX_K`), and trace mode. The complete
digest remains embedded for runtime validation. Parameter-only updates are
checked at launch time and do not rebuild RTL. TPU outputs remain separated by
backend, tile/grid shape, and trace mode. Repeating an unchanged `make run`
reuses generated RTL and the Verilator static library.

## Waveforms

Enable `Generate VCD waveform` in `menuconfig`, or override it directly:

```bash
make run BACKEND=verilog DESIGN=cnn WAVE=y
make wave
```

The generated runtime writes the trace below the selected categorized model
directory, for example `tests/cnn/LeNet5/build/OpenAccelNetwork.vcd` or
`tests/transformer/TinyTransformer/build/OpenAccelNetwork.vcd`;
the TPU writes `hw/build/wave/<backend>/TPU.vcd`. The top-level `wave` target
runs the selected simulation and then opens its trace with GTKWave.

## Software model

Ordinary hardware regression uses committed parameters and does not invoke
PyTorch or access the network. Reproduce or verify the model explicitly from
its own directory:

| Model | Floating point | Fixed point |
| --- | ---: | ---: |
| LeNet5 | 98.97% | 98.96% |
| TinyMLP | 97.63% | 97.61% |
| TinyCNN | 98.50% | 98.41% |
| DepthwiseCNN | 97.85% | 97.81% |
| CNN4 | 55.68% | 55.67% |
| SqueezeNet | 46.23% | 44.30% |
| TinyTransformer | 95.07% | 93.92% |
| AttentionOnly | 94.25% | 88.18% |
| MicroTransformer | 95.16% | 94.65% |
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

The minimal test under `hw/common` is intentionally isolated. It can be run
only with `make -C hw/common run`; root and `hw/Makefile` targets do not invoke
its Makefile.

The former fixed-top Verilator flow remains available only as an explicit
cross-check:

```bash
make legacy-cnn BACKEND=verilog WAVE=n
```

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
