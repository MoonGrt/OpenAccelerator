# OpenAccel

[![License](https://img.shields.io/github/license/MoonGrt/OpenAccel.svg)](LICENSE)
[![Issues](https://img.shields.io/github/issues/MoonGrt/OpenAccel.svg)](https://github.com/MoonGrt/OpenAccel/issues)

OpenAccel is a hardware-acceleration playground with independent
SystemVerilog, Chisel, and SpinalHDL implementations. It currently provides a
bit-exact quantized LeNet-5 accelerator and a generation-time configurable,
joinable systolic-array TPU. Shared files define interfaces, test vectors, and
transaction-level verification only; one HDL backend never wraps or consumes
another backend's generated RTL.

## Features

- Three independent HDL backends with matching source layouts.
- Modern MNIST LeNet-5:
  `Conv6 -> Pool -> Conv16 -> Pool -> FC120 -> FC84 -> FC10`.
- Committed int8 weights, int32 biases, power-of-two shifts, and a safe NPZ
  floating-point model.
- 98.97% floating-point and 98.96% fixed-point accuracy on the complete
  10,000-image MNIST test set.
- Shared Verilator regression comparing every int32 logit and final class
  against a bit-exact C++ golden model.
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

    V --> SIM["Shared Verilator<br/>regression"]
    C --> SIM
    S --> SIM
    GOLDEN["C++ bit-exact<br/>golden models"] --> SIM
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
│   ├── common/                 # shared C++ drivers and operator tests
│   ├── verilog/                # independent SystemVerilog implementation
│   ├── chisel/                 # independent Chisel implementation
│   └── spinal/                 # independent SpinalHDL implementation
├── sw/cnn/LeNet5/
│   ├── src/                    # training, export, fixed model, verification
│   ├── params/                 # committed model and quantized parameters
│   └── dataset/MNIST/          # original MNIST IDX files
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

See [the LeNet-5 interface contract](docs/LENET5_INTERFACE.md) and
[software-model guide](sw/cnn/LeNet5/README.md) for stream ordering,
quantization, training, and parameter formats.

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
| Normalization | integer LayerNorm with configurable vector length and output scale |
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

## Requirements

- GNU Make, GCC/G++, Flex, Bison, and ncurses development headers.
- Verilator for lint and shared simulation.
- Java plus Mill or sbt for Chisel and SpinalHDL.
- GTKWave to open generated VCD files.
- Python, NumPy, and PyTorch only for retraining or full software verification.

## Configure and build

Select a checked-in CNN configuration:

```bash
make cnn_verilog_defconfig
# or: make cnn_chisel_defconfig
# or: make cnn_spinal_defconfig

make menuconfig              # optional interactive changes
make rtl                     # prepare/generate RTL
make run WAVE=n              # lint, build, and run the selected regression
```

The command line can temporarily override `.config`:

```bash
make run DESIGN=cnn BACKEND=verilog WAVE=n
make run DESIGN=cnn BACKEND=chisel TOOL=mill WAVE=n
make run DESIGN=cnn BACKEND=spinal TOOL=sbt WAVE=n

make run DESIGN=tpu BACKEND=spinal TOOL=mill \
  TPU_TILE_M=4 TPU_TILE_N=4 TPU_GRID_M=2 TPU_GRID_N=3 TPU_MAX_K=32 WAVE=n
```

Build outputs are separated by backend, design, physical TPU shape, and trace
mode. Repeating an unchanged `make run` reuses generated RTL and the Verilator
executable.

## Waveforms

Enable `Generate VCD waveform` in `menuconfig`, or override it directly:

```bash
make run BACKEND=verilog DESIGN=cnn WAVE=y
make wave
```

Waveforms are written to `hw/build/wave/<backend>/LeNet5.vcd` or
`hw/build/wave/<backend>/TPU.vcd`. The top-level `wave` target runs the selected
simulation and then opens its trace with GTKWave.

## Software model

Ordinary hardware regression uses committed parameters and does not invoke
PyTorch or access the network. Reproduce or verify the model explicitly from
its own directory:

```bash
python3 -m pip install -r sw/cnn/LeNet5/requirements.txt
make -C sw/cnn/LeNet5 train
make -C sw/cnn/LeNet5 export
make -C sw/cnn/LeNet5 verify
```

## Cleaning

```bash
make clean
make clean-all
```

`clean` removes normal RTL, Verilator, waveform, and software-report outputs.
`clean-all` additionally removes Mill, sbt, Chisel, and SpinalHDL intermediate
directories. Neither target deletes the MNIST IDX files or committed model
parameters.

## License

Distributed under the [MIT License](LICENSE).
