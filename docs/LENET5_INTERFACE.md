# LeNet-5 hardware contract

All three independent HDL backends implement the same modern MNIST LeNet-5:

`28x28 -> Conv(1,6,5) -> ReLU -> MaxPool(2) -> Conv(6,16,5) -> ReLU -> MaxPool(2) -> FC(256,120) -> ReLU -> FC(120,84) -> ReLU -> FC(84,10)`.

The top module is `LeNet5`. `reset` is active-high and synchronous. `EN` enables
image-stream acceptance. Every stream follows ready/valid: a
transfer occurs only when both signals are high, and a producer holds its
payload stable while stalled.

## Parameter streams

Parameters are loaded once after reset and remain valid for subsequent images.

| Stream | Type/count | Storage order |
| --- | ---: | --- |
| `kernel` | 2550 signed int8 | Conv1 then Conv2; output channel, input channel, kernel row, kernel column |
| `weight` | 41640 signed int8 | FC1, FC2, FC3; output neuron then input feature |
| `bias` | 236 signed int32 | Conv1(6), Conv2(16), FC1(120), FC2(84), FC3(10) |
| `shift` | 4 unsigned 6-bit | Conv1, Conv2, FC1, FC2 |

The corresponding ports are `<stream>_valid`, `<stream>_ready`, and
`<stream>_data`. Loading an incorrect count leaves the accelerator not ready
for image input. A synchronous reset discards all parameters.

## Image and result streams

`input_data` is signed int8, but normal MNIST pixels use `0..127`, with 784
values sent in row-major order. After inference, `score` emits exactly ten
signed int32 logits in class-index order through `score_index[3:0]` and
`score_data[31:0]`. Once all scores have transferred, `output_payload[3:0]`
emits the winning class. Equal logits select the lowest index. Score and class
streams independently support backpressure. Completion clears only per-image
state; parameters remain loaded.

## Fixed-point rule

Each convolution and the first two fully connected layers starts with its
int32 bias and accumulates signed products. For shift `s`, positive results use
`(acc + (1 << (s-1))) >> s` when `s>0`; non-positive values become zero and
positive values saturate to 127. FC3 produces unsaturated int32 logits.

The committed artifacts in `tests/cnn/LeNet5/params` are the single parameter
source for software and HDL regression. Chisel and SystemVerilog do not read
SpinalHDL sources or generated RTL.
