# 标准 LeNet-5 配置与端到端测试

本目录是顶层 `make` 和 `make run` 的默认测试。它保存 PyTorch 网络、
确定性的 `network.json`、共享 NumPy 定点参考模型、训练工具和已训练参数。
MNIST 数据通过 `tests/data/download.py` 安装，不保存在 Git 中。普通回归
不会安装依赖、下载数据、训练、重新导出配置或重新量化。

## 网络结构

当前实现采用面向 28×28 MNIST 的现代 LeNet-5：

```text
28×28×1
  -> Conv 1→6, 5×5 -> ReLU -> MaxPool 2×2
  -> Conv 6→16, 5×5 -> ReLU -> MaxPool 2×2
  -> Flatten 256
  -> FC 256→120 -> ReLU
  -> FC 120→84  -> ReLU
  -> FC 84→10
```

浮点模型测试集准确率为 98.97%，导出的 int8/int32 定点模型准确率为
98.96%。训练种子固定为 2026。

## 目录内容

| 路径 | 用途 |
| --- | --- |
| `src/model.py` | PyTorch 网络定义；保留 `src` 以容纳 LeNet5 核心源码 |
| `src/legacy_main.cpp` | 固定 `LeNet5` 顶层的显式兼容性回归驱动 |
| `../../../sw/framework/` | 多网络共享的训练、FX 配置、量化、位精确推理与比较工具 |
| `network.json` | 已提交的 schema v2 DAG 网络配置 |
| `params/` | 已提交的浮点模型、定点参数及 manifest |
| `../../data/MNIST/` | 下载后的MNIST共享IDX数据（Git不跟踪） |

## 使用方法

训练和全量软件验证需要 NumPy 与 PyTorch：

```bash
python3 -m pip install -r tests/cnn/LeNet5/requirements.txt

make -C tests/cnn/LeNet5 train
make -C tests/cnn/LeNet5 config
make -C tests/cnn/LeNet5 export
make -C tests/cnn/LeNet5 verify
```

这些目标必须显式执行。`config` 通过 FX 跟踪 `src/model.py`，相同源码
会逐字节生成相同 JSON；`make check-config` 检查已提交配置是否过期。
`export` 读取 `params/float_model.npz` 并在 manifest 中记录网络 SHA；
`verify` 同时验证浮点模型和定点模型，报告写入
`build/verification.json`。修改网络的正常顺序是：`train`、`config`、
`export`、`verify`。

硬件回归从仓库根目录执行：

```bash
make run DESIGN=cnn BACKEND=verilog WAVE=n
make run DESIGN=cnn BACKEND=chisel TOOL=mill WAVE=n
make run DESIGN=cnn BACKEND=spinal TOOL=sbt WAVE=n
```

测试对数字 0～9 各取第一张图片，将连续 int8 CHW 样本交给通用
`sw/launch.cpp`。runtime 根据网络 SHA 选择缓存，构建对应后端的
`OpenAccelNetwork`、Verilator 模型和 `libopenaccel.a`，再逐项比较
10 个 int32 logit 和最终类别。可分别执行：

```bash
make -C tests/cnn/LeNet5 rtl BACKEND=verilog
make -C tests/cnn/LeNet5 build BACKEND=chisel TOOL=mill
make -C tests/cnn/LeNet5 run BACKEND=spinal TOOL=sbt
make -C tests/cnn/LeNet5 wave BACKEND=verilog
```

首次运行前安装并校验MNIST：

```bash
python3 tests/data/download.py MNIST
```

缺少 `network.json`、manifest、任一参数或 MNIST 测试文件时，preflight
在 RTL 生成前失败。更新权重但保持网络结构不变时，静态库不会重新编译，
但启动时仍会严格检查文件大小和 SHA256。

## 参数文件

| 文件 | 格式 |
| --- | --- |
| `float_model.npz` | 无 pickle 的浮点参数 NPZ |
| `parameters.bin` | 按 tensor ID 排列、四字节对齐的 int8/uint8/int32 参数 blob |
| `manifest.json` | 每个参数 tensor 的 ID、dtype、形状、偏移、数量和完整 SHA256 |

参数流顺序及舍入、饱和规则以 `docs/LENET5_INTERFACE.md` 为准。
通用顶层、静态库、C API 和 `OAO1` 格式见 `docs/RUNTIME.md`。
`make clean` 和 `make clean-all` 不会删除下载的MNIST数据或 `params/` 中
已提交的模型工件，也不会删除 `network.json`。
