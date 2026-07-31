# 标准 LeNet-5 软件模型

本目录保存 OpenAccel CNN 使用的软件参考模型、MNIST 数据、训练工具和
定点参数。顶层 `make run` 只读取已经提交的参数，不会自动
安装 Python 依赖、下载数据或重新训练模型。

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
| `src/model.py` | PyTorch 网络定义和安全 NPZ 读写 |
| `src/train.py` | 确定性浮点训练 |
| `src/export.py` | 校准并导出 int8 权重、int32 bias 和移位量 |
| `src/fixed.py` | NumPy 位精确定点推理模型 |
| `src/mnist.py` | MNIST IDX 数据读取 |
| `src/verify.py` | 在完整 10000 张 MNIST 测试集上验证精度 |
| `params/` | 已提交的浮点模型、定点参数及 manifest |
| `dataset/MNIST/` | 仓库自带的 MNIST IDX 数据 |

## 使用方法

训练和全量软件验证需要 NumPy 与 PyTorch：

```bash
python3 -m pip install -r sw/cnn/LeNet5/requirements.txt

make -C sw/cnn/LeNet5 train
make -C sw/cnn/LeNet5 export
make -C sw/cnn/LeNet5 verify
```

三个目标也可独立执行。`export` 读取 `params/float_model.npz`，`verify`
同时验证浮点模型和已经导出的定点模型。验证报告写入
`build/verification.json`。

硬件回归从仓库根目录执行：

```bash
make run DESIGN=cnn BACKEND=verilog WAVE=n
make run DESIGN=cnn BACKEND=chisel TOOL=mill WAVE=n
make run DESIGN=cnn BACKEND=spinal TOOL=sbt WAVE=n
```

共享 C++ 驱动读取 `params/` 和 MNIST 测试集，对数字 0～9 各选一张
图片，逐项比较硬件输出的 10 个 int32 logit 和最终类别。

## 参数文件

| 文件 | 格式 |
| --- | --- |
| `float_model.npz` | 无 pickle 的浮点参数 NPZ |
| `kernels.bin` | 2550 个 signed int8，Conv1 后接 Conv2 |
| `weights.bin` | 41640 个 signed int8，依次为 FC1、FC2、FC3 |
| `biases.bin` | 236 个 little-endian signed int32 |
| `shifts.bin` | Conv1、Conv2、FC1、FC2 的4个右移量 |
| `manifest.json` | 形状、顺序、精度、量化参数和 SHA256 |

参数流顺序及舍入、饱和规则以 `docs/LENET5_INTERFACE.md` 为准。
`make clean` 和 `make clean-all` 不会删除 MNIST 数据或 `params/` 中已提交
的模型工件。
