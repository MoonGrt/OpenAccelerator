
# CNN

## 📌 卷积输出

对于输入大小 $W \times H \times C$ （宽、高、通道），卷积输出大小为：

$$
\text{Output Size} = \left\lfloor \frac{(W - F + 2P)}{S} \right\rfloor + 1
$$

* $F$：卷积核大小（filter size）
* $P$：padding（在输入边缘补零的宽度）
* $S$：stride（卷积窗口移动的步长）
* $W, H$：输入宽、高

通道数由 **卷积核个数** 决定。

## 🎯 例子：输入 28x28x3, filter=3x3

| Padding | Stride | 输出大小    |
| ------- | ------ | ------- |
| 0       | 1      | 26×26×8 |
| 1       | 1      | 28×28×8 |
| 1       | 2      | 14×14×8 |
| 0       | 2      | 13×13×8 |

## 配置网络的硬件映射

`tests/cnn/*/network.json` 先被校验并转换成与语言无关的 IR。CNN 映射器随后
生成静态张量边、依赖关系和算子实例，而不是把 opcode 表交给一个全局
`node_index` 循环解释执行。

- `NETWORK_MAPPING=structural`（默认）：每个节点拥有独立实例，例如
  `u_n00_conv1`、`u_n01_relu1`。无资源冲突的分支可以同时执行。
- `NETWORK_MAPPING=shared`：同类节点共享一个引擎，如
  `u_shared_convolution`。每类引擎按最低节点 ID 仲裁，不同类型仍可并行。
- Flatten、Reshape 和 Identity 是零复制视图；输出沿用输入张量存储。
- SystemVerilog 的结构化 Linear 节点当前使用本后端 `MatMulEngine` 分块执行；
  Chisel 和 SpinalHDL 当前使用各节点/算子族独立的位精确迭代 MAC。三后端结果一致，
  Scala Linear 接入脉动阵列属于 `docs/plan.md` 阶段 4。
- 每次只接收一个完整样本；参数在多次推理间保持，复位后需要重新装载。

两种模式的 `OpenAccelNetwork` 外部端口、`parameters.bin`、manifest、静态库和
launcher 完全相同。映射模式及映射 ABI 会进入构建缓存键：

```bash
make run MODEL=LeNet5 BACKEND=verilog NETWORK_MAPPING=structural WAVE=n
make run MODEL=LeNet5 BACKEND=verilog NETWORK_MAPPING=shared WAVE=n
```

Transformer 含注意力 DAG、残差和张量换位，继续使用 `generic` DAG 执行器，
不会读取 CNN 的映射选项。

## 卷积并行度

`NETWORK_CONV_MAC_LANES` 控制每个卷积节点每周期并行计算的 reduction tap 数，支持
`1`、`2`、`4`、`8`，默认 `1`。该值是生成时物理参数，不是运行时网络参数：

```bash
make run MODEL=LeNet5 BACKEND=verilog NETWORK_CONV_MAC_LANES=4
```

每条 lane 拥有独立的 activation/weight 读取地址，并对 padding 和最后不足 lane 数的 tap
独立屏蔽。该参数同时进入缓存键；切换 lane 数会生成新的 RTL 和静态库，而仅更新参数内容
不会触发 RTL 重建。lane 越多通常周期越少，但乘法器、读端口和组合加法链也随之增加。

`NETWORK_DEPTHWISE_CHANNEL_LANES` 专门控制 depthwise convolution 在同一空间坐标上
并行计算的输出通道数，同样支持 `1`、`2`、`4`、`8`，默认 `1`：

```bash
make run MODEL=DepthwiseCNN BACKEND=verilog \
  NETWORK_DEPTHWISE_CHANNEL_LANES=4
```

该并行度与 `NETWORK_CONV_MAC_LANES` 正交：前者沿输出通道展开，后者沿单通道的
kernel tap 展开。输出通道数不能整除 lane 数时，最后一组使用 lane mask 屏蔽无效通道；
有效结果仍按 CHW 布局写回。当前 TensorArena 每个引擎只有一个写端口，因此多个 lane
计算完成后会按最低通道编号串行写回，这保证 structural/shared 和三后端的结果顺序一致。
该选项只影响 CNN 结构映射；Transformer generic 路径固定按 `1` 处理，并复用原缓存。
