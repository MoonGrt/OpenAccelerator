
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
- Linear 节点实例化所选后端自己的 `MatMulEngine` 和 `SystolicArray`，并按
  `NETWORK_ARRAY_M/N/MAX_K` 自动切分输出列及 K 方向部分和。
- 每次只接收一个完整样本；参数在多次推理间保持，复位后需要重新装载。

两种模式的 `OpenAccelNetwork` 外部端口、`parameters.bin`、manifest、静态库和
launcher 完全相同。映射模式及映射 ABI 会进入构建缓存键：

```bash
make run MODEL=LeNet5 BACKEND=verilog NETWORK_MAPPING=structural WAVE=n
make run MODEL=LeNet5 BACKEND=verilog NETWORK_MAPPING=shared WAVE=n
```

Transformer 含注意力 DAG、残差和张量换位，继续使用 `generic` DAG 执行器，
不会读取 CNN 的映射选项。
