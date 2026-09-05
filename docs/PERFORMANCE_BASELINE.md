# OpenAccel 性能基线

本文记录配置驱动网络执行器的可复现周期基线。它用于发现功能重构或微架构修改造成的性能回退，不代表综合后的实际频率、功耗或芯片吞吐。

## 基线配置

基线于 2026-08-31 使用 SystemVerilog 后端和 Verilator 取得：

| 配置项 | 值 |
| --- | --- |
| 后端 | `verilog` |
| Scala 工具占位 | `mill` |
| CNN 映射 | `structural` |
| Transformer 映射 | `generic` |
| MatMul 阵列 | `4×4` |
| 最大 K 分块 | `32` |
| Conv MAC lanes | `1` |
| Depthwise channel lanes | `1` |
| Activation banks | `4` |
| Parameter banks | `4` |
| 输入样本 | 每个模型 10 个确定性样本 |
| 波形 | 关闭 |

复现命令：

```bash
make benchmark MODEL=LeNet5 BACKEND=verilog TOOL=mill NETWORK_MAPPING=structural
make benchmark MODEL=DepthwiseCNN BACKEND=verilog TOOL=mill NETWORK_MAPPING=structural
make benchmark MODEL=TinyTransformer BACKEND=verilog TOOL=mill NETWORK_MAPPING=generic
make qor
```

生成的机器可读报告位于各模型的 `build/benchmark-verilog-mill.json`。`build` 目录不提交到 Git，因此本页保存用于版本比较的基准值。

## 周期与访存基线

| 模型 | RTL cycles / sample | 参数装载 cycles | MACs / sample | Activation reads | Activation writes | Parameter reads | Arena words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LeNet5 | 315,850 | 44,430 | 281,640 | 290,804 | 10,498 | 291,018 | 7,696 |
| DepthwiseCNN | 162,755 | 23,357 | 131,616 | 146,240 | 23,498 | 156,266 | 11,600 |
| TinyTransformer | 47,352 | 3,457 | 53,664 | 66,976 | 7,194 | 50,858 | 2,320 |

所有模型均通过 10 个样本的完整 logits 和分类结果逐位比较。参数装载只发生在一批推理开始前；表中的单样本推理周期不包含参数装载周期。

编译器的静态节点周期估计分别为 315,027、161,938 和 44,479 cycles。它主要描述节点计算工作量，不包含顶层输入、输出、节点切换及部分 ready/valid 控制开销，因此不能替代 RTL 实测计数器。

## CNN 融合优化结果

结构映射 ABI v6 将直接相邻且只有一个消费者的
`Conv/DepthwiseConv/PointwiseConv/Linear → Activation` 合并为一个执行节点。生产者在完成
bias 和 requantize 后直接应用 ReLU、ReLU6、LeakyReLU 或 HardSwish，不再把中间张量写回
activation storage，也不再由独立激活节点重新读取。

LeNet5 含四组融合：两个卷积后 ReLU，以及 FC1、FC2 后 ReLU。相同配置和十个回归样本的
实测结果如下：

| 指标 | 融合前 | 融合后 | 变化 |
| --- | ---: | ---: | ---: |
| RTL cycles / sample | 315,850 | 311,170 | -4,680（-1.48%） |
| 结构映射 activation storage | 11,282 words | 6,598 words | -4,684（-41.52%） |
| 融合节点对 | 0 | 4 | +4 |

Verilog、Chisel、SpinalHDL 的 `structural` 和 `shared` 两种映射均通过十个样本的完整
logits、类别和输出顺序逐位比较。这里的 storage 数值来自结构映射结果；上表基线中的
`Arena words` 来自融合前的中立 IR 生命周期分析，因此两个指标描述的阶段不同，不能直接
互相替代。RTL 执行计数器是周期收益的权威数据。

## 卷积 MAC lanes 扩展结果

结构映射 ABI v7 增加生成参数 `NETWORK_CONV_MAC_LANES=1|2|4|8`。每个卷积节点在一个
计算周期内读取连续的多个 activation/weight tap，并为每条 lane 独立处理 reduction 尾部、
padding 和 group/depthwise 通道映射；Linear 的执行路径不受此参数影响。

LeNet5 使用 SystemVerilog structural 映射的实测结果如下。所有配置均使用相同参数和十个
确定性样本，并逐项比较完整 logits 与类别：

| Conv MAC lanes | RTL cycles / sample | 相对 1 lane 减少 | 位级结果 |
| ---: | ---: | ---: | --- |
| 1 | 311,170 | 0.00% | PASS |
| 2 | 192,898 | 38.01% | PASS |
| 4 | 134,274 | 56.85% | PASS |
| 8 | 104,450 | 66.43% | PASS |

2-lane 配置还通过了 Verilog、Chisel、SpinalHDL 的 structural/shared 六种组合。物理并行度
进入 IR、结构映射和 RTL/静态库缓存键，例如 `-c2-` 与 `-c4-`，因此不同 lane 数不会错误
复用生成物。加速比不会随 lane 数线性增长，因为参数装载、池化、Linear、节点切换和输出
协议并未并行化；更高 lane 数也会增加组合乘加、存储读端口和布线开销，最终面积与频率仍需
用开源综合和目标工艺数据评价。

`make qor` 使用 Yosys `read_slang` 对可复用的 SystemVerilog `OpenAccelCnnNode` 做不绑定工艺库的
粗粒度综合。它不综合完整网络中的仿真 activation/parameter 数组，避免异步多读存储展开掩盖
compute datapath 的变化。当前结果为：

| Conv MAC lanes | RTLIL cells | Wire bits | `$mul` | `$macc_v2` | `$mux` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7,691 | 267,013 | 54 | 142 | 6,327 |
| 2 | 7,821 | 271,252 | 71 | 156 | 6,348 |
| 4 | 8,073 | 279,657 | 105 | 184 | 6,388 |
| 8 | 8,577 | 296,466 | 173 | 240 | 6,468 |

报告写入 `hw/build/qor/cnn-parallelism.json`，包含 Yosys 版本、源文件 SHA256、综合 pass 和完整
cell-type 统计。该表可以证明并行度的逻辑成本趋势，但不是标准单元面积、FPGA LUT 数或最大
频率；这些指标需要后续接入明确的 liberty/FPGA target 后才能比较。

## Depthwise channel lanes 扩展结果

结构映射 ABI v8 增加
`NETWORK_DEPTHWISE_CHANNEL_LANES=1|2|4|8`。它在一个空间坐标上并行计算多个
depthwise 输出通道；`NETWORK_CONV_MAC_LANES` 仍负责并行归约各通道的 kernel tap。
最后一组不足 lane 数时由显式 lane mask 屏蔽，并通过单写端口按通道顺序写回。

DepthwiseCNN 使用 SystemVerilog structural 映射的真实 RTL 计数器结果如下。四种配置均
逐项通过 10 个样本的全部 logits 与类别比较：

| Depthwise channel lanes | RTL cycles / sample | 相对 1 lane 减少 | 加速比 | 位级结果 |
| ---: | ---: | ---: | ---: | --- |
| 1 | 161,957 | 0.00% | 1.000× | PASS |
| 2 | 138,917 | 14.23% | 1.166× | PASS |
| 4 | 127,397 | 21.34% | 1.271× | PASS |
| 8 | 121,637 | 24.90% | 1.331× | PASS |

2-lane 配置已经通过 Verilog、Chisel、SpinalHDL 的 structural/shared 六种组合；额外的
3-channel 无训练 fixture 使用 4 lanes 验证了尾 lane 屏蔽。收益低于理想线性加速，原因是
普通卷积、激活、池化、pointwise、Linear、输出协议和串行写回不随该参数并行。更宽的 RTL
还会让 Verilator 主机仿真变慢，因此性能验收使用硬件 cycle 计数而非墙钟时间。

MobileNetBlock 含两个不同通道数的 depthwise block。相同的 SystemVerilog structural
配置从 1 lane 改为 4 lanes 后，周期由 439,272 降至 368,712，减少 16.06%（1.191×）；
两次运行的 10 个样本同样全部逐位通过。该模型包含更多 BatchNorm、pointwise、池化和
分类工作，因此整网收益小于只含一个 depthwise 层的局部理论收益。

复现命令：

```bash
for lanes in 1 2 4 8; do
  python3 scripts/benchmark.py --model DepthwiseCNN --backend verilog \
    --tool mill --mapping structural --depthwise-channel-lanes "$lanes" \
    --output "tests/cnn/DepthwiseCNN/build/benchmark-depthwise-d${lanes}.json"
done
```

`make qor` 现在同时扫描 convolution reduction lanes 和 depthwise channel lanes。报告包含
两个 lane 参数，防止不同并行维度的资源结果被混为一谈。

固定 Conv MAC lanes 为 1 时，depthwise channel lanes 的粗粒度综合趋势为：

| Depthwise channel lanes | RTLIL cells | Wire bits | `$mul` | `$macc_v2` | `$mux` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7,691 | 267,013 | 54 | 142 | 6,327 |
| 2 | 7,765 | 270,072 | 62 | 148 | 6,343 |
| 4 | 7,913 | 276,190 | 78 | 160 | 6,375 |
| 8 | 8,209 | 288,426 | 110 | 184 | 6,439 |

## int4 矩阵路径

`MatMulEngine` 现在支持生成时 `NETWORK_WEIGHT_WIDTH=8|4`。默认 4×4 物理阵列执行
16×16×16 分块矩阵乘法时，两种权重宽度均为 1,840 cycles：调度周期和传输次数没有改变，
但 int4 模式的每个 B 元素从 8 bit 降为 4 bit，因此 B 存储位数与有效 payload bit 数减半。
三后端均使用动态 signed golden 逐项验证 256 个 int32 结果；该模式的收益是权重容量和
带宽，而不是当前逐元素 ready/valid testbench 下的周期缩短。

IR ABI v10 已将这条能力接入配置驱动网络。仅包含 int4 Linear 的网络会生成 4 位 B 存储和
8×4 signed 乘法器；dense、2:4 sparse、显式 MatMul 或混合 encoding 网络使用明确的 8 位
回退。int4 fixture 在 generic、CNN structural 和 CNN shared 的 Verilog、Chisel、SpinalHDL
九种组合中均逐 logit 通过，参数流只传输 15 个 32 位存储字。生成层次检查同时验证
`matrix_weight_width=4` 与实际 RTL 的 4 位权重切片，防止数值正确但硬件悄悄退回 8 位。

`MixedPrecisionDotProduct` 进一步提供同一实例内的 dense int8 / compact int4 运行时回退，
`Sparse2of4DotProduct` 提供四权重组内两个非零权重的 canonical 编码与稠密回退。网络参数
blob 紧凑传输 2:4 fixture（20 个 32 位存储字）。IR ABI v10 的 generic 路径直接读取原始
`{pattern, value1, value0}` 存储字，每组仅执行两个乘法；三后端回归均逐位通过。CNN
structural/shared 路径尚未接入相同的跳零 Linear 调度，因此 50% MAC 减少目前只对 generic
矩阵执行路径成立。

## 指标解释

- `RTL cycles / sample` 来自运行时读取的硬件执行计数器，是性能回归的主要指标。
- `MACs / sample`、activation/parameter 访问量来自确定性 IR 静态分析，用于解释工作量和存储压力。
- `Arena words` 是生命周期复用后的 activation arena 峰值容量，不是综合后的总 SRAM bit 数。
- bank 数量是生成时硬件参数，并进入 RTL 和静态库缓存键。改变 bank 数后必须建立独立报告。
- 当前 TensorArena 采用异步多读语义；banking 已建立地址映射、容量划分和写冲突检查，但不能单独视为综合 SRAM 面积或吞吐收益。
- Verilator 的 `seconds_per_sample` 受 CPU、编译器、并行任务和主机负载影响，不作为跨机器验收条件。

## 回归规则

修改控制器、算子调度、MatMul、存储或 ready/valid 路径后，应重新运行上述三条命令，并检查：

1. 全部 logits 和类别仍与软件 golden 位级一致；
2. 周期变化能够由实现修改解释；
3. 参数、activation 和阵列配置出现在报告及缓存键中；
4. 紧接着再次运行同一命令时，报告中的 `cache.rtl_reused` 与 `cache.library_reused` 均为 `true`；
5. 若有预期优化，同时记录优化前后周期以及综合面积、频率和存储资源，不能只报告仿真墙钟时间。
