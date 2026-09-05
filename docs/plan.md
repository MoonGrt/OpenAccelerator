# OpenAccel 开发计划

本文档根据 2026-09-03 的仓库状态制定，用于安排后续实现、验证和发布工作。
计划以配置驱动的定点神经网络加速为主线，保持 SystemVerilog、Chisel、SpinalHDL
三套后端原生实现和事务级、数值级等价。

## 1. 项目定位

OpenAccel 将静态神经网络描述编译为可仿真的硬件实现：

```mermaid
flowchart LR
    Model[PyTorch 模型] --> JSON[network.json]
    JSON --> Schema[Schema v2 校验]
    Schema --> IR[中立 IR]
    IR --> Mapping{网络类型与映射}
    Mapping -->|CNN structural| Structural[每节点独立组件]
    Mapping -->|CNN shared| Shared[同类算子共享引擎]
    Mapping -->|Transformer| Generic[通用 DAG 调度器]
    Structural --> RTL[三种原生 RTL 后端]
    Shared --> RTL
    Generic --> RTL
    RTL --> Library[Verilator 静态库]
    Library --> Runtime[C API / openaccel-launch]
```

长期遵循以下原则：

1. 三种 HDL 后端不得读取、包装或复制其他后端的源码和生成 RTL。
2. 后端之间只共享 schema、IR 语义、数值规范、测试向量、C++ testbench 和构建规则。
3. `network.json` 描述网络语义，IR 负责 shape、参数绑定、生命周期和硬件调度信息。
4. CNN 默认采用结构化映射；Transformer 保留能够表达分支和残差的通用 DAG 执行路径。
5. 所有流接口遵循 ready/valid，并在 `valid && !ready` 时保持 payload 稳定。
6. 网络结构或硬件配置变化才重建 RTL；仅参数内容变化不得重编译 RTL。
7. 普通 `make run` 不训练、不联网，默认运行 LeNet5 位精确回归。
8. 可拼接脉动阵列作为独立硬件组件维护，不提供直接 TPU 顶层或 Kconfig 设计切换。

## 2. 当前基线

### 2.1 软件与编译器

- schema v2；
- Opcode ABI v7；
- IR ABI v10；
- CNN structure ABI v9；
- 单一 opcode 注册表及三后端生成定义；
- 参数 manifest、统一 `parameters.bin`、完整 SHA-256 校验；
- NumPy 位精确 golden、Verilator runtime、稳定 C API 和 `openaccel-launch`；
- 构建缓存由网络摘要、ABI、后端、工具、映射方式、硬件参数和 trace 模式隔离。

### 2.2 网络与映射

仓库当前注册七个训练网络：

| 类别 | 模型 | 主要覆盖 |
| --- | --- | --- |
| CNN | LeNet5 | 标准卷积、池化、全连接和默认回归 |
| CNN | DepthwiseCNN | depthwise、pointwise、HardSwish |
| CNN | SqueezeNet | 分支、Concat 和张量多消费者 |
| CNN | ResidualCNN | 残差 Add 和 tensor 生命周期 |
| CNN | MobileNetBlock | BatchNorm 和可分离卷积 |
| Transformer | TinyTransformer | 两头 Pre-LN Encoder |
| Transformer | HybridTransformer | CIFAR-10 CNN/Transformer 混合图 |

CNN 支持 `structural` 和 `shared` 两种映射；Transformer 使用 `generic` DAG 调度器。
所有网络统一生成 `OpenAccelNetwork`，通过参数流、输入流、score 流和 class 流连接 runtime。

### 2.3 三后端与组件

- SystemVerilog、Chisel、SpinalHDL 具有一致的源码层次和独立实现；
- Chisel、SpinalHDL 同时支持 Mill 与 sbt；
- 已包含卷积、激活、池化、归一化、归约、张量操作、参数存储、张量存储和流控组件；
- `MatMulEngine` 使用同后端 `SystolicArray`；
- 独立的 `TiledSystolicArray` 支持生成时 tile/grid 配置、运行时有效矩阵尺寸和 tile 拼接；
- Kconfig 只配置网络矩阵阵列、CNN 并行度、存储 bank、映射方式、后端、Scala 工具和波形。

### 2.4 低比特与稀疏状态

| 能力 | Generic | CNN structural | CNN shared |
| --- | --- | --- | --- |
| dense int8 | 已完成 | 已完成 | 已完成 |
| packed int4 参数传输 | 已完成 | 已完成 | 已完成 |
| 原生 int4 乘法通路 | 已完成 | 已完成 | 已完成 |
| canonical 2:4 参数传输 | 已完成 | 已完成 | 已完成 |
| 2:4 每组仅执行两个乘法 | 已完成 | 待完成 | 待完成 |

`ParameterStore` 已在三后端提供逻辑解码读取和 32 位原始存储字读取。generic
`MatMulEngine` 已直接消费 `{pattern, value1, value0}` 稀疏组，并按每四个逻辑权重执行两个
signed MAC。CNN 两种映射仍需把相同稀疏数据通路接入各自 Linear 节点或共享 Linear 引擎。

## 3. 当前范围

本路线图包含：

- batch=1、静态 shape、定点推理；
- CNN 结构化/共享映射和 Transformer 静态 DAG 执行；
- int8、packed int4、canonical 2:4 sparse int8 权重；
- Verilator 主机仿真、静态库和 C API；
- 三后端可复用神经网络组件及组件级回归；
- 构建缓存、格式检查、lint、CI 和性能/QoR 报告。

暂不包含：

- AXI、DMA、PCIe、片外内存控制器、Linux 驱动和 FPGA 板级部署；
- 浮点计算、训练硬件和反向传播；
- 动态 shape、动态 batch、decoder、动态 KV cache 和生成式文本运行时；
- 自动跨设备切分和多芯片互联。

## 4. 里程碑

### M0：冻结当前功能基线

优先级：P0。

目标：在继续修改稀疏和存储路径之前，形成可复现的功能与性能基线。

任务：

1. 更新 Runtime、Transformer、组件、性能和 README 中的 IR ABI 为 v10。
2. 修正文档中的模型数量、命令、缓存键和映射状态。
3. 固化七个训练模型的 logits、类别、结果文件 SHA 和 RTL 周期。
4. 固化 int8、int4、2:4 fixture 的参数握手数、乘法数和推理周期。
5. 检查 `make run` 第二次执行不会重新生成 RTL 或重编译 Verilator 模型。
6. 检查 `make wave` 只打开已有 VCD；缺少文件时提示先使用 `WAVE=y make run`。
7. 运行格式、lint、Markdown 链接、后端隔离和工作区差异检查。

退出条件：

- LeNet5 structural 与 TinyTransformer generic 在三个后端逐 logit 一致；
- Chisel、SpinalHDL 至少各有一次 Mill 完整回归和 sbt RTL 生成 smoke；
- 文档不再引用旧 ABI、旧目录或直接 TPU 入口；
- 增量构建检查确认 RTL 和静态库均被复用。

### M1：完成 CNN 2:4 稀疏计算闭环

优先级：P0。

目标：让 CNN structural/shared 不仅压缩参数，也真实跳过零权重乘法。

任务：

1. 在三后端 CNN Linear 节点中接入 `ParameterStore` 原始稀疏组输出。
2. 由 canonical pattern 选择两项 activation，并读取两个 signed int8 非零权重。
3. 每个 K=4 分组只执行两个乘法；不得先展开成四个 dense 权重。
4. structural 模式按节点 encoding 生成 dense/int4/sparse Linear 实例。
5. shared 模式仅在共享节点 encoding 兼容时选择专用引擎；混合网络使用明确且可报告的回退。
6. 保证 K 分块按四元素边界对齐，并拒绝非法 pattern、非法尾组和参数超量。
7. 扩展 RTL 层次检查，证明 sparse fixture 实际选择稀疏实现。

退出条件：

- generic、structural、shared 的 2:4 fixture 在三个后端逐位通过；
- 六种 canonical pattern、负值、边界值、reset 和反压均被覆盖；
- 稀疏路径乘法数量相对 dense 路径减少约 50%；
- dense int8 和 packed int4 回归结果不变。

### M2：构建与仿真性能收口

优先级：P1。

目标：缩短日常迭代时间，并确保缓存行为可预测。

任务：

1. 根构建直接通过 `$(shell nproc)` 获取默认并行度，并把 GNU Make jobserver 传递给递归构建。
2. Chisel/Spinal 网络生成只编译 elaboration 必需源码，组件测试使用独立模块缓存。
3. 将 Verilator 模型、runtime wrapper 和 launcher 分对象编译，减少局部修改造成的全量重编译。
4. 明确生成 RTL、Verilator C++、对象文件、静态库和运行结果的依赖关系。
5. 参数 blob、输入样本或 expected 变化只重跑必要的准备/推理步骤。
6. 为冷构建、热构建、单参数变化、单 C++ 变化和单 HDL 变化记录耗时。
7. 控制仿真日志与 VCD：非 trace 构建不得包含波形代码，性能回归默认关闭 VCD。

退出条件：

- 无变化的第二次 `make run` 不生成 RTL、不运行 Verilator codegen、不重编译对象；
- 只修改参数不重建 RTL/静态库；
- 构建报告区分生成、Scala、Verilator、链接、准备和推理耗时；
- `clean` 与 `clean-all` 的删除范围准确且不删除模型工件或数据下载说明。

### M3：存储体系与硬件执行效率

优先级：P1。

目标：将当前便于仿真的多读异步存储逐步转换为适合综合的结构，并提高计算利用率。

任务：

1. 定义固定读延迟的同步 `TensorArena` 和 `ParameterStore` 接口。
2. 为矩阵、卷积、归一化和稀疏 Linear 增加 activation/parameter 预取缓冲。
3. 保留异步实现作为功能参考，通过生成参数选择实验性同步实现。
4. 报告 activation/parameter bank 冲突、读取等待和阵列空闲周期。
5. 分离 Linear 与 Attention MatMul 的阵列配置，避免单一尺寸约束所有工作负载。
6. 评估卷积 MAC lanes、depthwise channel lanes、bank 数和阵列尺寸的面积/周期权衡。
7. 将 QoR 流程接入固定 FPGA target 或 liberty，输出面积、RAM、频率和吞吐。

退出条件：

- 同步存储实现与参考实现位级一致；
- 每项性能优化都有优化前后 RTL 周期和资源报告；
- 增加并行度后的收益与存储瓶颈可以由计数器解释；
- 不使用主机仿真墙钟时间代替硬件周期评价。

### M4：组件覆盖与网络代表性

优先级：P1/P2。

目标：以最少的代表网络和 fixture 覆盖公共算子、分支和边界 shape。

任务：

1. 为公共组件统一 tensor-memory core 与 ready/valid stream wrapper 两层接口。
2. 为每个组件补齐参数、端口、量化、舍入、饱和、反压和 reset 文档。
3. 建立无需训练的 `ComponentGraph`，静态覆盖所有 schema opcode 和边界 shape。
4. 增加多层 `TinyViTBlock`，覆盖重复 Attention/FFN、残差和 tensor 生命周期复用。
5. 保留 TextEncoder fixture 验证 Embedding、Gather、RoPE 和 MaskedSoftmax。
6. KV buffer 暂时只作为组件测试；静态 Encoder DAG 不伪装成动态 KV-cache 网络。
7. 新组件必须同时拥有三后端原生实现、软件 golden 和至少一个硬件回归。

退出条件：

- 每个 opcode 至少有编译器测试、NumPy golden 和 RTL 测试；
- 每个公开组件在三个后端中接口、数值和握手语义一致；
- `ComponentGraph` 在三个后端逐项一致；
- 新网络明确增加覆盖，不添加仅改变名称或宽度的重复示例。

### M5：接口稳定与发布候选

优先级：P2。

目标：形成外部用户能够离线复现、链接和扩展的版本化发布。

任务：

1. 锁定 Python、C/C++、Java、Scala、Chisel、SpinalHDL、Mill、sbt、Verilator 和 Yosys 版本。
2. 发布 JSON Schema、opcode 注册表、IR ABI、structure ABI 和 C header 的版本说明。
3. 说明哪些变化需要重新导出参数、生成 IR、生成 RTL或重新链接静态库。
4. 提供最小 C runtime 示例和三后端最小组件实例化示例。
5. 为 ready/valid、地址范围、参数计数和完成时序增加断言及代表性形式检查。
6. 建立 PR 快速矩阵、夜间完整矩阵和手动 QoR 矩阵。
7. 发布变更日志、已知限制、复现命令和结果 SHA。

退出条件：

- 全新 clone 在锁定环境中可离线运行已提交模型；
- 外部 C 示例仅包含公共头文件即可链接 `libopenaccel.a`；
- 三后端、CNN 双映射、Mill/sbt、trace/non-trace 和清理语义全部通过；
- 文档中的公共命令至少被一条 CI 路径真实执行。

## 5. 近期执行队列

| 顺序 | 工作项 | 状态 | 产出 |
| ---: | --- | --- | --- |
| 1 | generic 2:4 稀疏 MatMul | 已完成 | 三后端每组两个乘法及位级回归 |
| 2 | CNN structural 2:4 Linear | 进行中 | 每节点选择稀疏 Linear，不展开 dense 权重 |
| 3 | CNN shared 2:4 Linear | 待开始 | 兼容 encoding 的共享稀疏引擎和明确回退 |
| 4 | 稀疏层次与性能断言 | 待开始 | RTL 选择检查、MAC 数和周期比较 |
| 5 | dense/int4 全量回归 | 待开始 | 三后端无数值退化证明 |
| 6 | ABI v10 文档收口 | 已完成 | README、Runtime、Transformer、性能文档同步 |
| 7 | 增量构建基线 | 待开始 | 冷/热构建和依赖变化报告 |
| 8 | 同步存储与预取原型 | 待开始 | 可综合存储路径和 bank conflict 指标 |
| 9 | ComponentGraph | 待开始 | 全 opcode 无训练端到端 fixture |
| 10 | 发布矩阵 | 待开始 | 锁定工具链、分层 CI 和外部示例 |

## 6. 验证矩阵

### 6.1 日常快速检查

```bash
make format-check
make lint
make unit BACKEND=verilog
make run MODEL=LeNet5 BACKEND=verilog NETWORK_MAPPING=structural WAVE=n
python3 scripts/check_backend_isolation.py
python3 scripts/check_markdown_links.py
git diff --check
```

### 6.2 网络执行器改动

| 路径 | 快速回归 | 完整回归 |
| --- | --- | --- |
| CNN structural | LeNet5、component fixture | 五个 CNN 模型、int4、2:4、per-channel |
| CNN shared | LeNet5、component fixture | 五个 CNN 模型、int4、2:4、per-channel |
| Transformer generic | TinyTransformer | HybridTransformer、TextEncoder、Embedding/Gather fixture |

所有网络都必须比较完整 int32 logits、输出顺序和最终类别，而不是只比较分类是否正确。

### 6.3 三后端矩阵

- SystemVerilog：lint、组件、网络和 runtime 完整运行；
- Chisel：Mill 完整运行，sbt 至少生成 RTL；
- SpinalHDL：Mill 完整运行，sbt 至少生成 RTL；
- 默认 `4×4×K32` 以及一套非对称阵列参数；
- CNN structural/shared；
- trace/non-trace；
- dense int8、packed int4、canonical 2:4 sparse；
- 正常流、输出反压、连续样本和 reset。

### 6.4 发布前完整检查

```bash
make check BACKEND=verilog
make networks BACKEND=verilog WAVE=n
make networks-all TOOL=mill WAVE=n
make components-all TOOL=mill
make cache-check MODEL=LeNet5 BACKEND=verilog
python3 scripts/check_model_baselines.py
```

此外还需执行 Chisel/SpinalHDL 的 sbt smoke、独立 MatMulEngine、TiledSystolicArray、
manifest/SHA 拒绝路径、VCD 打开流程以及 `clean`/`clean-all` 检查。

## 7. 风险与控制

| 风险 | 控制措施 |
| --- | --- |
| 三后端行为逐渐分叉 | 冻结公共数值规范，使用同一 testbench 和 golden 验证三份原生实现 |
| generic 控制器继续膨胀 | 算术下沉到 Node/Engine，控制器只保留调度、地址和握手 |
| int4/2:4 只压缩工件而未减少硬件工作 | 强制报告存储字、参数握手、实际乘法数、RTL 周期和生成层次 |
| shared 模式混合 encoding 语义不清 | 编译期检查共享节点兼容性，并在报告中明确专用路径或 dense 回退 |
| 异步多读存储难以综合 | 分阶段引入同步读、预取和显式 bank 端口，保留功能参考实现 |
| 配置组合造成 CI 时间过长 | PR 运行代表组合，夜间覆盖三后端、两映射、两 Scala 工具和边界参数 |
| 缓存错误复用 | 将所有影响 RTL 的 ABI 和硬件参数纳入键，并自动验证增量行为 |
| 文档和实现不同步 | 文档记录当前 ABI；公共命令、模型注册和链接由 CI 检查 |

## 8. 完成定义

任一功能只有同时满足以下条件才算完成：

1. 接口、shape、layout、dtype、量化、舍入、饱和、握手和 reset 规则已文档化；
2. SystemVerilog、Chisel、SpinalHDL 均有独立原生实现；
3. 软件 golden、组件测试和至少一个端到端 fixture 覆盖正常与边界情况；
4. 三后端输出位级一致，反压时 payload 稳定；
5. dense 兼容路径和已有模型无回归；
6. 格式、lint、后端隔离、Markdown 链接和增量构建检查通过；
7. 性能功能同时提供 RTL 周期和资源证据；
8. README、接口文档、性能基线和本计划同步更新。

## 9. 计划维护

- 每完成一个里程碑，就在本文件记录状态、结果和可复现命令。
- ABI 变化必须记录迁移方式和缓存失效范围。
- 新模型必须说明它增加的组件或图结构覆盖。
- 性能优化必须保存优化前基线，并提供机器可读报告或确定性复现命令。
- 系统级 AXI、DMA、FPGA 或驱动工作若重新进入范围，应建立独立路线图。
