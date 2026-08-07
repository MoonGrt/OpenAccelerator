# 可重构脉动阵列相关论文

本目录收集与 OpenAccel TPU“多个小阵列可独立运行，也可连接成一个大阵列”
思路最接近的公开论文。论文仅用于架构调研与对比；OpenAccel 的 RTL 是独立
实现，不复制论文中的电路或软件。

## 本地论文

### FlexSA（最接近当前 2×2 Tile 架构）

- 文件：[FlexSA-arXiv-2004.13027.pdf](FlexSA-arXiv-2004.13027.pdf)
- 标题：*FlexSA: Flexible Systolic Array Architecture for Efficient Pruned
  DNN Model Training*
- 作者：Sangkug Lym、Mattan Erez
- 版本：arXiv:2004.13027v1，2020-04-27
- 来源：https://arxiv.org/abs/2004.13027
- 许可：[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- SHA256：`fbf6be55d74985716c65f4132abf745d80b69db32212cd211aa3692d079ec93e`

FlexSA 同样以四个小型 systolic core 为一个单元，物理布局与 OpenAccel 默认
的 `2×2` Tile 网格非常接近。它支持四核协同形成大阵列、两两纵向/横向组合，
以及四核独立运行。论文第 V 节和图 7、图 8 最值得参考。

与 OpenAccel 的主要差异：FlexSA 面向训练和剪枝，采用 input-stationary
数据流，并在部分模式中跨 core 传递部分和；OpenAccel 当前采用
output-stationary，只提供所有 Tile 独立或整个网格拼接两种模式，`K` 不跨
Tile 拆分。

### SISA（独立子阵列与整阵列运行）

- 文件：[SISA-arXiv-2603.29913.pdf](SISA-arXiv-2603.29913.pdf)
- 标题：*SISA: A Scale-In Systolic Array for GEMM Acceleration*
- 作者：Luigi Altamura、Alessio Cicero、Mateo Vázquez Maceiras、Mohammad
  Ali Maleki、Pedro Trancoso
- 版本：arXiv:2603.29913v1，2026-03-31
- 来源：https://arxiv.org/abs/2603.29913
- 许可：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- SHA256：`b8868e60d971e8c774c8251b834c811bd2ed34da970cdcf1865df3c0ecfae006`

SISA 将方形阵列水平切分为多个 slab。slab 可以独立调度以并行处理小型或
狭长 GEMM，也可以恢复为完整阵列处理大 GEMM，与 OpenAccel 的“独立/拼接”
目标一致。

与 OpenAccel 的主要差异：SISA 是一维水平切分，重点针对 LLM 中的 skewed
matrix；OpenAccel 使用可在生成时设置行列数的二维 Tile 网格，并给每个 Tile
保留独立 ready/valid lane。

## 只提供链接的相关论文

以下论文很有参考价值，但其公开版本没有给出允许本仓库再分发 PDF 的开放
许可，因此这里只保留官方链接：

- [Planaria: Dynamic Architecture Fission for Spatial Multi-Tenant
  Acceleration of Deep Neural Networks](https://research.nvidia.com/publication/2020-07_planaria-dynamic-architecture-fission-spatial-multi-tenant-acceleration-deep)
  （MICRO 2020）：将单体阵列拆成多个可动态组合的全功能子阵列，重点是
  多租户、动态 fission、片上存储和互连。
- [ReDas: A Lightweight Architecture for Supporting Fine-Grained Reshaping
  and Multiple Dataflows on Systolic Array](https://arxiv.org/abs/2302.07520)
  （IEEE TC 2024）：通过相邻 PE 的可重构 roundabout 路径实现细粒度逻辑
  形状和多种数据流；更接近“重塑单阵列”，而非多个独立 lane。

## 与 OpenAccel 的对应关系

| OpenAccel 特性 | FlexSA | SISA | Planaria | ReDas |
| --- | --- | --- | --- | --- |
| 多个小阵列独立运行 | 是 | 是 | 是 | 非主要目标 |
| 拼接/恢复为大阵列 | 是 | 是 | 是 | 逻辑重塑 |
| 二维 Tile 网格 | 2×2 四核单元 | 否，水平 slab | 多子阵列/Pod | 单阵列邻接重路由 |
| 独立事务接口 | 概念上支持并行 wave | 独立 slab 调度 | 多租户任务 | 否 |
| 当前 OpenAccel 最值得借鉴的部分 | 组合模式和跨核数据复用 | 轻量独立/整阵列切换 | 调度与资源隔离 | 灵活路由和多数据流 |

PDF 于 2026-08-15 从对应 arXiv 页面下载，未作修改。论文版权归各自作者
所有，使用和再分发须遵守上面标注的许可证。
