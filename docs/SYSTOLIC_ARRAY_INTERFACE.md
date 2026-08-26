# 两层可配置拼接脉动阵列接口

![两层可配置脉动阵列框图](systolic-array-block-diagram.svg)

默认 `2×2` tile 网格、每个 tile 为 `4×4 PE` 的纯阵列结构如下：

![2×2 tile 网格与 4×4 PE 脉动阵列](images/systolic-array-2x2-4x4.svg)

与该独立/拼接架构相关的论文和差异对比见
[可重构脉动阵列论文索引](paper/README.md)。

三种 HDL 后端分别独立实现相同的有符号矩阵乘法阵列，使用共享的 `clk`
和高有效同步 `reset`。

## 两层生成配置

第一层配置单个脉动阵列 tile：

- `ARRAY_TILE_M`：每个 tile 的 PE 行数，默认 4。
- `ARRAY_TILE_N`：每个 tile 的 PE 列数，默认 4。
- `ARRAY_MAX_K`：最大归约深度，默认 32。

第二层配置 tile 网格：

- `ARRAY_GRID_M`：tile 网格行数，默认 2。
- `ARRAY_GRID_N`：tile 网格列数，默认 2。

因此生成出的物理阵列包含 `ARRAY_GRID_M*ARRAY_GRID_N` 个 tile，全部拼接时
物理上限为：

```text
MAX_M = ARRAY_TILE_M * ARRAY_GRID_M
MAX_N = ARRAY_TILE_N * ARRAY_GRID_N
MAX_K = ARRAY_MAX_K
```

例如 `TILE=4×4, GRID=3×2` 会生成 6 个 tile，独立模式可同时执行
6 个任务，拼接模式形成一个 12×8 的连续脉动阵列。

## 两种运行模式

- 独立模式（`cfg_join=0`）：每条有效 lane 独立控制一个 tile，每个事务
  满足 `M<=ARRAY_TILE_M`、`N<=ARRAY_TILE_N`、`K<=ARRAY_MAX_K`。
- 拼接模式（lane0 的 `cfg_join=1`）：lane0 独占整个生成网格，支持
  `M<=MAX_M`、`N<=MAX_N`、`K<=MAX_K`；其余 lane 的 ready/valid 关闭。

tile 使用行优先编号：

```text
tile0                tile1              ... tile(GRID_N-1)
  |                    |                           |
tile(GRID_N)       tile(GRID_N+1)       ...
  |                    |                           |
 ...                  ...                         ...
```

A 沿同一 tile 行向右跨边界传播，B 沿同一 tile 列向下跨边界传播。

## Lane 接口

lane0 使用无前缀端口，其他 lane 使用 `tile1_`～`tile15_` 前缀。顶层保留
16 套稳定端口以避免不同生成参数改变外部端口集合；只有编号小于
`ARRAY_GRID_M*ARRAY_GRID_N` 的 lane 有效，未实例化 lane 的 ready、valid 和
输出数据固定为零。

| lane0 端口 | tile lane 对应端口 | 宽度 | 含义 |
| --- | --- | ---: | --- |
| `cfg_valid/cfg_ready` | `tileX_cfg_valid/ready` | 1/1 | 配置事务 |
| `cfg_m/cfg_n/cfg_k` | `tileX_cfg_m/n/k` | 6/6/6 | 运行时 M、N、K |
| `a_valid/a_ready/a_data` | `tileX_a_valid/ready/data` | 1/1/8 | A 输入流 |
| `b_valid/b_ready/b_data` | `tileX_b_valid/ready/data` | 1/1/8 | B 输入流 |
| `start_valid/start_ready` | `tileX_start_valid/ready` | 1/1 | 启动 |
| `c_valid/c_ready/c_data` | `tileX_c_valid/ready/data` | 1/1/32 | C 输出流 |

`cfg_join` 只属于 lane0。配置仅在相关 tile 处于加载状态且尚未接收 A/B
数据时握手。lane0 申请拼接时，所有已生成 tile 必须空闲且没有部分装载
的数据。非法的零维度或超上限配置不会握手。

拼接事务完成后配置继续有效。要退出拼接模式，lane0 在整个网格空闲时
提交一次 `cfg_join=0` 的合法配置；其余 lane 随后需要重新配置。

## 数据顺序与算术

A 紧凑传输 `M*K` 个 signed int8，按行优先；B 紧凑传输 `K*N` 个
signed int8，按行优先。两条输入流可以交错，B 在装载时转置保存。
仅当两矩阵均完整时 `start_ready` 才有效。

C 输出 `M*N` 个 signed int32，按行优先。输出计数器只在 ready/valid
握手时推进，因此反压期间 `c_valid` 和 `c_data` 保持稳定。乘法为
signed int8×int8，并在 signed int32 累加器中累加。

拼接装载时，A 的全局行映射到对应 tile 行的最左 tile，B 的全局列映射
到对应 tile 列的最上 tile。全局行列错拍与固定边界连接让整个网格等价于
一个连续的 output-stationary 阵列。K 不在 tile 间拆分，不需要合并部分和。

## SystolicArray 边界

每个 `SystolicArray` 固定提供每行的 `a_right/a_valid_right`、每列的
`b_bottom/b_valid_bottom` 和全部 PE 的 `result`。生成参数
`EXPORT_BOUNDARY` 为 1 时输出边界寄存传播结果，为 0 时边界数据和 valid
固定为零。仅当生成的 tile 网格包含多个 tile 时才启用该参数；
`ARRAY_GRID_M=1` 且 `ARRAY_GRID_N=1` 时自动关闭边界导出。

## 构建

该组件不属于顶层 Kconfig。通过独立的 `hw/common` 组件测试入口选择后端并
临时覆盖生成参数：

```bash
make -C hw/common systolic-array BACKEND=spinal TOOL=mill \
  ARRAY_TILE_M=4 ARRAY_TILE_N=4 \
  ARRAY_GRID_M=3 ARRAY_GRID_N=2 ARRAY_MAX_K=32
```

RTL 和 Verilator 缓存键为
`tm<TILE_M>tn<TILE_N>gm<GRID_M>gn<GRID_N>k<MAX_K>`。不同 tile、网格、
K 上限及 trace/non-trace 构建不会错误复用缓存。Chisel、SpinalHDL 和
SystemVerilog 只共享本接口规范与 C++ Verilator 驱动，不读取其他后端的
源码或生成 RTL。
