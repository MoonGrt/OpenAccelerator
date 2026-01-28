# Accelerator Architecture

```
accelerator/
├── src/                      # 核心代码
│   ├── config/               # 全局参数与类型系统
│   │   ├── DataTypeConfig    # INT8 / FP16 / BF16 / FP32
│   │   ├── TensorConfig      # shape / stride / layout
│   │   ├── TileConfig        # tile 行列 / 并行度
│   │   ├── ArrayConfig       # systolic / simd 参数
│   │   ├── MemoryConfig      # SRAM size / bank / port
│   │   ├── InterconnectConfig
│   │   ├── AcceleratorConfig
│   ├── compute/              # 算力核心
│   │   ├── primitive/        # 最小算力原语
│   │   │   ├── MAC
│   │   │   ├── Adder
│   │   │   ├── Multiplier
│   │   │   ├── Shifter
│   │   │   ├── Comparator
│   │   │   └── Activation
│   │   ├── tile/             # 可复制计算砖块
│   │   │   ├── ComputeTile   # 抽象基类 / trait
│   │   │   ├── GEMMTile
│   │   │   ├── ConvTile
│   │   │   ├── VectorTile
│   │   │   ├── ReduceTile    # sum / max / mean
│   │   │   └── TileIO
│   │   └── array/            # 结构级算力
│   │       ├── SystolicArray
│   │       ├── SIMDArray
│   │       ├── VectorEngine
│   │       └── TensorCoreLike
│   ├── memory/               # 存储系统
│   │   ├── local/            # 基础本地存储
│   │   │   ├── RegisterFile
│   │   │   ├── Scratchpad
│   │   │   ├── FIFO
│   │   │   ├── LineBuffer
│   │   │   └── WindowBuffer
│   │   ├── structured/       # 算子友好 Buffer
│   │   │   ├── MatrixBuffer
│   │   │   ├── TensorBuffer
│   │   │   ├── TileBuffer
│   │   │   └── PingPongBuffer
│   │   └── controller/       # 数据搬运与调度
│   │       ├── DMA
│   │       ├── Prefetcher
│   │       ├── StrideLoader
│   │       ├── ScatterGather
│   │       └── MemoryScheduler
│   ├── interconnect/         # 模块互连
│   │   ├── Crossbar
│   │   ├── NoC
│   │   ├── Mesh
│   │   ├── Ring
│   │   └── StreamSwitch
│   ├── control/              # 控制与调度
│   │   ├── Controller
│   │   ├── FSMController
│   │   ├── MicroOp
│   │   ├── MicroOpSequencer
│   │   ├── InstructionDecoder
│   │   └── Scheduler
│   ├── operators/            # 高层算子模板
│   │   ├── common/
│   │   │   ├── Activation
│   │   │   ├── Elementwise
│   │   │   ├── Reduce
│   │   │   └── ResidualAdd
│   │   ├── cnn/
│   │   │   ├── Convolution
│   │   │   ├── DepthwiseConv
│   │   │   ├── PointwiseConv
│   │   │   ├── Pool
│   │   │   ├── BatchNorm
│   │   │   ├── Quantizer
│   │   │   ├── Fullconnect
│   │   │   └── CNN
│   │   └── transformer/
│   │       ├── QKVProject
│   │       ├── QKMultiply
│   │       ├── Softmax
│   │       ├── Attention
│   │       ├── FeedForward
│   │       ├── LayerNorm
│   │       └── Transformer
│   ├── io/                   # 外部接口
│   │   ├── AXI
│   │   ├── AXIStream
│   │   ├── TileLink
│   │   └── HostInterface
│   ├── top/                  # 系统集成
│   │   ├── AcceleratorTop
│   │   ├── TileCluster
│   │   ├── ComputeSubsystem
│   │   ├── MemorySubsystem
│   │   └── SoCWrapper
│   └── utils/                # 通用工具
│       ├── Counter
│       ├── Arbiter
│       ├── Pipeline
│       ├── LatencyBuffer
│       └── Debug
└── test/                     # 测试
    ├── unit/
    │   ├── ComputeTileSpec
    │   ├── GEMMSpec
    │   └── DMASpec
    └── system/
        ├── CNNAcceleratorSpec
        └── TransformerSpec
```
