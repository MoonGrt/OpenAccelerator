# SqueezeNet

面向 CIFAR-10 的紧凑 SqueezeNet 回归网络。两个 Fire 模块分别使用 1×1
squeeze，并行的 1×1/3×3 expand 分支以及通道维 Concat，用于验证配置驱动
DAG、卷积 padding 和分支张量生命周期复用。

```text
3x32x32 -> Conv3x3(24) -> Pool
  -> Fire(12, 24+24) -> Pool
  -> Fire(16, 32+32) -> GAP -> FC10
```

```bash
make -C tests/cnn/SqueezeNet train
make -C tests/cnn/SqueezeNet config
make -C tests/cnn/SqueezeNet export
make -C tests/cnn/SqueezeNet verify
```
