# HybridTransformer

面向 CIFAR-10 的紧凑 CNN/Transformer 混合回归。卷积 stem 先提取局部 RGB
特征，再由 Patch Conv 形成16个token，最后通过一个双头完整 Encoder 分类。

```text
3x32x32 -> Conv3x3(8) -> ReLU -> MaxPool2
  -> Conv4x4/4(16) -> 16 Tokens x 16
  -> Pre-LN 2-head Attention -> Residual
  -> Pre-LN FC16x32 -> GELU -> FC32x16 -> Residual
  -> Token Mean -> FC10
```

提交参数在完整CIFAR-10测试集上达到46.52%浮点准确率和43.76%定点准确率，
并包含确定性的5轮fake-quant微调结果。

```bash
make run MODEL=HybridTransformer BACKEND=spinal TOOL=mill WAVE=n
make -C tests/transformer/HybridTransformer verify
```
