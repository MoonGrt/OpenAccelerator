# MicroTransformer

面向 MNIST 的极窄完整 Pre-Norm Transformer Encoder。相比 TinyTransformer，
它将 token 宽度降为8、Attention降为单头、FFN降为 `8→16→8`，同时保留
Attention与FFN两条残差路径。

```text
1x28x28 -> 16 Tokens x 8
  -> Pre-LN 1-head Attention -> Residual
  -> Pre-LN FC8x16 -> GELU -> FC16x8 -> Residual
  -> Flatten -> FC10
```

展平读出用于保留极窄 token 中的空间信息；Encoder 本身仍保持标准双残差结构。
提交参数在完整测试集上达到95.16%浮点准确率和94.65%定点准确率，并包含
确定性的5轮fake-quant微调结果。

```bash
make run MODEL=MicroTransformer BACKEND=chisel TOOL=mill WAVE=n
make -C tests/transformer/MicroTransformer verify
```
