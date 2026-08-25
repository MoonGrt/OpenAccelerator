# AttentionOnly

面向 MNIST 的最小自注意力回归网络。它保留 Patch Embedding、位置参数、
Pre-LayerNorm、单头 Self-Attention、输出投影和残差，但刻意删除 FFN，便于
独立定位 Q/K/V、Softmax、矩阵乘和输出合并问题。

```text
1x28x28 -> 7x7/7 Patch -> 16 Tokens x 8
  -> Position -> LayerNorm -> 1-head Attention
  -> Output Linear -> Residual -> Flatten -> FC10
```

展平读出保留每个 patch 的位置信息，同时仍不引入第二个非线性 FFN。
提交参数在完整测试集上达到94.25%浮点准确率和88.18%定点准确率，PTQ即可
达到门槛。

```bash
make run MODEL=AttentionOnly BACKEND=verilog WAVE=n
make -C tests/transformer/AttentionOnly verify
```
