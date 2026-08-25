# CNN4

面向 CIFAR-10 的四层卷积回归网络，用于覆盖 RGB/CHW 输入、卷积零填充、
三级最大池化、全局平均池化和最终全连接分类。

```text
3x32x32
  -> Conv3x3(16) -> ReLU -> MaxPool2
  -> Conv3x3(24) -> ReLU -> MaxPool2
  -> Conv3x3(32) -> ReLU -> MaxPool2
  -> Conv3x3(48) -> ReLU -> GAP -> FC10
```

训练、配置导出和验证必须显式运行：

```bash
make -C tests/cnn/CNN4 train
make -C tests/cnn/CNN4 config
make -C tests/cnn/CNN4 export
make -C tests/cnn/CNN4 verify
```
