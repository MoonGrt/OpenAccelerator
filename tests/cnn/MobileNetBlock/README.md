# MobileNetBlock

MobileNetBlock 是一个面向 MNIST 的小型移动端 CNN 回归网络。它组合两级
depthwise/pointwise 卷积、推理态 BatchNorm、ReLU6、池化和分类头，用于验证相应
组件的配置导出、定点参数和结构化/共享映射。

```bash
make -C tests/cnn/MobileNetBlock train
make -C tests/cnn/MobileNetBlock config
make -C tests/cnn/MobileNetBlock export
make run MODEL=MobileNetBlock BACKEND=verilog WAVE=n
```

普通 `run` 只读取已经提交的配置和参数，不会自动训练或联网。
