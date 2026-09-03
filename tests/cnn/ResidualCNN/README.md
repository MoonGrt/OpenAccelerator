# ResidualCNN

ResidualCNN 是一个面向 MNIST 的小型残差网络，用于验证配置编译器和三种 HDL
后端中的分支依赖、饱和 `tensor_add`、多消费者张量以及 activation arena 生命周期。

网络由 8 通道卷积 stem、一个保持 shape 的双卷积残差块、池化、16 通道卷积和
保留空间特征的 10 类 Linear 组成。

```bash
make -C tests/cnn/ResidualCNN train
make -C tests/cnn/ResidualCNN config
make -C tests/cnn/ResidualCNN export
make run MODEL=ResidualCNN BACKEND=verilog WAVE=n
```

普通 `run` 只读取已经提交的配置和参数，不会自动训练或联网。
