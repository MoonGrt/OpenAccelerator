# DepthwiseCNN

用于覆盖 ReLU6、depthwise/pointwise 卷积、HardSwish、Identity 和 Flatten 的
MNIST 回归网络。尾部保留 `16×12×12` 空间信息并使用 `FC(2304,10)` 分类，避免
全局平均池化把该小网络压缩为仅 8 个独立特征。
