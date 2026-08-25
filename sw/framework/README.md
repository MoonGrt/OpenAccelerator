# Network software framework

This directory is shared by all test networks, including CIFAR-10 CNNs and
the four Transformer examples. It provides:

- deterministic PyTorch training and safe NPZ serialization;
- FX/ShapeProp export to DAG schema-v2 `network.json`;
- schema-to-neutral-IR lowering, tensor lifetime allocation and aligned parameter tensors;
- power-of-two int8 PTQ with signed nearest-away rounding;
- a bit-exact NumPy interpreter and OAO1 launcher comparison;
- the canonical 256-entry signed-int8 Q4 GELU LUT.
- shared straight-through Transformer quantization helpers for optional QAT.

Ordinary root builds only use NumPy, committed JSON, manifests, and binary
parameters. PyTorch is required only for a model directory's explicit
`train`, `config`, `export`, or `verify` target.

The supported graph is batch-one and static-shape. MNIST and CIFAR-10 are
loaded without pickle through checked binary formats. Sequential CNN operations,
branches, residual Add, MatMul, reshape/permute, row Softmax, axis mean and
affine LayerNorm are supported. Convolution supports symmetric zero padding.
Cycles, dynamic shapes and unsupported broadcasting are rejected during export.
