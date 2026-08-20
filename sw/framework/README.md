# Network software framework

This directory is shared by all five test networks, including
`TinyTransformer`. It provides:

- deterministic PyTorch training and safe NPZ serialization;
- FX/ShapeProp export to DAG schema-v2 `network.json`;
- schema-to-neutral-IR lowering, tensor lifetime allocation and aligned parameter tensors;
- power-of-two int8 PTQ with signed nearest-away rounding;
- a bit-exact NumPy interpreter and OAO1 launcher comparison;
- the canonical 256-entry signed-int8 Q4 GELU LUT.

Ordinary root builds only use NumPy, committed JSON, manifests, and binary
parameters. PyTorch is required only for a model directory's explicit
`train`, `config`, `export`, or `verify` target.

The supported graph is batch-one and static-shape. Sequential CNN operations,
branches, residual Add, MatMul, reshape/permute, row Softmax, axis mean and
affine LayerNorm are supported. Cycles, dynamic shapes, unsupported
broadcasting and non-zero convolution padding are rejected during export.
