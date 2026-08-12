# Network regression framework

This directory is shared by `LeNet5`, `TinyMLP`, `TinyCNN`, and
`DepthwiseCNN`. It provides:

- deterministic PyTorch training and safe NPZ serialization;
- FX/ShapeProp export to schema-v1 `network.json`;
- schema-to-neutral-IR lowering and contiguous parameter bindings;
- power-of-two int8 PTQ with signed nearest-away rounding;
- a bit-exact NumPy interpreter and OAO1 launcher comparison;
- the canonical 256-entry signed-int8 Q4 GELU LUT.

Ordinary root builds only use NumPy, committed JSON, manifests, and binary
parameters. PyTorch is required only for a model directory's explicit
`train`, `config`, `export`, or `verify` target.

The supported graph is batch-one, static-shape, and strictly sequential.
Branches, residuals, concatenation, elementwise graph nodes, softmax, dynamic
shapes, and non-zero convolution padding are rejected during export.
