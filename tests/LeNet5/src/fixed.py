#!/usr/bin/env python3
"""Bit-exact NumPy model shared conceptually with the HDL/C++ implementations."""

from pathlib import Path

import numpy as np


LAYER_SHAPES = {
    "conv1_weight": (6, 1, 5, 5),
    "conv2_weight": (16, 6, 5, 5),
    "fc1_weight": (120, 256),
    "fc2_weight": (84, 120),
    "fc3_weight": (10, 84),
}
BIAS_SIZES = (6, 16, 120, 84, 10)


def _read_exact(path, dtype, count):
    data = np.fromfile(path, dtype=dtype)
    if data.size != count:
        raise ValueError(f"{path}: expected {count} values, got {data.size}")
    return data


def load_export(root):
    root = Path(root)
    kernels = _read_exact(root / "kernels.bin", np.int8, 2550)
    weights = _read_exact(root / "weights.bin", np.int8, 41640)
    biases = _read_exact(root / "biases.bin", "<i4", 236)
    shifts = _read_exact(root / "shifts.bin", np.uint8, 4)
    result = {
        "conv1_weight": kernels[:150].reshape(LAYER_SHAPES["conv1_weight"]),
        "conv2_weight": kernels[150:].reshape(LAYER_SHAPES["conv2_weight"]),
        "fc1_weight": weights[:30720].reshape(LAYER_SHAPES["fc1_weight"]),
        "fc2_weight": weights[30720:40800].reshape(LAYER_SHAPES["fc2_weight"]),
        "fc3_weight": weights[40800:].reshape(LAYER_SHAPES["fc3_weight"]),
        "shifts": shifts,
    }
    offset = 0
    for name, size in zip(("conv1_bias", "conv2_bias", "fc1_bias",
                           "fc2_bias", "fc3_bias"), BIAS_SIZES):
        result[name] = biases[offset:offset + size]
        offset += size
    return result


def quantize_images(images):
    # Exact round(pixel * 127 / 255), with values confined to signed int8.
    return ((images.astype(np.uint16) * 127 + 127) // 255).astype(np.int8)


def _rounded_relu_saturate(values, shift):
    values = values.astype(np.int64, copy=False)
    values = np.maximum(values, 0)
    if shift:
        values = (values + (1 << (int(shift) - 1))) >> int(shift)
    return np.minimum(values, 127).astype(np.int8)


def _conv(values, weights, bias):
    windows = np.lib.stride_tricks.sliding_window_view(
        values, (5, 5), axis=(-2, -1))
    accum = np.einsum("bchwkl,ockl->bohw", windows.astype(np.int32),
                      weights.astype(np.int32), optimize=True)
    return accum.astype(np.int64) + bias.astype(np.int64)[None, :, None, None]


def _pool(values):
    batch, channels, rows, cols = values.shape
    return values.reshape(batch, channels, rows // 2, 2, cols // 2, 2).max(
        axis=(3, 5))


def infer(images, params, batch_size=128):
    quantized = quantize_images(images)
    outputs = []
    for start in range(0, len(quantized), batch_size):
        value = quantized[start:start + batch_size, None, :, :]
        value = _rounded_relu_saturate(
            _conv(value, params["conv1_weight"], params["conv1_bias"]),
            params["shifts"][0])
        value = _pool(value)
        value = _rounded_relu_saturate(
            _conv(value, params["conv2_weight"], params["conv2_bias"]),
            params["shifts"][1])
        value = _pool(value).reshape(len(value), 256)
        accum = value.astype(np.int64) @ params["fc1_weight"].astype(np.int64).T
        accum += params["fc1_bias"].astype(np.int64)
        value = _rounded_relu_saturate(accum, params["shifts"][2])
        accum = value.astype(np.int64) @ params["fc2_weight"].astype(np.int64).T
        accum += params["fc2_bias"].astype(np.int64)
        value = _rounded_relu_saturate(accum, params["shifts"][3])
        logits = value.astype(np.int64) @ params["fc3_weight"].astype(np.int64).T
        logits += params["fc3_bias"].astype(np.int64)
        if np.any(logits < np.iinfo(np.int32).min) or np.any(logits > np.iinfo(np.int32).max):
            raise OverflowError("FC3 accumulator exceeded int32")
        outputs.append(logits.astype(np.int32))
    return np.concatenate(outputs, axis=0)
