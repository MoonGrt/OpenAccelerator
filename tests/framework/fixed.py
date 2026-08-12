#!/usr/bin/env python3
"""Schema-v1 bit-exact NumPy interpreter used as the software golden model."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sw" / "runtime"))
from config import load_json, validate_network  # noqa: E402
from ir import gelu_q4_lut  # noqa: E402

GELU_Q4_LUT = np.asarray(gelu_q4_lut(), dtype=np.int8)


def quantize_images(images: np.ndarray) -> np.ndarray:
    return ((images.astype(np.uint16) * 127 + 127) // 255).astype(np.int8)


def _read(path: Path, dtype: str, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=dtype)
    value = np.fromfile(path, dtype=dtype)
    if value.size != count:
        raise ValueError(f"{path}: expected {count} values, got {value.size}")
    return value


def load_parameters(config_or_path, root: Path | str) -> dict[str, np.ndarray]:
    if isinstance(config_or_path, (str, Path)):
        config = validate_network(load_json(Path(config_or_path)))
    else:
        config = validate_network(config_or_path)
    counts = {kind: 0 for kind in ("kernels", "weights", "biases", "shifts")}
    for layer in config["layers"]:
        for value in layer.get("parameters", {}).values():
            kind = {"kernels.bin": "kernels", "weights.bin": "weights",
                    "biases.bin": "biases"}[value["file"]]
            counts[kind] = max(counts[kind], value["offset"] + value["count"])
        if "requantize" in layer:
            counts["shifts"] = max(counts["shifts"], layer["requantize"]["offset"] + 1)
    root = Path(root)
    return {
        "kernels": _read(root / "kernels.bin", "i1", counts["kernels"]),
        "weights": _read(root / "weights.bin", "i1", counts["weights"]),
        "biases": _read(root / "biases.bin", "<i4", counts["biases"]),
        "shifts": _read(root / "shifts.bin", "u1", counts["shifts"]),
    }


def div_nearest_away(value: np.ndarray | int, divisor: int):
    source = np.asarray(value, dtype=np.int64)
    magnitude = (np.abs(source) + divisor // 2) // divisor
    result = np.where(source < 0, -magnitude, magnitude)
    return int(result) if result.ndim == 0 else result


def shift_nearest_away(value, shift: int):
    return div_nearest_away(value, 1 << int(shift)) if shift else value


def saturate_i8(value):
    return np.clip(value, -128, 127).astype(np.int8)


def _weighted_bindings(layer, params):
    weight_binding = layer["parameters"]["weight"]
    bias_binding = layer["parameters"]["bias"]
    bank = params["kernels" if weight_binding["file"] == "kernels.bin" else "weights"]
    weight = bank[weight_binding["offset"]:weight_binding["offset"] + weight_binding["count"]]
    bias = params["biases"][bias_binding["offset"]:bias_binding["offset"] + bias_binding["count"]]
    return weight.astype(np.int64), bias.astype(np.int64)


def _conv(value, layer, params):
    weight, bias = _weighted_bindings(layer, params)
    out_channels = layer["out_channels"]
    kh, kw = layer["kernel"]
    sh, sw = layer["stride"]
    channels, height, width = value.shape
    groups = layer["groups"]
    per_group = channels // groups
    weight = weight.reshape(out_channels, per_group, kh, kw)
    out_h = (height - kh) // sh + 1
    out_w = (width - kw) // sw + 1
    output = np.empty((out_channels, out_h, out_w), dtype=np.int64)
    for oc in range(out_channels):
        group = oc // (out_channels // groups)
        base = group * per_group
        for row in range(out_h):
            for col in range(out_w):
                window = value[base:base + per_group,
                               row * sh:row * sh + kh,
                               col * sw:col * sw + kw]
                output[oc, row, col] = bias[oc] + np.sum(
                    window.astype(np.int64) * weight[oc], dtype=np.int64)
    return output


def _linear(value, layer, params):
    weight, bias = _weighted_bindings(layer, params)
    weight = weight.reshape(layer["out_features"], value.size)
    return weight @ value.reshape(-1).astype(np.int64) + bias


def _pool(value, average: bool):
    channels, height, width = value.shape
    windows = value.reshape(channels, height // 2, 2, width // 2, 2)
    if not average:
        return windows.max(axis=(2, 4))
    sums = windows.astype(np.int64).sum(axis=(2, 4))
    return saturate_i8(div_nearest_away(sums, 4))


def _layer_norm(value, scale: int):
    source = value.reshape(-1).astype(np.int64)
    # This matches the synthesizable operator: signed division truncates to zero.
    mean = int(np.trunc(source.sum() / source.size))
    differences = source - mean
    variance = int(np.sum(differences * differences, dtype=np.int64) // source.size)
    denominator = max(1, math.isqrt(variance))
    normalized = np.trunc(differences * scale / denominator).astype(np.int64)
    return saturate_i8(normalized).reshape(value.shape)


def infer_one(input_tensor: np.ndarray, config: dict, params: dict,
              trace: bool = False):
    value = np.asarray(input_tensor, dtype=np.int8).reshape(config["input"]["shape"])
    traces = []
    for layer in config["layers"]:
        op = layer["op"]
        if op in {"conv2d", "depthwise_conv2d", "pointwise_conv2d"}:
            value = _conv(value, layer, params)
        elif op == "linear":
            value = _linear(value, layer, params)
        elif op == "flatten":
            value = value.reshape(-1)
        elif op == "identity":
            value = value.copy()
        elif op == "relu":
            value = np.maximum(value, 0).astype(np.int8)
        elif op == "relu6":
            value = np.clip(value, 0, layer.get("parameter", 96)).astype(np.int8)
        elif op == "leaky_relu":
            slope = layer.get("parameter", 13)
            value = np.where(value >= 0, value,
                             div_nearest_away(value.astype(np.int64) * slope, 128))
            value = saturate_i8(value)
        elif op == "hard_swish":
            source = value.astype(np.int64)
            gate = np.clip(source + 48, 0, 96)
            value = saturate_i8(div_nearest_away(source * gate, 96))
        elif op == "gelu_approx":
            value = GELU_Q4_LUT[value.astype(np.int16) + 128]
        elif op == "max_pool2d":
            value = _pool(value, False)
        elif op == "avg_pool2d":
            value = _pool(value, True)
        elif op == "global_avg_pool2d":
            area = value.shape[1] * value.shape[2]
            value = saturate_i8(div_nearest_away(
                value.astype(np.int64).sum(axis=(1, 2)), area))
        elif op == "layer_norm":
            value = _layer_norm(value, layer["output_scale"])
        else:
            raise ValueError(f"unsupported interpreter op: {op}")
        if op in {"conv2d", "depthwise_conv2d", "pointwise_conv2d", "linear"} \
                and "requantize" in layer:
            shift = int(params["shifts"][layer["requantize"]["offset"]])
            value = saturate_i8(shift_nearest_away(value, shift))
        if trace:
            traces.append((layer["name"], np.asarray(value).copy()))
    logits = np.asarray(value, dtype=np.int64).reshape(-1)
    if np.any(logits < -(1 << 31)) or np.any(logits > (1 << 31) - 1):
        raise OverflowError("final logits exceed signed int32")
    result = logits.astype(np.int32)
    return (result, traces) if trace else result


def _infer_batch(value: np.ndarray, config: dict, params: dict) -> np.ndarray:
    value = value.astype(np.int8, copy=False)
    for layer in config["layers"]:
        op = layer["op"]
        if op in {"conv2d", "depthwise_conv2d", "pointwise_conv2d"}:
            weight, bias = _weighted_bindings(layer, params)
            kh, kw = layer["kernel"]; sh, sw = layer["stride"]
            windows = np.lib.stride_tricks.sliding_window_view(
                value, (kh, kw), axis=(-2, -1))[:, :, ::sh, ::sw]
            out_channels = layer["out_channels"]
            if op == "depthwise_conv2d":
                weight = weight.reshape(out_channels, kh, kw)
                value = np.einsum("nchwkl,ckl->nchw", windows.astype(np.int64),
                                  weight, optimize=True)
            else:
                weight = weight.reshape(out_channels, value.shape[1], kh, kw)
                value = np.einsum("nchwkl,ockl->nohw", windows.astype(np.int64),
                                  weight, optimize=True)
            value += bias.reshape(1, -1, 1, 1)
        elif op == "linear":
            weight, bias = _weighted_bindings(layer, params)
            flattened = value.reshape(len(value), -1).astype(np.int64)
            value = flattened @ weight.reshape(layer["out_features"], -1).T + bias
        elif op == "flatten":
            value = value.reshape(len(value), -1)
        elif op == "identity":
            value = value.copy()
        elif op == "relu":
            value = np.maximum(value, 0).astype(np.int8)
        elif op == "relu6":
            value = np.clip(value, 0, layer.get("parameter", 96)).astype(np.int8)
        elif op == "leaky_relu":
            value = saturate_i8(np.where(value >= 0, value,
                div_nearest_away(value.astype(np.int64) * layer.get("parameter", 13), 128)))
        elif op == "hard_swish":
            source = value.astype(np.int64)
            value = saturate_i8(div_nearest_away(source * np.clip(source + 48, 0, 96), 96))
        elif op == "gelu_approx":
            value = GELU_Q4_LUT[value.astype(np.int16) + 128]
        elif op in {"max_pool2d", "avg_pool2d"}:
            n, channels, height, width = value.shape
            windows = value.reshape(n, channels, height // 2, 2, width // 2, 2)
            if op == "max_pool2d":
                value = windows.max(axis=(3, 5))
            else:
                value = saturate_i8(div_nearest_away(
                    windows.astype(np.int64).sum(axis=(3, 5)), 4))
        elif op == "global_avg_pool2d":
            area = value.shape[2] * value.shape[3]
            value = saturate_i8(div_nearest_away(
                value.astype(np.int64).sum(axis=(2, 3)), area))
        elif op == "layer_norm":
            source = value.reshape(len(value), -1).astype(np.int64)
            means = np.trunc(source.sum(1) / source.shape[1]).astype(np.int64)
            differences = source - means[:, None]
            variances = np.sum(differences * differences, axis=1) // source.shape[1]
            denominators = np.asarray([max(1, math.isqrt(int(item))) for item in variances])
            value = saturate_i8(np.trunc(
                differences * layer["output_scale"] / denominators[:, None]).astype(np.int64))
        else:
            raise ValueError(f"unsupported interpreter op: {op}")
        if op in {"conv2d", "depthwise_conv2d", "pointwise_conv2d", "linear"} \
                and "requantize" in layer:
            value = saturate_i8(shift_nearest_away(
                value, int(params["shifts"][layer["requantize"]["offset"]])))
    return np.asarray(value, dtype=np.int32).reshape(len(value), -1)


def infer(inputs: np.ndarray, config_or_path, params_or_root, batch_size: int = 128):
    config = (validate_network(load_json(Path(config_or_path)))
              if isinstance(config_or_path, (str, Path)) else validate_network(config_or_path))
    params = (load_parameters(config, params_or_root)
              if isinstance(params_or_root, (str, Path)) else params_or_root)
    tensors = np.asarray(inputs, dtype=np.int8).reshape((-1, *config["input"]["shape"]))
    return np.concatenate([_infer_batch(tensors[start:start + batch_size], config, params)
                           for start in range(0, len(tensors), batch_size)])
