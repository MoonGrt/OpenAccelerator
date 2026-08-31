#!/usr/bin/env python3
"""Bit-exact NumPy interpreter for OpenAccel schema-v2 graphs."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "sw/runtime"))

from config import load_json, validate_network  # noqa: E402
from ir import gelu_q4_lut, sigmoid_q7_lut, silu_q4_lut, tanh_q7_lut  # noqa: E402

GELU_Q4_LUT = np.asarray(gelu_q4_lut(), dtype=np.int8)
SIGMOID_Q7_LUT = np.asarray(sigmoid_q7_lut(), dtype=np.int8)
TANH_Q7_LUT = np.asarray(tanh_q7_lut(), dtype=np.int8)
SILU_Q4_LUT = np.asarray(silu_q4_lut(), dtype=np.int8)
SOFTMAX_Q7_LUT = np.asarray(
    [int(math.floor(math.exp(-difference / 16) * 32767 + 0.5)) for difference in range(256)],
    dtype=np.int64,
)


def quantize_images(images):
    """Map unsigned image samples from 0..255 into signed int8 Q7."""
    return ((images.astype(np.uint16) * 127 + 127) // 255).astype(np.int8)


def div_nearest_away(value, divisor):
    """Divide with ties rounded away from zero."""
    source = np.asarray(value, dtype=np.int64)
    magnitude = (np.abs(source) + divisor // 2) // divisor
    result = np.where(source < 0, -magnitude, magnitude)
    return int(result) if result.ndim == 0 else result


def shift_nearest_away(value, shift):
    return div_nearest_away(value, 1 << int(shift)) if shift else value


def saturate_i8(value):
    return np.clip(value, -128, 127).astype(np.int8)


def _load_config(config_or_path):
    if isinstance(config_or_path, (str, Path)):
        return validate_network(load_json(Path(config_or_path)))
    return validate_network(config_or_path)


def load_parameters(config_or_path, root):
    """Load a validated schema-v2 parameter blob."""
    config = _load_config(config_or_path)
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    blob = (root / "parameters.bin").read_bytes()
    records = {record["id"]: record for record in manifest["tensors"]}
    result = {}
    dtype_names = {"int8": "i1", "uint8": "u1", "int32-le": "<i4"}

    for specification in config["parameter_tensors"]:
        record = records[specification["id"]]
        start = record["offset_bytes"]
        if specification["dtype"] == "int4":
            count = specification["count"]
            packed = np.frombuffer(blob[start : start + (count + 1) // 2], dtype=np.uint8)
            unpacked = np.empty(count, dtype=np.int8)
            unpacked[0::2] = (packed & 0x0F).astype(np.int8)
            if count > 1:
                unpacked[1::2] = ((packed[: count // 2] >> 4) & 0x0F).astype(np.int8)
            unpacked[unpacked >= 8] -= 16
            result[specification["id"]] = unpacked.reshape(specification["shape"])
        elif specification["dtype"] == "sparse2of4-int8":
            count = specification["count"]
            encoded = np.frombuffer(blob[start : start + count // 4 * 3], dtype=np.uint8).reshape(
                -1, 3
            )
            positions = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
            unpacked = np.zeros(count, dtype=np.int8)
            signed_values = encoded[:, :2].copy().view(np.int8)
            for group, (_, _, pattern) in enumerate(encoded):
                if pattern >= len(positions):
                    raise ValueError(f"invalid sparse2of4 pattern {pattern}")
                first, second = positions[int(pattern)]
                unpacked[group * 4 + first] = signed_values[group, 0]
                unpacked[group * 4 + second] = signed_values[group, 1]
            result[specification["id"]] = unpacked.reshape(specification["shape"])
        else:
            dtype = dtype_names[specification["dtype"]]
            width = np.dtype(dtype).itemsize
            end = start + specification["count"] * width
            result[specification["id"]] = (
                np.frombuffer(blob[start:end], dtype=dtype).copy().reshape(specification["shape"])
            )
    return result


def _requantize(value, rule, parameters):
    if "multipliers" in rule:
        source = np.asarray(value, dtype=np.int64)
        axis = int(rule["axis"]) + 1  # Interpreter tensors include the batch dimension.
        channel_count = source.shape[axis]
        multipliers = np.asarray(parameters[rule["multipliers"]], dtype=np.int64).reshape(-1)
        shifts = np.asarray(parameters[rule["shifts"]], dtype=np.uint8).reshape(-1)
        if multipliers.size != channel_count or shifts.size != channel_count:
            raise ValueError("per-channel requantize parameter count does not match its axis")
        broadcast_shape = [1] * source.ndim
        broadcast_shape[axis] = channel_count
        scaled = source * multipliers.reshape(broadcast_shape)
        channel_shifts = np.broadcast_to(shifts.reshape(broadcast_shape), source.shape)
        result = np.empty_like(scaled)
        for shift in np.unique(shifts):
            selected = channel_shifts == shift
            result[selected] = shift_nearest_away(scaled[selected], int(shift))
    elif "shift" in rule:
        shift = int(np.asarray(parameters[rule["shift"]]).flat[0])
        result = shift_nearest_away(value, shift)
    elif "multiplier" in rule:
        scaled = np.asarray(value, dtype=np.int64) * rule["multiplier"]
        result = shift_nearest_away(scaled, rule["right_shift"])
    else:
        result = div_nearest_away(value, rule["divisor"])
    return saturate_i8(result)


def _convolve(value, weight, bias, attributes):
    kernel_height, kernel_width = attributes["kernel"]
    stride_height, stride_width = attributes["stride"]
    padding_height, padding_width = attributes.get("padding", [0, 0])
    dilation_height, dilation_width = attributes.get("dilation", [1, 1])
    groups = attributes.get("groups", 1)
    output_channels = attributes["out_channels"]
    if padding_height or padding_width:
        value = np.pad(
            value,
            (
                (0, 0),
                (0, 0),
                (padding_height, padding_height),
                (padding_width, padding_width),
            ),
            mode="constant",
        )
    effective_height = dilation_height * (kernel_height - 1) + 1
    effective_width = dilation_width * (kernel_width - 1) + 1
    windows = np.lib.stride_tricks.sliding_window_view(
        value,
        (effective_height, effective_width),
        axis=(-2, -1),
    )[:, :, ::stride_height, ::stride_width, ::dilation_height, ::dilation_width]

    if groups == value.shape[1] == output_channels:
        result = np.einsum(
            "nchwkl,ckl->nchw",
            windows.astype(np.int64),
            weight.reshape(output_channels, kernel_height, kernel_width).astype(np.int64),
            optimize=True,
        )
    else:
        outputs = []
        channels_per_group = value.shape[1] // groups
        outputs_per_group = output_channels // groups
        for group in range(groups):
            group_windows = windows[
                :, group * channels_per_group : (group + 1) * channels_per_group
            ]
            group_weights = weight[group * outputs_per_group : (group + 1) * outputs_per_group]
            outputs.append(
                np.einsum(
                    "nchwkl,ockl->nohw",
                    group_windows.astype(np.int64),
                    group_weights.astype(np.int64),
                    optimize=True,
                )
            )
        result = np.concatenate(outputs, axis=1)
    return result + bias.astype(np.int64).reshape(1, -1, 1, 1)


def _pool2d(value, average, attributes):
    kh, kw = attributes["kernel"]
    sh, sw = attributes["stride"]
    ph, pw = attributes.get("padding", [0, 0])
    if ph or pw:
        fill = 0 if average else -128
        value = np.pad(value, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=fill)
    windows = np.lib.stride_tricks.sliding_window_view(value, (kh, kw), axis=(-2, -1))[
        :, :, ::sh, ::sw
    ]
    if average:
        sums = windows.astype(np.int64).sum(axis=(-2, -1))
        return saturate_i8(div_nearest_away(sums, kh * kw))
    return windows.max(axis=(-2, -1)).astype(np.int8)


def _layer_norm(value, scale, gamma=None, beta=None):
    source = value.astype(np.int64)
    length = source.shape[-1]
    mean = np.trunc(source.sum(-1) / length).astype(np.int64)
    difference = source - mean[..., None]
    variance = (
        np.sum(
            difference * difference,
            axis=-1,
            dtype=np.int64,
        )
        // length
    )
    denominator = np.vectorize(lambda item: max(1, math.isqrt(int(item))))(variance)
    normalized = saturate_i8(np.trunc(difference * scale / denominator[..., None]).astype(np.int64))
    if gamma is None:
        return normalized

    affine = div_nearest_away(
        normalized.astype(np.int64) * gamma.astype(np.int64),
        64,
    ) + beta.astype(np.int64)
    return saturate_i8(affine)


def _rms_norm(value, scale, gamma):
    """Integer RMSNorm with floor sqrt and per-element Q6 gamma."""
    source = value.astype(np.int64)
    length = source.shape[-1]
    mean_square = np.sum(source * source, axis=-1, dtype=np.int64) // length
    denominator = np.vectorize(lambda item: max(1, math.isqrt(int(item))))(mean_square)
    normalized = np.trunc(source * scale / denominator[..., None]).astype(np.int64)
    return saturate_i8(div_nearest_away(normalized * gamma.astype(np.int64), 64))


def _rope(value, cosine, sine):
    """Rotate adjacent feature pairs with signed Q1.14 coefficients."""
    source = value.astype(np.int64)
    pairs = source.reshape(*source.shape[:-1], source.shape[-1] // 2, 2)
    even = pairs[..., 0]
    odd = pairs[..., 1]
    # Coefficients are stored as int32 because schema v2 has no int16 dtype;
    # hardware consumes their signed low 16 bits.
    cosine = cosine.astype(np.int16).astype(np.int64)
    sine = sine.astype(np.int16).astype(np.int64)
    rotated = np.empty_like(pairs, dtype=np.int8)
    rotated[..., 0] = saturate_i8(div_nearest_away(even * cosine - odd * sine, 1 << 14))
    rotated[..., 1] = saturate_i8(div_nearest_away(even * sine + odd * cosine, 1 << 14))
    return rotated.reshape(source.shape)


def _softmax(value):
    source = value.astype(np.int16)
    difference = np.clip(source.max(-1, keepdims=True) - source, 0, 255)
    exponent = SOFTMAX_Q7_LUT[difference]
    total = exponent.sum(-1, keepdims=True)
    return np.clip((exponent * 128 + total // 2) // total, 0, 127).astype(np.int8)


def _execute(inputs, config, parameters, trace=False):
    """Execute one validated graph and optionally retain each node output."""
    tensors = {"input": np.asarray(inputs, dtype=np.int8)}
    traces = []

    for node in config["nodes"]:
        input_values = [tensors[name] for name in node["inputs"]]
        operation = node["op"]
        attributes = node.get("attrs", {})
        bindings = node.get("parameters", {})

        if operation in {"conv2d", "depthwise_conv2d", "pointwise_conv2d"}:
            result = _convolve(
                input_values[0],
                parameters[bindings["weight"]],
                parameters[bindings["bias"]],
                attributes,
            )
        elif operation == "linear":
            result = np.matmul(
                input_values[0].astype(np.int64),
                parameters[bindings["weight"]].astype(np.int64).T,
            ) + parameters[bindings["bias"]].astype(np.int64)
        elif operation in {"flatten", "reshape"}:
            output_shape = attributes.get("shape", node["output_shape"])
            result = input_values[0].reshape((input_values[0].shape[0], *output_shape))
        elif operation == "permute":
            axes = (0, *[axis + 1 for axis in attributes["order"]])
            result = input_values[0].transpose(axes)
        elif operation == "identity":
            result = input_values[0].copy()
        elif operation == "relu":
            result = np.maximum(input_values[0], 0).astype(np.int8)
        elif operation == "relu6":
            result = np.clip(
                input_values[0],
                0,
                attributes.get("parameter", 96),
            ).astype(np.int8)
        elif operation == "leaky_relu":
            source = input_values[0].astype(np.int64)
            negative = div_nearest_away(
                source * attributes.get("parameter", 13),
                128,
            )
            result = saturate_i8(np.where(source >= 0, source, negative))
        elif operation == "hard_swish":
            source = input_values[0].astype(np.int64)
            gate = np.clip(source + 48, 0, 96)
            result = saturate_i8(div_nearest_away(source * gate, 96))
        elif operation == "gelu_approx":
            result = GELU_Q4_LUT[input_values[0].astype(np.int16) + 128]
        elif operation == "sigmoid":
            result = SIGMOID_Q7_LUT[input_values[0].astype(np.int16) + 128]
        elif operation == "tanh":
            result = TANH_Q7_LUT[input_values[0].astype(np.int16) + 128]
        elif operation == "silu":
            result = SILU_Q4_LUT[input_values[0].astype(np.int16) + 128]
        elif operation == "max_pool2d":
            result = _pool2d(input_values[0], average=False, attributes=attributes)
        elif operation == "avg_pool2d":
            result = _pool2d(input_values[0], average=True, attributes=attributes)
        elif operation == "global_avg_pool2d":
            area = input_values[0].shape[-2] * input_values[0].shape[-1]
            sums = input_values[0].astype(np.int64).sum(axis=(-2, -1))
            result = saturate_i8(div_nearest_away(sums, area))[..., None, None]
        elif operation in {"layer_norm", "layer_norm_affine"}:
            affine = operation == "layer_norm_affine"
            result = _layer_norm(
                input_values[0],
                attributes["output_scale"],
                parameters[bindings["gamma"]] if affine else None,
                parameters[bindings["beta"]] if affine else None,
            )
        elif operation == "rms_norm":
            result = _rms_norm(
                input_values[0],
                attributes["output_scale"],
                parameters[bindings["gamma"]],
            )
        elif operation == "rope":
            result = _rope(
                input_values[0],
                parameters[bindings["cosine"]],
                parameters[bindings["sine"]],
            )
        elif operation == "embedding":
            token_ids = input_values[0].astype(np.uint8)
            vocabulary_size = attributes["vocab_size"]
            if np.any(token_ids >= vocabulary_size):
                raise ValueError(f"{node['name']} token ID exceeds vocabulary")
            result = parameters[bindings["weight"]][token_ids]
        elif operation == "gather":
            indices = input_values[1].astype(np.int64)
            axis = attributes["axis"] + 1
            axis_size = input_values[0].shape[axis]
            if np.any(indices < 0) or np.any(indices >= axis_size):
                raise ValueError(f"{node['name']} gather index exceeds axis dimension")
            result = np.take(input_values[0], indices.reshape(-1), axis=axis)
        elif operation == "tensor_add":
            result = saturate_i8(
                input_values[0].astype(np.int64) + input_values[1].astype(np.int64)
            )
        elif operation == "tensor_mul":
            result = input_values[0].astype(np.int64) * input_values[1].astype(np.int64)
        elif operation == "tensor_max":
            result = np.maximum(input_values[0], input_values[1])
        elif operation == "tensor_min":
            result = np.minimum(input_values[0], input_values[1])
        elif operation == "batch_norm2d":
            source = input_values[0].astype(np.int64)
            multiplier = parameters[bindings["multiplier"]].astype(np.int64)[None, :, None, None]
            bias = parameters[bindings["bias"]].astype(np.int64)[None, :, None, None]
            shifts = parameters[bindings["shift"]].astype(np.int64)
            result = np.empty_like(source, dtype=np.int8)
            for channel, shift in enumerate(shifts):
                result[:, channel] = saturate_i8(
                    shift_nearest_away(
                        source[:, channel] * multiplier[:, channel] + bias[:, channel], int(shift)
                    )
                )
        elif operation == "parameter_add":
            result = saturate_i8(
                input_values[0].astype(np.int64) + parameters[bindings["value"]].astype(np.int64)
            )
        elif operation == "matmul":
            left, right = input_values
            if attributes.get("transpose_a"):
                left = left.swapaxes(-1, -2)
            if attributes.get("transpose_b"):
                right = right.swapaxes(-1, -2)
            result = np.matmul(left.astype(np.int64), right.astype(np.int64))
        elif operation == "requantize":
            result = _requantize(input_values[0], attributes, parameters)
        elif operation == "softmax":
            result = _softmax(input_values[0])
        elif operation == "masked_softmax":
            values, mask = input_values
            enabled = mask != 0
            row_maximum = np.where(enabled, values, -128).max(axis=-1, keepdims=True)
            differences = np.clip(row_maximum.astype(np.int16) - values, 0, 255)
            exponent = np.take(SOFTMAX_Q7_LUT, differences)
            exponent = np.where(enabled, exponent, 0)
            denominator = exponent.astype(np.int64).sum(axis=-1, keepdims=True)
            safe_denominator = np.maximum(denominator, 1)
            result = np.where(
                enabled,
                np.minimum(127, (exponent * 128 + safe_denominator // 2) // safe_denominator),
                0,
            ).astype(np.int8)
        elif operation in {"reduce_mean", "reduce_sum", "reduce_max"}:
            axis = attributes["axis"] + 1
            if operation == "reduce_max":
                result = input_values[0].max(axis=axis)
            else:
                result = input_values[0].astype(np.int64).sum(axis=axis)
                if operation == "reduce_mean":
                    result = saturate_i8(div_nearest_away(result, input_values[0].shape[axis]))
        elif operation == "pad2d":
            top, bottom, left, right = attributes["padding"]
            result = np.pad(
                input_values[0],
                ((0, 0), (0, 0), (top, bottom), (left, right)),
                constant_values=attributes.get("value", 0),
            )
        elif operation == "slice":
            slices = tuple(
                slice(start, end, step)
                for start, end, step in zip(
                    attributes["starts"], attributes["ends"], attributes["steps"]
                )
            )
            result = input_values[0][(slice(None), *slices)]
        elif operation == "resize_nearest2d":
            sh, sw = attributes["scale"]
            result = np.repeat(np.repeat(input_values[0], sh, axis=-2), sw, axis=-1)
        elif operation == "concat":
            result = np.concatenate(input_values, axis=attributes["axis"] + 1)
        else:
            raise ValueError(f"unsupported interpreter op: {operation}")

        if node.get("requantize") is not None:
            result = _requantize(result, node["requantize"], parameters)
        if node["output_dtype"] == "int8" and result.dtype != np.int8:
            result = saturate_i8(result)

        tensors[node["output"]] = result
        if trace:
            traces.append((node["name"], np.asarray(result).copy()))

    return tensors[config["output"]["tensor"]], traces


def infer(inputs, config_or_path, params_or_root, batch_size=128):
    """Run a batch of inputs and return flattened int32 logits."""
    config = _load_config(config_or_path)
    parameters = (
        load_parameters(config, params_or_root)
        if isinstance(params_or_root, (str, Path))
        else params_or_root
    )
    images = np.asarray(inputs, dtype=np.int8).reshape((-1, *config["input"]["shape"]))
    outputs = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        result = _execute(batch, config, parameters)[0]
        outputs.append(result.reshape(len(batch), -1))
    return np.concatenate(outputs).astype(np.int32)


def infer_one(input_tensor, config, parameters, trace=False):
    """Run one input and optionally return every intermediate tensor."""
    config = validate_network(config)
    image = np.asarray(input_tensor, dtype=np.int8).reshape((1, *config["input"]["shape"]))
    result, traces = _execute(image, config, parameters, trace)
    logits = result.reshape(-1).astype(np.int32)
    return (logits, traces) if trace else logits
