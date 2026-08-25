#!/usr/bin/env python3
"""Bit-exact NumPy interpreter for OpenAccel schema-v1 and schema-v2 graphs."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "sw/runtime"))

from config import load_json, validate_network  # noqa: E402
from ir import gelu_q4_lut  # noqa: E402


GELU_Q4_LUT = np.asarray(gelu_q4_lut(), dtype=np.int8)
SOFTMAX_Q7_LUT = np.asarray(
    [
        int(math.floor(math.exp(-difference / 16) * 32767 + 0.5))
        for difference in range(256)
    ],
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
    """Load either legacy split files or a schema-v2 parameter blob."""
    config = _load_config(config_or_path)
    root = Path(root)
    if config["schema_version"] == 1:
        return {
            "kernels": np.fromfile(root / "kernels.bin", dtype="i1"),
            "weights": np.fromfile(root / "weights.bin", dtype="i1"),
            "biases": np.fromfile(root / "biases.bin", dtype="<i4"),
            "shifts": np.fromfile(root / "shifts.bin", dtype="u1"),
        }

    manifest = json.loads((root / "manifest.json").read_text())
    blob = (root / "parameters.bin").read_bytes()
    records = {record["id"]: record for record in manifest["tensors"]}
    result = {}
    dtype_names = {"int8": "i1", "uint8": "u1", "int32-le": "<i4"}

    for specification in config["parameter_tensors"]:
        record = records[specification["id"]]
        dtype = dtype_names[specification["dtype"]]
        width = np.dtype(dtype).itemsize
        start = record["offset_bytes"]
        end = start + specification["count"] * width
        result[specification["id"]] = (
            np.frombuffer(blob[start:end], dtype=dtype)
            .copy()
            .reshape(specification["shape"])
        )
    return result


def _requantize(value, rule, parameters):
    if "shift" in rule:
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
    windows = np.lib.stride_tricks.sliding_window_view(
        value,
        (kernel_height, kernel_width),
        axis=(-2, -1),
    )[:, :, ::stride_height, ::stride_width]

    if groups == value.shape[1] == output_channels:
        result = np.einsum(
            "nchwkl,ckl->nchw",
            windows.astype(np.int64),
            weight.reshape(output_channels, kernel_height, kernel_width).astype(
                np.int64
            ),
            optimize=True,
        )
    else:
        result = np.einsum(
            "nchwkl,ockl->nohw",
            windows.astype(np.int64),
            weight.astype(np.int64),
            optimize=True,
        )
    return result + bias.astype(np.int64).reshape(1, -1, 1, 1)


def _pool2d(value, average):
    batch, channels, height, width = value.shape
    windows = value.reshape(batch, channels, height // 2, 2, width // 2, 2)
    if average:
        sums = windows.astype(np.int64).sum(axis=(3, 5))
        return saturate_i8(div_nearest_away(sums, 4))
    return windows.max(axis=(3, 5)).astype(np.int8)


def _layer_norm(value, scale, gamma=None, beta=None):
    source = value.astype(np.int64)
    length = source.shape[-1]
    mean = np.trunc(source.sum(-1) / length).astype(np.int64)
    difference = source - mean[..., None]
    variance = np.sum(
        difference * difference,
        axis=-1,
        dtype=np.int64,
    ) // length
    denominator = np.vectorize(lambda item: max(1, math.isqrt(int(item))))(
        variance
    )
    normalized = saturate_i8(
        np.trunc(difference * scale / denominator[..., None]).astype(np.int64)
    )
    if gamma is None:
        return normalized

    affine = div_nearest_away(
        normalized.astype(np.int64) * gamma.astype(np.int64),
        64,
    ) + beta.astype(np.int64)
    return saturate_i8(affine)


def _softmax(value):
    source = value.astype(np.int16)
    difference = np.clip(source.max(-1, keepdims=True) - source, 0, 255)
    exponent = SOFTMAX_Q7_LUT[difference]
    total = exponent.sum(-1, keepdims=True)
    return np.clip((exponent * 128 + total // 2) // total, 0, 127).astype(
        np.int8
    )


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
            result = input_values[0].reshape(
                (input_values[0].shape[0], *output_shape)
            )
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
        elif operation == "max_pool2d":
            result = _pool2d(input_values[0], average=False)
        elif operation == "avg_pool2d":
            result = _pool2d(input_values[0], average=True)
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
        elif operation == "tensor_add":
            result = saturate_i8(
                input_values[0].astype(np.int64)
                + input_values[1].astype(np.int64)
            )
        elif operation == "parameter_add":
            result = saturate_i8(
                input_values[0].astype(np.int64)
                + parameters[bindings["value"]].astype(np.int64)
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
        elif operation == "reduce_mean":
            axis = attributes["axis"] + 1
            sums = input_values[0].astype(np.int64).sum(axis=axis)
            result = saturate_i8(
                div_nearest_away(sums, input_values[0].shape[axis])
            )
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


def _legacy_graph(config, parameters):
    """Adapt a schema-v1 sequential network to the interpreter's DAG form."""
    nodes = []
    local_parameters = {}
    next_parameter_id = 0
    previous_output = "input"

    for index, layer in enumerate(config["layers"]):
        attributes = {
            key: layer[key]
            for key in (
                "kernel",
                "stride",
                "groups",
                "out_channels",
                "parameter",
                "output_scale",
            )
            if key in layer
        }
        bindings = {}

        if layer.get("parameters"):
            weight_record = layer["parameters"]["weight"]
            weight_bank = parameters[
                "kernels" if weight_record["file"] == "kernels.bin" else "weights"
            ]
            weight = weight_bank[
                weight_record["offset"] : weight_record["offset"]
                + weight_record["count"]
            ]

            bias_record = layer["parameters"]["bias"]
            bias = parameters["biases"][
                bias_record["offset"] : bias_record["offset"]
                + bias_record["count"]
            ]

            if layer["op"] in {
                "conv2d",
                "depthwise_conv2d",
                "pointwise_conv2d",
            }:
                weight = weight.reshape(
                    layer["out_channels"],
                    layer["input_shape"][0] // layer.get("groups", 1),
                    *layer["kernel"],
                )
            else:
                weight = weight.reshape(layer["out_features"], -1)
                attributes["out_features"] = layer["out_features"]

            local_parameters[next_parameter_id] = weight
            bindings["weight"] = next_parameter_id
            next_parameter_id += 1
            local_parameters[next_parameter_id] = bias
            bindings["bias"] = next_parameter_id
            next_parameter_id += 1

        node = {
            "name": layer["name"],
            "op": layer["op"],
            "inputs": [previous_output],
            "output": f"v{index}",
            "output_shape": layer["output_shape"],
            "output_dtype": (
                "int32" if index == len(config["layers"]) - 1 else "int8"
            ),
            "attrs": attributes,
            "parameters": bindings,
        }
        if layer["op"] == "flatten":
            node["attrs"] = {"shape": layer["output_shape"]}
            node["op"] = "reshape"
        if "requantize" in layer:
            shift_offset = layer["requantize"]["offset"]
            local_parameters[next_parameter_id] = parameters["shifts"][
                shift_offset : shift_offset + 1
            ]
            node["requantize"] = {
                "shift": next_parameter_id,
                "round": "nearest_away",
            }
            next_parameter_id += 1

        nodes.append(node)
        previous_output = node["output"]

    return {"nodes": nodes, "output": {"tensor": previous_output}}, local_parameters


def infer(inputs, config_or_path, params_or_root, batch_size=128):
    """Run a batch of inputs and return flattened int32 logits."""
    config = _load_config(config_or_path)
    parameters = (
        load_parameters(config, params_or_root)
        if isinstance(params_or_root, (str, Path))
        else params_or_root
    )
    graph, values = (
        _legacy_graph(config, parameters)
        if config["schema_version"] == 1
        else (config, parameters)
    )
    images = np.asarray(inputs, dtype=np.int8).reshape(
        (-1, *config["input"]["shape"])
    )
    outputs = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        result = _execute(batch, graph, values)[0]
        outputs.append(result.reshape(len(batch), -1))
    return np.concatenate(outputs).astype(np.int32)


def infer_one(input_tensor, config, parameters, trace=False):
    """Run one input and optionally return every intermediate tensor."""
    config = validate_network(config)
    graph, values = (
        _legacy_graph(config, parameters)
        if config["schema_version"] == 1
        else (config, parameters)
    )
    image = np.asarray(input_tensor, dtype=np.int8).reshape(
        (1, *config["input"]["shape"])
    )
    result, traces = _execute(image, graph, values, trace)
    logits = result.reshape(-1).astype(np.int32)
    return (logits, traces) if trace else logits
