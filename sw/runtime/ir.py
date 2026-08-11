#!/usr/bin/env python3
"""Lower schema-v1 network JSON into a backend-neutral sequential IR.

The IR deliberately contains only integers and fixed-size shapes.  HDL backends
consume this file at generation/elaboration time; it is never interpreted by the
host runtime while a model is running.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from config import parameter_counts, validate_network


OPCODES = {
    "conv2d": 1,
    "depthwise_conv2d": 2,
    "pointwise_conv2d": 3,
    "identity": 4,
    "relu": 5,
    "relu6": 6,
    "leaky_relu": 7,
    "hard_swish": 8,
    "gelu_approx": 9,
    "max_pool2d": 10,
    "avg_pool2d": 11,
    "global_avg_pool2d": 12,
    "flatten": 13,
    "linear": 14,
    "layer_norm": 15,
}


def gelu_q4_lut() -> list[int]:
    """Canonical signed-int8 Q4 GELU table, with ties rounded away from zero."""
    table = []
    for qvalue in range(-128, 128):
        value = qvalue / 16.0
        gelu = 0.5 * value * (1.0 + math.tanh(
            math.sqrt(2.0 / math.pi) * (value + 0.044715 * value ** 3)))
        scaled = gelu * 16.0
        rounded = math.floor(scaled + 0.5) if scaled >= 0 else math.ceil(scaled - 0.5)
        table.append(max(-128, min(127, rounded)))
    return table


def elements(shape: list[int]) -> int:
    return math.prod(shape)


def chw(shape: list[int]) -> tuple[int, int, int]:
    if len(shape) == 3:
        return shape[0], shape[1], shape[2]
    return shape[0], 1, 1


def compile_network(config: dict) -> dict:
    """Return deterministic neutral IR for one validated sequential network."""
    config = validate_network(config)
    result = []
    for index, layer in enumerate(config["layers"]):
        in_c, in_h, in_w = chw(layer["input_shape"])
        out_c, out_h, out_w = chw(layer["output_shape"])
        kernel = layer.get("kernel", [1, 1])
        stride = layer.get("stride", [1, 1])
        params = layer.get("parameters", {})
        weight = params.get("weight", {})
        bias = params.get("bias", {})
        requantize = layer.get("requantize")
        result.append({
            "index": index,
            "name": layer["name"],
            "op": layer["op"],
            "opcode": OPCODES[layer["op"]],
            "input": {"c": in_c, "h": in_h, "w": in_w,
                      "elements": elements(layer["input_shape"])},
            "output": {"c": out_c, "h": out_h, "w": out_w,
                       "elements": elements(layer["output_shape"])},
            "kernel": {"h": kernel[0], "w": kernel[1]},
            "stride": {"h": stride[0], "w": stride[1]},
            "groups": layer.get("groups", 1),
            "parameter": layer.get("parameter", layer.get("output_scale", 0)),
            "weight_kind": 0 if weight.get("file") == "kernels.bin" else
                           (1 if weight else -1),
            "weight_offset": weight.get("offset", 0),
            "weight_count": weight.get("count", 0),
            "bias_offset": bias.get("offset", 0),
            "bias_count": bias.get("count", 0),
            "shift_offset": requantize["offset"] if requantize else -1,
            "final": index == len(config["layers"]) - 1,
        })
    counts = parameter_counts(config)
    return {
        "ir_version": 1,
        "name": config["name"],
        "input_elements": elements(config["input"]["shape"]),
        "score_count": config["output"]["classes"],
        "max_tensor_elements": max(
            [elements(config["input"]["shape"])] +
            [layer["output"]["elements"] for layer in result]),
        "parameter_counts": counts,
        "gelu_q4_lut": gelu_q4_lut(),
        "layers": result,
    }


def write_ir(path: Path, ir: dict) -> None:
    path.write_text(json.dumps(ir, indent=2, sort_keys=True) + "\n", encoding="utf-8")
