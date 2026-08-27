#!/usr/bin/env python3
"""Lower validated schema-v2 networks into backend-neutral static DAG IR ABI v4."""

from __future__ import annotations

import json
import math
from pathlib import Path

from config import parameter_tensors, validate_network

IR_ABI_VERSION = 4

OPCODE_NAMES = (
    "conv2d",
    "depthwise_conv2d",
    "pointwise_conv2d",
    "identity",
    "relu",
    "relu6",
    "leaky_relu",
    "hard_swish",
    "gelu_approx",
    "max_pool2d",
    "avg_pool2d",
    "global_avg_pool2d",
    "flatten",
    "linear",
    "layer_norm",
    "reshape",
    "permute",
    "tensor_add",
    "parameter_add",
    "matmul",
    "requantize",
    "softmax",
    "reduce_mean",
    "layer_norm_affine",
    "concat",
    "batch_norm2d",
    "sigmoid",
    "tanh",
    "silu",
    "tensor_mul",
    "tensor_max",
    "tensor_min",
    "reduce_sum",
    "reduce_max",
    "pad2d",
    "slice",
    "resize_nearest2d",
)
OPCODES = {name: index + 1 for index, name in enumerate(OPCODE_NAMES)}


def gelu_q4_lut() -> list[int]:
    """Build the canonical signed-int8 Q4 GELU lookup table."""
    table = []
    for quantized in range(-128, 128):
        value = quantized / 16
        gelu = 0.5 * value * (1 + math.tanh(math.sqrt(2 / math.pi) * (value + 0.044715 * value**3)))
        scaled = gelu * 16
        rounded = math.floor(scaled + 0.5) if scaled >= 0 else math.ceil(scaled - 0.5)
        table.append(max(-128, min(127, rounded)))
    return table


def softmax_q7_lut() -> list[int]:
    """Build exp(-difference / 16) in unsigned Q0.15."""
    return [int(math.floor(math.exp(-difference / 16) * 32767 + 0.5)) for difference in range(256)]


def sigmoid_q7_lut() -> list[int]:
    """Build sigmoid for signed Q4 input and unsigned Q0.7 output."""
    return [
        min(127, max(0, int(math.floor((1 / (1 + math.exp(-value / 16))) * 128 + 0.5))))
        for value in range(-128, 128)
    ]


def tanh_q7_lut() -> list[int]:
    """Build tanh for signed Q4 input and signed Q0.7 output."""
    table = []
    for value in range(-128, 128):
        scaled = math.tanh(value / 16) * 128
        rounded = math.floor(scaled + 0.5) if scaled >= 0 else math.ceil(scaled - 0.5)
        table.append(max(-128, min(127, rounded)))
    return table


def silu_q4_lut() -> list[int]:
    """Build SiLU for signed Q4 input and signed Q4 output."""
    table = []
    for value in range(-128, 128):
        scaled = value / (1 + math.exp(-value / 16))
        rounded = math.floor(scaled + 0.5) if scaled >= 0 else math.ceil(scaled - 0.5)
        table.append(max(-128, min(127, rounded)))
    return table


def elements(shape: list[int]) -> int:
    return math.prod(shape)


def blocked_matmul_cycles(
    m: int,
    n: int,
    k: int,
    rows: int,
    cols: int,
    max_k: int,
) -> int:
    """Return scheduler cycles for one blocked MatMul, excluding dispatch."""
    if min(m, n, k, rows, cols, max_k) <= 0:
        raise ValueError("matrix dimensions must be positive")

    cycles = 0
    for row_base in range(0, m, rows):
        active_rows = min(rows, m - row_base)
        for column_base in range(0, n, cols):
            active_cols = min(cols, n - column_base)
            for reduction_base in range(0, k, max_k):
                active_k = min(max_k, k - reduction_base)
                # Configuration, A/B loading, start, clear, skewed compute/drain,
                # and row-major result output each consume cycles.
                cycles += (
                    1
                    + active_rows * active_k
                    + active_k * active_cols
                    + 1
                    + 1
                    + (active_k + active_rows + active_cols - 2)
                    + active_rows * active_cols
                )
    return cycles


def strides(shape: list[int]) -> list[int]:
    """Return contiguous row-major strides for a tensor shape."""
    result = []
    stride = 1
    for size in reversed(shape):
        result.append(stride)
        stride *= size
    return list(reversed(result))


def _arena(tensors: list[dict], _nodes: list[dict]) -> int:
    """Assign activation arena offsets with deterministic first-fit reuse."""
    free_blocks: list[tuple[int, int]] = []
    active_blocks: list[tuple[int, int, int]] = []
    high_watermark = 0

    for tensor in tensors:
        producer = tensor["producer"]
        still_active = []
        for last_use, offset, size in active_blocks:
            if last_use < producer:
                free_blocks.append((offset, size))
            else:
                still_active.append((last_use, offset, size))
        active_blocks = still_active
        free_blocks.sort()

        size = tensor["elements"]
        selected = None
        for index, (offset, capacity) in enumerate(free_blocks):
            if capacity >= size:
                selected = (index, offset, capacity)
                break

        if selected is None:
            offset = high_watermark
            high_watermark += size
        else:
            index, offset, capacity = selected
            free_blocks.pop(index)
            if capacity > size:
                free_blocks.append((offset + size, capacity - size))

        tensor["arena_offset"] = offset
        active_blocks.append((tensor["last_use"], offset, size))

    return high_watermark


def compile_network(config: dict) -> dict:
    """Validate and lower a schema-v2 network into backend-neutral IR."""
    config = validate_network(config)

    tensor_ids = {"input": 0}
    tensors = [
        {
            "id": 0,
            "name": "input",
            "shape": config["input"]["shape"],
            "dtype": "int8",
            "frac_bits": 7,
            "producer": 0,
            "last_use": 0,
        }
    ]

    for producer, node in enumerate(config["nodes"], 1):
        tensor_id = len(tensors)
        tensor_ids[node["output"]] = tensor_id
        tensors.append(
            {
                "id": tensor_id,
                "name": node["output"],
                "shape": node["output_shape"],
                "dtype": node["output_dtype"],
                "frac_bits": node.get("output_frac_bits"),
                "producer": producer,
                "last_use": producer,
            }
        )

    for consumer, node in enumerate(config["nodes"], 1):
        for input_name in node["inputs"]:
            tensor = tensors[tensor_ids[input_name]]
            tensor["last_use"] = max(tensor["last_use"], consumer)

    output_tensor = tensor_ids[config["output"]["tensor"]]
    tensors[output_tensor]["last_use"] = len(config["nodes"]) + 1
    for tensor in tensors:
        tensor["elements"] = elements(tensor["shape"])
        tensor["strides"] = strides(tensor["shape"])

    arena_words = _arena(tensors, config["nodes"])

    parameters = []
    parameter_base = 0
    for specification in parameter_tensors(config):
        parameters.append({**specification, "element_offset": parameter_base})
        parameter_base += specification["count"]

    lowered_nodes = []
    scalar_workload = 0
    for index, node in enumerate(config["nodes"]):
        inputs = [tensor_ids[name] for name in node["inputs"]]
        output = tensor_ids[node["output"]]
        operation = node["op"]
        lowered = {
            "index": index,
            "name": node["name"],
            "op": operation,
            "opcode": OPCODES[operation],
            "inputs": inputs,
            "output": output,
            "attrs": node.get("attrs", {}),
            "parameters": node.get("parameters", {}),
            "requantize": node.get("requantize"),
        }

        if operation == "linear":
            scalar_workload += tensors[output]["elements"] * tensors[inputs[0]]["shape"][-1]
        elif operation in {"conv2d", "depthwise_conv2d", "pointwise_conv2d"}:
            groups = lowered["attrs"].get("groups", 1)
            channels_per_group = tensors[inputs[0]]["shape"][0] // groups
            scalar_workload += (
                tensors[output]["elements"]
                * channels_per_group
                * math.prod(lowered["attrs"]["kernel"])
            )
        elif operation == "matmul":
            scalar_workload += tensors[output]["elements"] * tensors[inputs[0]]["shape"][-1]
        else:
            scalar_workload += tensors[output]["elements"]

        lowered_nodes.append(lowered)

    return {
        "ir_version": 2,
        "ir_abi_version": IR_ABI_VERSION,
        "name": config["name"],
        "input_tensor": 0,
        "output_tensor": output_tensor,
        "input_elements": elements(config["input"]["shape"]),
        "score_count": config["output"]["classes"],
        "activation_arena_words": arena_words,
        "parameter_elements": parameter_base,
        "parameter_tensors": parameters,
        "tensors": tensors,
        "nodes": lowered_nodes,
        "workload_cycles_scalar": scalar_workload,
        "gelu_q4_lut": gelu_q4_lut(),
        "sigmoid_q7_lut": sigmoid_q7_lut(),
        "tanh_q7_lut": tanh_q7_lut(),
        "silu_q4_lut": silu_q4_lut(),
        "softmax_q7_lut": softmax_q7_lut(),
    }


def write_ir(path: Path, ir: dict) -> None:
    path.write_text(
        json.dumps(ir, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
