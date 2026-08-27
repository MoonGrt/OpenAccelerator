#!/usr/bin/env python3
"""Lower neutral network IR into a static CNN component graph."""

from __future__ import annotations

import json
import re
from pathlib import Path

STRUCTURE_ABI_VERSION = 2

FAMILIES = {
    "conv2d": "convolution",
    "depthwise_conv2d": "convolution",
    "pointwise_conv2d": "convolution",
    "relu": "activation",
    "relu6": "activation",
    "leaky_relu": "activation",
    "hard_swish": "activation",
    "gelu_approx": "activation",
    "sigmoid": "activation",
    "tanh": "activation",
    "silu": "activation",
    "max_pool2d": "pooling",
    "avg_pool2d": "pooling",
    "global_avg_pool2d": "reduction",
    "linear": "linear",
    "layer_norm": "normalization",
    "batch_norm2d": "normalization",
    "tensor_mul": "tensor",
    "tensor_max": "tensor",
    "tensor_min": "tensor",
    "reduce_sum": "reduction",
    "reduce_max": "reduction",
    "pad2d": "tensor",
    "slice": "tensor",
    "resize_nearest2d": "tensor",
    "concat": "tensor",
    "flatten": "view",
    "reshape": "view",
    "identity": "view",
}


def _identifier(index: int, name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_") or "node"
    return f"u_n{index:02d}_{clean}"


def compile_structure(ir: dict, mapping: str) -> dict:
    """Return a deterministic component/tensor graph for a CNN IR."""
    if mapping not in {"structural", "shared"}:
        raise ValueError(f"unsupported CNN mapping {mapping!r}")

    producer_by_tensor = {node["output"]: node["index"] for node in ir["nodes"]}
    storage_offset = 0
    storage_for_tensor: dict[int, int] = {}
    buffers = []
    nodes = []
    for tensor in ir["tensors"]:
        producer = producer_by_tensor.get(tensor["id"])
        producer_node = ir["nodes"][producer] if producer is not None else None
        is_view = producer_node is not None and producer_node["op"] in {
            "flatten",
            "reshape",
            "identity",
        }
        if is_view:
            source_id = producer_node["inputs"][0]
            storage_for_tensor[tensor["id"]] = storage_for_tensor[source_id]
            continue
        width = 32 if tensor["dtype"] == "int32" else 8
        storage_for_tensor[tensor["id"]] = tensor["id"]
        buffers.append(
            {
                "tensor": tensor["id"],
                "name": tensor["name"],
                "elements": tensor["elements"],
                "width": width,
                "storage_offset": storage_offset,
                "readers": [],
                "read_ports": 1,
            }
        )
        storage_offset += tensor["elements"]

    # Views alias their source storage. Count the actual downstream node
    # readers against that physical buffer; the view control node itself does
    # not consume a data port.
    readers_by_storage = {item["tensor"]: [] for item in buffers}
    for node in ir["nodes"]:
        if node["op"] in {"flatten", "reshape", "identity"}:
            continue
        for tensor_id in node["inputs"]:
            readers_by_storage[storage_for_tensor[tensor_id]].append(node["index"])
    for buffer in buffers:
        readers = sorted(set(readers_by_storage[buffer["tensor"]]))
        buffer["readers"] = readers
        buffer["read_ports"] = max(1, len(readers))

    for node in ir["nodes"]:
        operation = node["op"]
        if operation not in FAMILIES:
            raise ValueError(
                f"CNN structural mapping does not support node {node['name']!r} ({operation})"
            )
        dependencies = sorted(
            {
                producer_by_tensor[tensor_id]
                for tensor_id in node["inputs"]
                if tensor_id in producer_by_tensor
            }
        )
        nodes.append(
            {
                "index": node["index"],
                "name": node["name"],
                "instance": _identifier(node["index"], node["name"]),
                "op": operation,
                "family": FAMILIES[operation],
                "inputs": node["inputs"],
                "input_storage": [storage_for_tensor[value] for value in node["inputs"]],
                "input_bases": [
                    next(
                        item["storage_offset"]
                        for item in buffers
                        if item["tensor"] == storage_for_tensor[value]
                    )
                    for value in node["inputs"]
                ],
                "output": node["output"],
                "output_storage": storage_for_tensor[node["output"]],
                "output_base": next(
                    item["storage_offset"]
                    for item in buffers
                    if item["tensor"] == storage_for_tensor[node["output"]]
                ),
                "dependencies": dependencies,
                "attrs": node["attrs"],
                "parameters": node["parameters"],
                "requantize": node["requantize"],
            }
        )

    families = sorted({node["family"] for node in nodes if node["family"] != "view"})
    engines = (
        [{"instance": f"u_shared_{family}", "family": family} for family in families]
        if mapping == "shared"
        else []
    )
    return {
        "structure_abi_version": STRUCTURE_ABI_VERSION,
        "mapping": mapping,
        "name": ir["name"],
        "input_tensor": ir["input_tensor"],
        "output_tensor": ir["output_tensor"],
        "storage_words": storage_offset,
        "buffers": buffers,
        "tensor_storage": {
            str(tensor_id): storage_id
            for tensor_id, storage_id in sorted(storage_for_tensor.items())
        },
        "nodes": nodes,
        "shared_engines": engines,
    }


def write_structure(path: Path, structure: dict) -> None:
    path.write_text(
        json.dumps(structure, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
