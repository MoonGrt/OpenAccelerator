#!/usr/bin/env python3
"""Lower neutral network IR into a static CNN component graph."""

from __future__ import annotations

import json
import re
from pathlib import Path

from opcodes import OPCODES

STRUCTURE_ABI_VERSION = 9

FUSABLE_PRODUCERS = {
    "conv2d",
    "depthwise_conv2d",
    "pointwise_conv2d",
    "linear",
}
FUSABLE_ACTIVATIONS = {"relu", "relu6", "leaky_relu", "hard_swish"}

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
    "layer_norm_affine": "normalization",
    "rms_norm": "normalization",
    "batch_norm2d": "normalization",
    "tensor_add": "tensor",
    "tensor_mul": "tensor",
    "tensor_max": "tensor",
    "tensor_min": "tensor",
    "reduce_sum": "reduction",
    "reduce_mean": "reduction",
    "reduce_max": "reduction",
    "pad2d": "tensor",
    "slice": "tensor",
    "resize_nearest2d": "tensor",
    "permute": "tensor",
    "concat": "tensor",
    "parameter_add": "tensor",
    "requantize": "tensor",
    "flatten": "view",
    "reshape": "view",
    "identity": "view",
}

COMPONENTS = {
    "convolution": "ConvNode",
    "activation": "ActivationNode",
    "pooling": "PoolNode",
    "linear": "LinearNode",
    "normalization": "NormalizationNode",
    "reduction": "ReductionNode",
    "tensor": "TensorNode",
    "view": "TensorView",
}


def _identifier(index: int, name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_") or "node"
    return f"u_n{index:02d}_{clean}"


def compile_structure(ir: dict, mapping: str) -> dict:
    """Return a deterministic component/tensor graph for a CNN IR."""
    if mapping not in {"structural", "shared"}:
        raise ValueError(f"unsupported CNN mapping {mapping!r}")

    producer_by_tensor = {node["output"]: node["index"] for node in ir["nodes"]}
    consumers_by_tensor: dict[int, list[int]] = {}
    for node in ir["nodes"]:
        for tensor_id in node["inputs"]:
            consumers_by_tensor.setdefault(tensor_id, []).append(node["index"])

    # Fuse only shape-preserving, single-consumer activations. The producer writes directly into
    # the activation's output buffer and the original activation node becomes a zero-copy control
    # view. Keeping both graph nodes preserves stable dependency IDs and debug visibility while
    # removing the intermediate tensor traversal from the hardware schedule.
    fusion_child_by_parent: dict[int, int] = {}
    fusion_parent_by_child: dict[int, int] = {}
    for child in ir["nodes"]:
        if child["op"] not in FUSABLE_ACTIVATIONS or len(child["inputs"]) != 1:
            continue
        parent_index = producer_by_tensor.get(child["inputs"][0])
        if parent_index is None:
            continue
        parent = ir["nodes"][parent_index]
        parent_tensor = ir["tensors"][parent["output"]]
        child_tensor = ir["tensors"][child["output"]]
        if (
            parent["op"] in FUSABLE_PRODUCERS
            and parent_tensor["dtype"] == "int8"
            and parent_tensor["shape"] == child_tensor["shape"]
            and consumers_by_tensor.get(parent["output"], []) == [child["index"]]
        ):
            fusion_child_by_parent[parent_index] = child["index"]
            fusion_parent_by_child[child["index"]] = parent_index
    storage_offset = 0
    storage_for_tensor: dict[int, int] = {}
    buffers = []
    nodes = []
    fused_storage_aliases = {
        ir["nodes"][parent]["output"]: ir["nodes"][child]["output"]
        for parent, child in fusion_child_by_parent.items()
    }
    for tensor in ir["tensors"]:
        # A fused producer writes directly into its activation child's tensor.
        # Alias the otherwise dead intermediate tensor instead of allocating a
        # physical buffer that can never be read.
        if tensor["id"] in fused_storage_aliases:
            storage_for_tensor[tensor["id"]] = fused_storage_aliases[tensor["id"]]
            continue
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
        if (
            node["op"] in {"flatten", "reshape", "identity"}
            or node["index"] in fusion_parent_by_child
        ):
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
        fused_child_index = fusion_child_by_parent.get(node["index"])
        fused_child = ir["nodes"][fused_child_index] if fused_child_index is not None else None
        bypassed = node["index"] in fusion_parent_by_child
        effective_family = "view" if bypassed else FAMILIES[operation]
        effective_component = COMPONENTS[effective_family]
        output_tensor = fused_child["output"] if fused_child is not None else node["output"]
        nodes.append(
            {
                "index": node["index"],
                "name": node["name"],
                "instance": _identifier(node["index"], node["name"]),
                "op": operation,
                "execution_opcode": OPCODES["identity"] if bypassed else node["opcode"],
                "family": effective_family,
                "component": effective_component,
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
                "output_storage": storage_for_tensor[output_tensor],
                "output_base": next(
                    item["storage_offset"]
                    for item in buffers
                    if item["tensor"] == storage_for_tensor[output_tensor]
                ),
                "fused_activation": fused_child["opcode"] if fused_child is not None else -1,
                "fused_parameter": (
                    int(fused_child.get("attrs", {}).get("parameter", 0))
                    if fused_child is not None
                    else 0
                ),
                "fused_child": fused_child_index if fused_child_index is not None else -1,
                "dependencies": dependencies,
                "attrs": node["attrs"],
                "parameters": node["parameters"],
                "requantize": node["requantize"],
            }
        )

    families = sorted({node["family"] for node in nodes if node["family"] != "view"})
    engines = (
        [
            {
                "instance": f"u_shared_{family}",
                "family": family,
                "component": COMPONENTS[family],
            }
            for family in families
        ]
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
        "conv_mac_lanes": ir.get("network_compute", {}).get("conv_mac_lanes", 1),
        "depthwise_channel_lanes": ir.get("network_compute", {}).get(
            "depthwise_channel_lanes", 1
        ),
        "buffers": buffers,
        "tensor_storage": {
            str(tensor_id): storage_id
            for tensor_id, storage_id in sorted(storage_for_tensor.items())
        },
        "nodes": nodes,
        "shared_engines": engines,
        "fusions": [
            {"producer": parent, "activation": child}
            for parent, child in sorted(fusion_child_by_parent.items())
        ],
    }


def write_structure(path: Path, structure: dict) -> None:
    path.write_text(
        json.dumps(structure, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
