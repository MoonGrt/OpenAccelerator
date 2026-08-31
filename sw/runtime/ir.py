#!/usr/bin/env python3
"""Lower validated schema-v2 networks into backend-neutral static DAG IR ABI v10."""

from __future__ import annotations

import json
import math
from pathlib import Path

from config import parameter_tensors, validate_network
from opcodes import OPCODE_ABI_VERSION, OPCODES

IR_ABI_VERSION = 10
VIEW_OPERATIONS = frozenset({"identity", "flatten", "reshape"})

PARAMETER_ENCODING_DENSE = 0
PARAMETER_ENCODING_INT32 = 1
PARAMETER_ENCODING_INT4 = 2
PARAMETER_ENCODING_SPARSE_2_OF_4 = 3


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


def _arena(tensors: list[dict], aliases: dict[int, int]) -> int:
    """Assign activation arena offsets with deterministic first-fit reuse."""
    free_blocks: list[tuple[int, int]] = []
    active_blocks: list[tuple[int, int, int]] = []
    high_watermark = 0

    for tensor in tensors:
        if tensor["id"] in aliases:
            source = tensors[aliases[tensor["id"]]]
            tensor["arena_offset"] = source["arena_offset"]
            tensor["storage_alias"] = source["id"]
            continue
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

    direct_view_aliases: dict[int, int] = {}
    for node in config["nodes"]:
        if node["op"] in VIEW_OPERATIONS:
            direct_view_aliases[tensor_ids[node["output"]]] = tensor_ids[node["inputs"][0]]

    view_aliases: dict[int, int] = {}
    for output, source in direct_view_aliases.items():
        while source in direct_view_aliases:
            source = direct_view_aliases[source]
        view_aliases[output] = source
        tensors[source]["last_use"] = max(tensors[source]["last_use"], tensors[output]["last_use"])

    arena_words = _arena(tensors, view_aliases)

    parameters = []
    parameter_base = 0
    parameter_storage_base = 0
    for specification in parameter_tensors(config):
        storage_bits = {
            "int4": 4,
            "int8": 8,
            "sparse2of4-int8": 6,
            "uint8": 8,
            "int32-le": 32,
        }[specification["dtype"]]
        encoding = {
            "int4": PARAMETER_ENCODING_INT4,
            "sparse2of4-int8": PARAMETER_ENCODING_SPARSE_2_OF_4,
            "int32-le": PARAMETER_ENCODING_INT32,
        }.get(specification["dtype"], PARAMETER_ENCODING_DENSE)
        storage_words = {
            PARAMETER_ENCODING_INT4: (specification["count"] + 7) // 8,
            PARAMETER_ENCODING_SPARSE_2_OF_4: specification["count"] // 4,
        }.get(encoding, specification["count"])
        parameters.append(
            {
                **specification,
                "element_offset": parameter_base,
                "storage_word_offset": parameter_storage_base,
                "storage_words": storage_words,
                "encoding": encoding,
                "storage_bits": storage_bits,
                "packed_bytes": (specification["count"] * storage_bits + 7) // 8,
            }
        )
        parameter_base += specification["count"]
        parameter_storage_base += storage_words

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

    parameters_by_id = {parameter["id"]: parameter for parameter in parameters}
    matrix_nodes = [node for node in lowered_nodes if node["op"] in {"linear", "matmul"}]

    def uses_int4_weights(node: dict) -> bool:
        """Return whether a Linear node binds a packed signed-int4 weight tensor."""
        weight_id = node.get("parameters", {}).get("weight")
        return (
            node["op"] == "linear"
            and weight_id is not None
            and parameters_by_id[weight_id]["encoding"] == PARAMETER_ENCODING_INT4
        )

    def uses_sparse_2_of_4_weights(node: dict) -> bool:
        """Return whether a Linear node binds canonical 2:4 sparse weights."""
        weight_id = node.get("parameters", {}).get("weight")
        return (
            node["op"] == "linear"
            and weight_id is not None
            and parameters_by_id[weight_id]["encoding"] == PARAMETER_ENCODING_SPARSE_2_OF_4
        )

    # The generic executor owns one shared matrix engine. It can be physically
    # int4 only when every matrix user consumes int4 Linear weights; a MatMul
    # tensor operand or any dense/sparse Linear requires the signed-int8 path.
    matrix_weight_width = 4 if matrix_nodes and all(map(uses_int4_weights, matrix_nodes)) else 8
    matrix_sparse_2_of_4 = bool(matrix_nodes and all(map(uses_sparse_2_of_4_weights, matrix_nodes)))

    return {
        "ir_version": 2,
        "ir_abi_version": IR_ABI_VERSION,
        "opcode_abi_version": OPCODE_ABI_VERSION,
        "name": config["name"],
        "input_tensor": 0,
        "output_tensor": output_tensor,
        "input_elements": elements(config["input"]["shape"]),
        "score_count": config["output"]["classes"],
        "activation_arena_words": arena_words,
        "parameter_elements": parameter_base,
        "parameter_storage_words": parameter_storage_base,
        "matrix_weight_width": matrix_weight_width,
        "matrix_sparse_2_of_4": matrix_sparse_2_of_4,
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


def compiler_report(ir: dict) -> dict:
    """Return a compact, deterministic summary intended for human review."""
    tensors_by_id = {tensor["id"]: tensor for tensor in ir["tensors"]}
    parameters_by_id = {parameter["id"]: parameter for parameter in ir["parameter_tensors"]}
    array = ir.get("network_array") or {"rows": 1, "cols": 1, "max_k": 1}
    conv_mac_lanes = (ir.get("network_compute") or {}).get("conv_mac_lanes", 1)
    depthwise_channel_lanes = (ir.get("network_compute") or {}).get("depthwise_channel_lanes", 1)

    def node_profile(node: dict) -> dict:
        operation = node["op"]
        inputs = [tensors_by_id[value] for value in node["inputs"]]
        output = tensors_by_id[node["output"]]
        output_elements = output["elements"]
        macs = 0
        arithmetic = output_elements
        if operation == "linear":
            macs = output_elements * inputs[0]["shape"][-1]
            arithmetic = macs
        elif operation == "matmul":
            macs = output_elements * inputs[0]["shape"][-1]
            arithmetic = macs
        elif operation in {"conv2d", "depthwise_conv2d", "pointwise_conv2d"}:
            groups = node["attrs"].get("groups", 1)
            channels_per_group = inputs[0]["shape"][0] // groups
            macs = output_elements * channels_per_group * math.prod(node["attrs"]["kernel"])
            arithmetic = macs
        elif operation in {"max_pool2d", "avg_pool2d"}:
            arithmetic = output_elements * math.prod(node["attrs"]["kernel"])
        elif operation in {"global_avg_pool2d", "reduce_sum", "reduce_mean", "reduce_max"}:
            arithmetic = inputs[0]["elements"]

        if operation in {"identity", "flatten", "reshape"}:
            arena_reads = arena_writes = 0
            arithmetic = 0
        elif operation == "matmul":
            arena_reads = 2 * macs
            arena_writes = output_elements
        elif macs:
            arena_reads = macs
            arena_writes = output_elements
        else:
            arena_reads = sum(value["elements"] for value in inputs)
            arena_writes = output_elements

        parameter_reads = 0
        for role, parameter_id in node.get("parameters", {}).items():
            parameter = parameters_by_id[parameter_id]
            if role == "weight" and macs:
                parameter_reads += macs
            elif role in {"bias", "shift", "multiplier", "gamma", "beta"}:
                parameter_reads += output_elements
            else:
                parameter_reads += parameter["count"]
        requantize = node.get("requantize")
        if requantize is None and operation == "requantize":
            requantize = node.get("attrs")
        if requantize:
            for role in ("shift", "multipliers", "shifts"):
                if role in requantize:
                    parameter_reads += output_elements

        estimated_cycles = 1 if operation in {"identity", "flatten", "reshape"} else arithmetic
        if operation in {"conv2d", "depthwise_conv2d", "pointwise_conv2d"}:
            reduction_taps = macs // output_elements
            output_channels = output["shape"][0]
            output_groups = (
                (output_elements // output_channels)
                * math.ceil(output_channels / depthwise_channel_lanes)
                if operation == "depthwise_conv2d"
                else output_elements
            )
            estimated_cycles = output_groups * math.ceil(reduction_taps / conv_mac_lanes)
        if operation in {"linear", "matmul"}:
            k = inputs[0]["shape"][-1]
            n = output["shape"][-1]
            m = output_elements // n
            estimated_cycles = blocked_matmul_cycles(
                m, n, k, array["rows"], array["cols"], array["max_k"]
            )
        mac_slots = estimated_cycles
        if operation in {"linear", "matmul"}:
            mac_slots *= array["rows"] * array["cols"]
        elif operation in {"conv2d", "depthwise_conv2d", "pointwise_conv2d"}:
            mac_slots *= conv_mac_lanes
            if operation == "depthwise_conv2d":
                mac_slots *= depthwise_channel_lanes
        return {
            "macs": macs,
            "mac_utilization_ppm": (macs * 1_000_000 // mac_slots) if mac_slots else 0,
            "arithmetic_operations": arithmetic,
            "arena_reads": arena_reads,
            "arena_writes": arena_writes,
            "parameter_reads": parameter_reads,
            "estimated_cycles": estimated_cycles,
        }

    def node_weight_encoding(node: dict) -> int:
        weight_id = node.get("parameters", {}).get("weight")
        return (
            parameters_by_id[weight_id]["encoding"]
            if weight_id is not None
            else PARAMETER_ENCODING_DENSE
        )

    profiles = [node_profile(node) for node in ir["nodes"]]
    return {
        "report_version": 2,
        "network": ir["name"],
        "ir_abi_version": ir["ir_abi_version"],
        "opcode_abi_version": ir["opcode_abi_version"],
        "network_kind": ir.get("network_kind"),
        "network_mapping": ir.get("network_mapping"),
        "network_array": ir.get("network_array"),
        "network_memory": ir.get("network_memory"),
        "network_compute": ir.get("network_compute"),
        "summary": {
            "nodes": len(ir["nodes"]),
            "tensors": len(ir["tensors"]),
            "activation_arena_words": ir["activation_arena_words"],
            "parameter_tensors": len(ir["parameter_tensors"]),
            "parameter_elements": ir["parameter_elements"],
            "parameter_storage_words": ir["parameter_storage_words"],
            "matrix_weight_width": ir["matrix_weight_width"],
            "matrix_sparse_2_of_4": ir["matrix_sparse_2_of_4"],
            "scalar_workload": ir["workload_cycles_scalar"],
            "macs": sum(profile["macs"] for profile in profiles),
            "arena_reads": sum(profile["arena_reads"] for profile in profiles),
            "arena_writes": sum(profile["arena_writes"] for profile in profiles),
            "parameter_reads": sum(profile["parameter_reads"] for profile in profiles),
            "estimated_node_cycles": sum(profile["estimated_cycles"] for profile in profiles),
        },
        "nodes": [
            {
                "index": node["index"],
                "name": node["name"],
                "op": node["op"],
                "inputs": [tensors_by_id[value]["name"] for value in node["inputs"]],
                "output": tensors_by_id[node["output"]]["name"],
                "output_shape": tensors_by_id[node["output"]]["shape"],
                "weight_encoding": node_weight_encoding(node),
                "profile": profiles[node["index"]],
            }
            for node in ir["nodes"]
        ],
        "tensors": [
            {
                "id": tensor["id"],
                "name": tensor["name"],
                "shape": tensor["shape"],
                "dtype": tensor["dtype"],
                "producer": tensor["producer"],
                "last_use": tensor["last_use"],
                "arena_offset": tensor["arena_offset"],
                "elements": tensor["elements"],
            }
            for tensor in ir["tensors"]
        ],
        "parameters": [
            {
                "id": parameter["id"],
                "name": parameter["name"],
                "dtype": parameter["dtype"],
                "shape": parameter["shape"],
                "elements": parameter["count"],
                "element_offset": parameter["element_offset"],
                "storage_word_offset": parameter["storage_word_offset"],
                "storage_words": parameter["storage_words"],
                "encoding": parameter["encoding"],
            }
            for parameter in ir["parameter_tensors"]
        ],
    }


def write_compiler_report(path: Path, ir: dict) -> None:
    path.write_text(
        json.dumps(compiler_report(ir), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
