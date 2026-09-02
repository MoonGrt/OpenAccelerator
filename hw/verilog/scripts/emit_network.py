#!/usr/bin/env python3
"""Emit a SystemVerilog descriptor package from neutral DAG IR v2."""

import argparse
import json
from pathlib import Path


def integer_array(name: str, values: list[int]) -> str:
    """Format one unpacked SystemVerilog integer parameter array."""
    physical_values = values or [0]
    body = ", ".join(map(str, physical_values))
    return f"  localparam integer {name} [0:{len(physical_values) - 1}] = '{{{body}}};"


def padded_shape(shape: list[int]) -> list[int]:
    """Pad a supported tensor shape to the executor's four dimensions."""
    return list(shape) + [1] * (4 - len(shape))


def signed_int8_literal(value: int) -> str:
    return f"8'sd{value}" if value >= 0 else f"-8'sd{-value}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ir = json.loads(args.ir.read_text(encoding="utf-8"))
    nodes = ir["nodes"]
    tensors = ir["tensors"]
    parameters = ir["parameter_tensors"]
    parameter_bases = {parameter["id"]: parameter["element_offset"] for parameter in parameters}

    def node_values(function):
        return [function(node) for node in nodes]

    def binding(node: dict, role: str) -> int:
        parameter_id = node.get("parameters", {}).get(role)
        return parameter_bases.get(parameter_id, -1)

    def attribute(node: dict, name: str, default=0):
        return node.get("attrs", {}).get(name, default)

    def pair_attribute(node: dict, name: str, index: int, default=1):
        return attribute(node, name, [default, default])[index]

    def vector_attribute(
        node: dict,
        name: str,
        index: int,
        default: list[int],
    ) -> int:
        values = list(attribute(node, name, default))
        return values[index] if index < len(values) else default[index]

    def requantize_attribute(node: dict, name: str, default=-1):
        source = node.get("requantize")
        if source is None and node["op"] == "requantize":
            source = node.get("attrs", {})
        return (source or {}).get(name, default)

    def permutation_component(node: dict, index: int) -> int:
        order = list(attribute(node, "order", [0, 1, 2, 3]))
        return (order + [0, 1, 2, 3])[index]

    def gather_shape_value(node: dict, field: str) -> int:
        if node["op"] != "gather":
            return 0
        data = tensors[node["inputs"][0]]
        indices = tensors[node["inputs"][1]]
        axis = attribute(node, "axis")
        if field == "axis_dimension":
            return data["shape"][axis]
        if field == "inner_size":
            result = 1
            for dimension in data["shape"][axis + 1 :]:
                result *= dimension
            return result
        return indices["elements"]

    def requantize_shape_value(node: dict, field: str) -> int:
        axis = requantize_attribute(node, "axis", -1)
        if axis < 0:
            return 0 if field == "channels" else 1
        shape = tensors[node["output"]]["shape"]
        if field == "channels":
            return shape[axis]
        result = 1
        for dimension in shape[axis + 1 :]:
            result *= dimension
        return result

    array = ir["network_array"]
    lines = [
        "// Generated from neutral IR v2; do not edit.",
        "// Uniform descriptors may contain fields unused by a particular graph.",
        "/* verilator lint_off UNUSED */",
        "package OpenAccelDescriptorPkg;",
        f"  localparam integer OA_NODE_COUNT={len(nodes)};",
        f"  localparam integer OA_TENSOR_COUNT={len(tensors)};",
        f"  localparam integer OA_PARAM_COUNT={len(parameters)};",
        f"  localparam integer OA_INPUT_COUNT={ir['input_elements']};",
        f"  localparam integer OA_SCORE_COUNT={ir['score_count']};",
        f"  localparam integer OA_ARENA_WORDS={ir['activation_arena_words']};",
        f"  localparam integer OA_PARAM_ELEMENTS={max(1, ir['parameter_storage_words'])};",
        f"  localparam integer OA_OUTPUT_TENSOR={ir['output_tensor']};",
        f"  localparam integer OA_ARRAY_M={array['rows']};",
        f"  localparam integer OA_ARRAY_N={array['cols']};",
        f"  localparam integer OA_ARRAY_MAX_K={array['max_k']};",
        f"  localparam integer OA_MATRIX_WEIGHT_WIDTH={ir['matrix_weight_width']};",
        f"  localparam integer OA_MATRIX_SPARSE_2_OF_4={int(ir['matrix_sparse_2_of_4'])};",
    ]

    tensor_fields = {
        "OA_T_OFF": [tensor["arena_offset"] for tensor in tensors],
        "OA_T_E": [tensor["elements"] for tensor in tensors],
        "OA_T_RANK": [len(tensor["shape"]) for tensor in tensors],
        "OA_T_D0": [padded_shape(tensor["shape"])[0] for tensor in tensors],
        "OA_T_D1": [padded_shape(tensor["shape"])[1] for tensor in tensors],
        "OA_T_D2": [padded_shape(tensor["shape"])[2] for tensor in tensors],
        "OA_T_D3": [padded_shape(tensor["shape"])[3] for tensor in tensors],
        "OA_T_I32": [1 if tensor["dtype"] == "int32" else 0 for tensor in tensors],
    }
    for name, values in tensor_fields.items():
        lines.append(integer_array(name, values))

    parameter_fields = {
        "OA_P_BASE": [parameter["element_offset"] for parameter in parameters],
        "OA_P_COUNT": [parameter["count"] for parameter in parameters],
        "OA_P_STORAGE_BASE": [parameter["storage_word_offset"] for parameter in parameters],
        "OA_P_WORD_COUNT": [parameter["storage_words"] for parameter in parameters],
        "OA_P_WIDTH": [4 if parameter["dtype"] == "int32-le" else 1 for parameter in parameters],
        "OA_P_SIGNED": [0 if parameter["dtype"] == "uint8" else 1 for parameter in parameters],
        "OA_P_ENCODING": [parameter["encoding"] for parameter in parameters],
    }
    for name, values in parameter_fields.items():
        lines.append(integer_array(name, values))

    node_fields = {
        "OA_OP": node_values(lambda node: node["opcode"]),
        "OA_IN0": node_values(lambda node: node["inputs"][0]),
        "OA_IN1": node_values(lambda node: node["inputs"][1] if len(node["inputs"]) > 1 else -1),
        "OA_OUT": node_values(lambda node: node["output"]),
        "OA_TRANSPOSE_A": node_values(
            lambda node: 1 if attribute(node, "transpose_a", False) else 0
        ),
        "OA_TRANSPOSE_B": node_values(
            lambda node: 1 if attribute(node, "transpose_b", False) else 0
        ),
        "OA_WEIGHT": node_values(lambda node: binding(node, "weight")),
        "OA_BIAS": node_values(lambda node: binding(node, "bias")),
        "OA_GAMMA": node_values(lambda node: binding(node, "gamma")),
        "OA_BETA": node_values(lambda node: binding(node, "beta")),
        "OA_COSINE": node_values(lambda node: binding(node, "cosine")),
        "OA_SINE": node_values(lambda node: binding(node, "sine")),
        "OA_VOCAB_SIZE": node_values(lambda node: attribute(node, "vocab_size", 0)),
        "OA_EMBEDDING_DIM": node_values(lambda node: attribute(node, "embedding_dim", 0)),
        "OA_GATHER_AXIS_DIM": node_values(lambda node: gather_shape_value(node, "axis_dimension")),
        "OA_GATHER_INNER": node_values(lambda node: gather_shape_value(node, "inner_size")),
        "OA_GATHER_INDEX_COUNT": node_values(lambda node: gather_shape_value(node, "index_count")),
        "OA_VALUE": node_values(lambda node: binding(node, "value")),
        "OA_MULTIPLIER": node_values(lambda node: binding(node, "multiplier")),
        "OA_SHIFT": node_values(lambda node: binding(node, "shift")),
        "OA_KH": node_values(lambda node: pair_attribute(node, "kernel", 0)),
        "OA_KW": node_values(lambda node: pair_attribute(node, "kernel", 1)),
        "OA_SH": node_values(lambda node: pair_attribute(node, "stride", 0)),
        "OA_SW": node_values(lambda node: pair_attribute(node, "stride", 1)),
        "OA_DH": node_values(lambda node: pair_attribute(node, "dilation", 0)),
        "OA_DW": node_values(lambda node: pair_attribute(node, "dilation", 1)),
        "OA_PH": node_values(lambda node: pair_attribute(node, "padding", 0, default=0)),
        "OA_PW": node_values(lambda node: pair_attribute(node, "padding", 1, default=0)),
        "OA_PAD0": node_values(lambda node: vector_attribute(node, "padding", 0, [0, 0, 0, 0])),
        "OA_PAD1": node_values(lambda node: vector_attribute(node, "padding", 1, [0, 0, 0, 0])),
        "OA_PAD2": node_values(lambda node: vector_attribute(node, "padding", 2, [0, 0, 0, 0])),
        "OA_PAD3": node_values(lambda node: vector_attribute(node, "padding", 3, [0, 0, 0, 0])),
        "OA_CONSTANT": node_values(lambda node: attribute(node, "value", 0)),
        "OA_GROUPS": node_values(lambda node: attribute(node, "groups", 1)),
        "OA_OUT_FEATURES": node_values(lambda node: attribute(node, "out_features", 0)),
        "OA_PARAMETER": node_values(
            lambda node: attribute(
                node,
                "parameter",
                attribute(node, "output_scale", 0),
            )
        ),
        "OA_AXIS": node_values(lambda node: attribute(node, "axis", -1)),
        "OA_PERM0": node_values(lambda node: permutation_component(node, 0)),
        "OA_PERM1": node_values(lambda node: permutation_component(node, 1)),
        "OA_PERM2": node_values(lambda node: permutation_component(node, 2)),
        "OA_PERM3": node_values(lambda node: permutation_component(node, 3)),
        "OA_START0": node_values(lambda node: vector_attribute(node, "starts", 0, [0, 0, 0, 0])),
        "OA_START1": node_values(lambda node: vector_attribute(node, "starts", 1, [0, 0, 0, 0])),
        "OA_START2": node_values(lambda node: vector_attribute(node, "starts", 2, [0, 0, 0, 0])),
        "OA_START3": node_values(lambda node: vector_attribute(node, "starts", 3, [0, 0, 0, 0])),
        "OA_STEP0": node_values(lambda node: vector_attribute(node, "steps", 0, [1, 1, 1, 1])),
        "OA_STEP1": node_values(lambda node: vector_attribute(node, "steps", 1, [1, 1, 1, 1])),
        "OA_STEP2": node_values(lambda node: vector_attribute(node, "steps", 2, [1, 1, 1, 1])),
        "OA_STEP3": node_values(lambda node: vector_attribute(node, "steps", 3, [1, 1, 1, 1])),
        "OA_SCALE_H": node_values(lambda node: pair_attribute(node, "scale", 0)),
        "OA_SCALE_W": node_values(lambda node: pair_attribute(node, "scale", 1)),
        "OA_RQ_SHIFT": node_values(
            lambda node: parameter_bases.get(
                requantize_attribute(node, "shift"),
                -1,
            )
        ),
        "OA_RQ_CHANNEL_MULT": node_values(
            lambda node: parameter_bases.get(requantize_attribute(node, "multipliers"), -1)
        ),
        "OA_RQ_CHANNEL_SHIFT": node_values(
            lambda node: parameter_bases.get(requantize_attribute(node, "shifts"), -1)
        ),
        "OA_RQ_CHANNELS": node_values(lambda node: requantize_shape_value(node, "channels")),
        "OA_RQ_INNER": node_values(lambda node: requantize_shape_value(node, "inner")),
        "OA_RQ_MULT": node_values(lambda node: requantize_attribute(node, "multiplier", 0)),
        "OA_RQ_RIGHT": node_values(lambda node: requantize_attribute(node, "right_shift", 0)),
        "OA_RQ_DIV": node_values(lambda node: requantize_attribute(node, "divisor", 0)),
    }
    for name, values in node_fields.items():
        lines.append(integer_array(name, values))

    gelu_values = ", ".join(signed_int8_literal(value) for value in ir["gelu_q4_lut"])
    softmax_values = ", ".join(f"16'd{value}" for value in ir["softmax_q7_lut"])
    sigmoid_values = ", ".join(signed_int8_literal(value) for value in ir["sigmoid_q7_lut"])
    tanh_values = ", ".join(signed_int8_literal(value) for value in ir["tanh_q7_lut"])
    silu_values = ", ".join(signed_int8_literal(value) for value in ir["silu_q4_lut"])
    lines.append(f"  localparam logic signed [7:0] OA_GELU [0:255]='{{{gelu_values}}};")
    lines.append(f"  localparam logic [15:0] OA_SOFTMAX [0:255]='{{{softmax_values}}};")
    lines.append(f"  localparam logic signed [7:0] OA_SIGMOID [0:255]='{{{sigmoid_values}}};")
    lines.append(f"  localparam logic signed [7:0] OA_TANH [0:255]='{{{tanh_values}}};")
    lines.append(f"  localparam logic signed [7:0] OA_SILU [0:255]='{{{silu_values}}};")
    lines.extend(["endpackage", "/* verilator lint_on UNUSED */", ""])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
