#!/usr/bin/env python3
"""Emit a SystemVerilog descriptor package from neutral DAG IR v2."""

import argparse
import json
from pathlib import Path


def integer_array(name: str, values: list[int]) -> str:
    """Format one unpacked SystemVerilog integer parameter array."""
    body = ", ".join(map(str, values))
    return f"  localparam integer {name} [0:{len(values) - 1}] = '{{{body}}};"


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
    parameter_bases = {
        parameter["id"]: parameter["element_offset"] for parameter in parameters
    }

    def node_values(function):
        return [function(node) for node in nodes]

    def binding(node: dict, role: str) -> int:
        parameter_id = node.get("parameters", {}).get(role)
        return parameter_bases.get(parameter_id, -1)

    def attribute(node: dict, name: str, default=0):
        return node.get("attrs", {}).get(name, default)

    def pair_attribute(node: dict, name: str, index: int, default=1):
        return attribute(node, name, [default, default])[index]

    def requantize_attribute(node: dict, name: str, default=-1):
        source = node.get("requantize")
        if source is None and node["op"] == "requantize":
            source = node.get("attrs", {})
        return (source or {}).get(name, default)

    def permutation_component(node: dict, index: int) -> int:
        order = list(attribute(node, "order", [0, 1, 2, 3]))
        return (order + [0, 1, 2, 3])[index]

    array = ir["network_array"]
    lines = [
        "// Generated from neutral IR v2; do not edit.",
        "package OpenAccelDescriptorPkg;",
        f"  localparam integer OA_NODE_COUNT={len(nodes)};",
        f"  localparam integer OA_TENSOR_COUNT={len(tensors)};",
        f"  localparam integer OA_PARAM_COUNT={len(parameters)};",
        f"  localparam integer OA_INPUT_COUNT={ir['input_elements']};",
        f"  localparam integer OA_SCORE_COUNT={ir['score_count']};",
        f"  localparam integer OA_ARENA_WORDS={ir['activation_arena_words']};",
        f"  localparam integer OA_PARAM_ELEMENTS={max(1, ir['parameter_elements'])};",
        f"  localparam integer OA_OUTPUT_TENSOR={ir['output_tensor']};",
        f"  localparam integer OA_ARRAY_M={array['rows']};",
        f"  localparam integer OA_ARRAY_N={array['cols']};",
        f"  localparam integer OA_ARRAY_MAX_K={array['max_k']};",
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
        "OA_P_WIDTH": [
            4 if parameter["dtype"] == "int32-le" else 1
            for parameter in parameters
        ],
        "OA_P_SIGNED": [
            0 if parameter["dtype"] == "uint8" else 1
            for parameter in parameters
        ],
    }
    for name, values in parameter_fields.items():
        lines.append(integer_array(name, values))

    node_fields = {
        "OA_OP": node_values(lambda node: node["opcode"]),
        "OA_IN0": node_values(lambda node: node["inputs"][0]),
        "OA_IN1": node_values(
            lambda node: node["inputs"][1] if len(node["inputs"]) > 1 else -1
        ),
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
        "OA_VALUE": node_values(lambda node: binding(node, "value")),
        "OA_KH": node_values(lambda node: pair_attribute(node, "kernel", 0)),
        "OA_KW": node_values(lambda node: pair_attribute(node, "kernel", 1)),
        "OA_SH": node_values(lambda node: pair_attribute(node, "stride", 0)),
        "OA_SW": node_values(lambda node: pair_attribute(node, "stride", 1)),
        "OA_PH": node_values(
            lambda node: pair_attribute(node, "padding", 0, default=0)
        ),
        "OA_PW": node_values(
            lambda node: pair_attribute(node, "padding", 1, default=0)
        ),
        "OA_GROUPS": node_values(lambda node: attribute(node, "groups", 1)),
        "OA_OUT_FEATURES": node_values(
            lambda node: attribute(node, "out_features", 0)
        ),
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
        "OA_RQ_SHIFT": node_values(
            lambda node: parameter_bases.get(
                requantize_attribute(node, "shift"),
                -1,
            )
        ),
        "OA_RQ_MULT": node_values(
            lambda node: requantize_attribute(node, "multiplier", 0)
        ),
        "OA_RQ_RIGHT": node_values(
            lambda node: requantize_attribute(node, "right_shift", 0)
        ),
        "OA_RQ_DIV": node_values(
            lambda node: requantize_attribute(node, "divisor", 0)
        ),
    }
    for name, values in node_fields.items():
        lines.append(integer_array(name, values))

    gelu_values = ", ".join(
        signed_int8_literal(value) for value in ir["gelu_q4_lut"]
    )
    softmax_values = ", ".join(
        f"16'd{value}" for value in ir["softmax_q7_lut"]
    )
    lines.append(
        "  localparam logic signed [7:0] OA_GELU [0:255]="
        f"'{{{gelu_values}}};"
    )
    lines.append(
        "  localparam logic [15:0] OA_SOFTMAX [0:255]="
        f"'{{{softmax_values}}};"
    )
    lines.extend(["endpackage", ""])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
