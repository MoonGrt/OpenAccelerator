#!/usr/bin/env python3
"""Emit a static component-mapped CNN top from neutral IR and structure IR."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


def s32(value: int) -> str:
    return f"32'sd{value}" if value >= 0 else f"-32'sd{-value}"


def shape3(tensor: dict) -> tuple[int, int, int]:
    values = list(tensor["shape"])
    return tuple((values + [1, 1, 1])[:3])


def literal8(value: int) -> str:
    return f"8'sd{value}" if value >= 0 else f"-8'sd{-value}"


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ir", type=Path, required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ir = json.loads(args.ir.read_text(encoding="utf-8"))
    structure = json.loads(args.structure.read_text(encoding="utf-8"))
    nodes = structure["nodes"]
    tensors = {tensor["id"]: tensor for tensor in ir["tensors"]}
    parameters = {item["id"]: item for item in ir["parameter_tensors"]}
    mapping = structure["mapping"]
    conv_mac_lanes = ir.get("network_compute", {}).get("conv_mac_lanes", 1)
    depthwise_channel_lanes = ir.get("network_compute", {}).get("depthwise_channel_lanes", 1)
    if conv_mac_lanes not in {1, 2, 4, 8}:
        parser.error(f"invalid convolution MAC lane count {conv_mac_lanes}")
    if depthwise_channel_lanes not in {1, 2, 4, 8}:
        parser.error(f"invalid depthwise channel lane count {depthwise_channel_lanes}")
    if mapping not in {"structural", "shared"}:
        parser.error(f"invalid CNN mapping {mapping!r}")

    input_buffer = next(
        item
        for item in structure["buffers"]
        if item["tensor"] == structure["tensor_storage"][str(ir["input_tensor"])]
    )
    output_node = next(node for node in nodes if node["output"] == ir["output_tensor"])
    output_base = output_node["output_base"]

    lines = [
        f"// Generated {mapping} CNN mapping for {ir['name']}; do not edit.",
        "// Compiler-validated tensor bounds use uniform integer descriptors.",
        "/* verilator lint_off WIDTH */",
        "/* verilator lint_off UNUSED */",
        "// The generated package and its only consumer intentionally share one file.",
        "/* verilator lint_off DECLFILENAME */",
        "package OpenAccelCnnPkg;",
        "  localparam logic signed [7:0] OA_GELU [0:255] = '{"
        + ", ".join(literal8(value) for value in ir["gelu_q4_lut"])
        + "};",
        "  localparam logic signed [7:0] OA_SIGMOID [0:255] = '{"
        + ", ".join(literal8(value) for value in ir["sigmoid_q7_lut"])
        + "};",
        "  localparam logic signed [7:0] OA_TANH [0:255] = '{"
        + ", ".join(literal8(value) for value in ir["tanh_q7_lut"])
        + "};",
        "  localparam logic signed [7:0] OA_SILU [0:255] = '{"
        + ", ".join(literal8(value) for value in ir["silu_q4_lut"])
        + "};",
        "endpackage",
        "/* verilator lint_on DECLFILENAME */",
        "",
        "module OpenAccelNetwork #(parameter integer ACTIVATION_BANKS = 4,",
        "                          parameter integer PARAMETER_BANKS = 4) (",
        "  input wire clk, input wire reset, input wire enable,",
        "  input wire param_valid, output wire param_ready,",
        "  input wire [15:0] param_id, input wire signed [31:0] param_data,",
        "  input wire input_valid, output wire input_ready,",
        "  input wire signed [7:0] input_data,",
        "  output wire score_valid, input wire score_ready,",
        "  output wire [15:0] score_index, output wire signed [31:0] score_data,",
        "  output wire class_valid, input wire class_ready,",
        "  output wire [15:0] class_data",
        ");",
        "  import OpenAccelCnnPkg::*;",
        f"  localparam integer OA_NODE_COUNT = {len(nodes)};",
        f"  localparam integer OA_PARAM_COUNT = {len(parameters)};",
        f"  localparam integer OA_PARAM_SLOTS = {max(1, len(parameters))};",
        f"  localparam integer OA_PARAM_ELEMENTS = {max(1, ir['parameter_storage_words'])};",
        f"  localparam integer OA_STORAGE_WORDS = {max(1, structure['storage_words'])};",
        f"  localparam integer OA_INPUT_COUNT = {ir['input_elements']};",
        f"  localparam integer OA_SCORE_COUNT = {ir['score_count']};",
        f"  localparam integer OA_CONV_MAC_LANES = {conv_mac_lanes};",
        f"  localparam integer OA_DEPTHWISE_CHANNEL_LANES = {depthwise_channel_lanes};",
        "  localparam integer OA_STORAGE_BANK_DEPTH =",
        "      (OA_STORAGE_WORDS + ACTIVATION_BANKS - 1) / ACTIVATION_BANKS;",
        "  reg signed [31:0] tensor_storage",
        "      [0:ACTIVATION_BANKS-1][0:OA_STORAGE_BANK_DEPTH-1];",
        "  function automatic signed [31:0] tensor_read(input integer address);",
        "    tensor_read = tensor_storage[address % ACTIVATION_BANKS]",
        "                                [address / ACTIVATION_BANKS];",
        "  endfunction",
        "  reg [OA_NODE_COUNT-1:0] node_started;",
        "  reg [OA_NODE_COUNT-1:0] node_complete;",
        "  reg running;",
        "  reg class_phase;",
        "  integer input_count;",
        "  integer score_count;",
        "  wire parameters_full;",
        "  wire argmax_input_ready;",
        "  wire argmax_output_valid;",
        "  wire [15:0] argmax_output_index;",
        "  initial begin",
        "    if (ACTIVATION_BANKS < 1 ||",
        "        (ACTIVATION_BANKS & (ACTIVATION_BANKS - 1)) != 0)",
        '      $fatal(1, "ACTIVATION_BANKS must be a positive power of two");',
        "  end",
    ]
    pbase = [parameters[index]["element_offset"] for index in range(len(parameters))] or [0]
    pcount = [parameters[index]["count"] for index in range(len(parameters))] or [0]
    pstoragebase = [
        parameters[index]["storage_word_offset"] for index in range(len(parameters))
    ] or [0]
    pwords = [parameters[index]["storage_words"] for index in range(len(parameters))] or [0]
    pencoding = [parameters[index]["encoding"] for index in range(len(parameters))] or [0]
    psigned = [
        0 if parameters[index]["dtype"] == "uint8" else 1 for index in range(len(parameters))
    ] or [1]
    pwidth = [
        4 if parameters[index]["dtype"] == "int32-le" else 1 for index in range(len(parameters))
    ] or [1]
    lines += [
        f"  localparam integer OA_P_BASE [0:OA_PARAM_SLOTS-1] = '{{{', '.join(map(str, pbase))}}};",
        f"  localparam integer OA_P_COUNT [0:OA_PARAM_SLOTS-1] = '{{{', '.join(map(str, pcount))}}};",
        f"  localparam integer OA_P_STORAGE_BASE [0:OA_PARAM_SLOTS-1] = '{{{', '.join(map(str, pstoragebase))}}};",
        f"  localparam integer OA_P_WORD_COUNT [0:OA_PARAM_SLOTS-1] = '{{{', '.join(map(str, pwords))}}};",
        f"  localparam integer OA_P_SIGNED [0:OA_PARAM_SLOTS-1] = '{{{', '.join(map(str, psigned))}}};",
        f"  localparam integer OA_P_WIDTH [0:OA_PARAM_SLOTS-1] = '{{{', '.join(map(str, pwidth))}}};",
        f"  localparam integer OA_P_ENCODING [0:OA_PARAM_SLOTS-1] = '{{{', '.join(map(str, pencoding))}}};",
        "",
        "  assign input_ready = !running && parameters_full && enable && !param_valid;",
        f"  assign score_valid = running && node_complete[{output_node['index']}] && !class_phase && argmax_input_ready;",
        "  assign score_index = score_count[15:0];",
        f"  assign score_data = tensor_read({output_base} + score_count);",
        "  assign class_valid = class_phase && argmax_output_valid;",
        "  assign class_data = argmax_output_index;",
        "",
        "  ArgMax #(",
        "      .DATA_WIDTH(32), .ELEMENTS(OA_SCORE_COUNT), .INDEX_WIDTH(16)",
        "  ) u_argmax (",
        "      .clk(clk), .reset(reset),",
        "      .input_valid(score_valid && score_ready),",
        "      .input_ready(argmax_input_ready), .input_data(score_data),",
        "      .output_valid(argmax_output_valid),",
        "      .output_ready(class_valid && class_ready),",
        "      .output_index(argmax_output_index)",
        "  );",
        "",
    ]

    def parameter_base(node: dict, role: str) -> int:
        pid = node.get("parameters", {}).get(role)
        return parameters[pid]["element_offset"] if pid is not None else -1

    def parameter_encoding(node: dict, role: str) -> int:
        pid = node.get("parameters", {}).get(role)
        return parameters[pid]["encoding"] if pid is not None else 0

    def node_config(node: dict) -> dict[str, int]:
        in0 = tensors[node["inputs"][0]]
        in1 = tensors[node["inputs"][1]] if len(node["inputs"]) > 1 else None
        out = tensors[node["output"]]
        in_d = shape3(in0)
        out_d = shape3(out)
        attrs = node.get("attrs", {})
        kernel = attrs.get("kernel", [1, 1])
        stride = attrs.get("stride", [1, 1])
        padding = attrs.get("padding", [0, 0])
        dilation = attrs.get("dilation", [1, 1])
        starts = (attrs.get("starts", []) + [0, 0, 0])[:3]
        steps = (attrs.get("steps", []) + [1, 1, 1])[:3]
        scale = attrs.get("scale", [1, 1])
        weight_base = parameter_base(node, "weight")
        if weight_base < 0:
            weight_base = parameter_base(node, "multiplier")
        # Weighted nodes carry requantization beside ``attrs``.  A standalone
        # requantize node stores the same contract directly in ``attrs``.
        requantize = node.get("requantize")
        if requantize is None and node["op"] == "requantize":
            requantize = attrs
        requantize = requantize or {}
        requant_axis = requantize.get("axis", -1)
        requant_channels = out["shape"][requant_axis] if requant_axis >= 0 else 0
        requant_inner = math.prod(out["shape"][requant_axis + 1 :]) if requant_axis >= 0 else 1
        requant_shift_pid = requantize.get("shifts", requantize.get("shift"))
        requant_multiplier_pid = requantize.get("multipliers")
        return {
            "op": node["execution_opcode"],
            "fused_activation": node.get("fused_activation", -1),
            "fused_parameter": node.get("fused_parameter", 0),
            "in0_base": node["input_bases"][0],
            "in1_base": node["input_bases"][1] if len(node["input_bases"]) > 1 else 0,
            "out_base": node["output_base"],
            "in0_elements": in0["elements"],
            "in1_elements": in1["elements"] if in1 else 0,
            "out_elements": out["elements"],
            "in_rank": len(in0["shape"]),
            "in_d0": in_d[0],
            "in_d1": in_d[1],
            "in_d2": in_d[2],
            "out_d0": out_d[0],
            "out_d1": out_d[1],
            "out_d2": out_d[2],
            "kernel_h": kernel[0],
            "kernel_w": kernel[1],
            "stride_h": stride[0],
            "stride_w": stride[1],
            "padding_h": padding[0],
            "padding_w": padding[1],
            "dilation_h": dilation[0],
            "dilation_w": dilation[1],
            "pad_top": padding[0],
            "pad_bottom": padding[1] if len(padding) > 2 else padding[0],
            "pad_left": padding[2] if len(padding) > 2 else padding[1],
            "pad_right": padding[3] if len(padding) > 3 else padding[1],
            "start0": starts[0],
            "start1": starts[1],
            "start2": starts[2],
            "step0": steps[0],
            "step1": steps[1],
            "step2": steps[2],
            "scale_h": scale[0],
            "scale_w": scale[1],
            "axis": attrs.get("axis", -1),
            "groups": attrs.get("groups", 1),
            "parameter": attrs.get("parameter", attrs.get("output_scale", 0)),
            "constant": attrs.get("value", 0),
            "rq_multiplier": requantize.get("multiplier", 0),
            "rq_right_shift": requantize.get("right_shift", 0),
            "rq_divisor": requantize.get("divisor", 0),
            "rq_multiplier_base": (
                parameters[requant_multiplier_pid]["element_offset"]
                if requant_multiplier_pid is not None
                else -1
            ),
            "rq_shift_base": (
                parameters[requant_shift_pid]["element_offset"]
                if requant_shift_pid is not None
                else -1
            ),
            "rq_channels": requant_channels,
            "rq_inner": requant_inner,
            "weight_base": weight_base,
            "bias_base": parameter_base(node, "bias"),
            "shift_base": parameter_base(node, "shift"),
            "gamma_base": parameter_base(node, "gamma"),
            "beta_base": parameter_base(node, "beta"),
            "output_int32": 1 if out["dtype"] == "int32" else 0,
        }

    configs = {node["index"]: node_config(node) for node in nodes}
    engine_specs: list[dict] = []

    def ready_expression(node: dict) -> str:
        terms = ["running", f"!node_started[{node['index']}]"]
        terms += [f"node_complete[{dep}]" for dep in node["dependencies"]]
        return " && ".join(terms)

    if mapping == "structural":
        for node in nodes:
            engine_specs.append(
                {
                    "name": node["instance"],
                    "nodes": [node],
                    "start": ready_expression(node),
                    "selected": str(node["index"]),
                    "family": node["family"],
                }
            )
    else:
        for engine in structure["shared_engines"]:
            family_nodes = [node for node in nodes if node["family"] == engine["family"]]
            engine_specs.append(
                {
                    "name": engine["instance"],
                    "nodes": family_nodes,
                    "family": engine["family"],
                    "shared": True,
                }
            )
        for node in nodes:
            if node["family"] == "view":
                engine_specs.append(
                    {
                        "name": node["instance"],
                        "nodes": [node],
                        "start": ready_expression(node),
                        "selected": str(node["index"]),
                        "family": "view",
                    }
                )

    parameter_ports: dict[tuple[int, str], int] = {}
    for engine_index, spec in enumerate(engine_specs):
        for role in ("weight", "bias", "shift", "gamma", "beta", "rq_multiplier", "rq_shift"):
            if any(configs[node["index"]][f"{role}_base"] >= 0 for node in spec["nodes"]):
                parameter_ports[(engine_index, role)] = len(parameter_ports)
        if spec["family"] == "convolution":
            for lane in range(conv_mac_lanes):
                parameter_ports[(engine_index, f"conv_weight_{lane}")] = len(parameter_ports)
            if any(node["op"] == "depthwise_conv2d" for node in spec["nodes"]):
                for channel_lane in range(depthwise_channel_lanes):
                    parameter_ports[(engine_index, f"depth_bias_{channel_lane}")] = len(
                        parameter_ports
                    )
                    for tap_lane in range(conv_mac_lanes):
                        parameter_ports[
                            (engine_index, f"depth_weight_{channel_lane}_{tap_lane}")
                        ] = len(parameter_ports)
    parameter_read_ports = max(1, len(parameter_ports))
    lines += [
        f"  localparam integer OA_PARAMETER_READ_PORTS = {parameter_read_ports};",
        "  wire [31:0] parameter_read_address [0:OA_PARAMETER_READ_PORTS-1];",
        "  wire signed [31:0] parameter_read_data [0:OA_PARAMETER_READ_PORTS-1];",
        "  wire signed [31:0] parameter_read_storage_data [0:OA_PARAMETER_READ_PORTS-1];",
        "  wire [1:0] parameter_read_encoding [0:OA_PARAMETER_READ_PORTS-1];",
        "",
        "  ParameterStore #(",
        "      .READ_PORTS(OA_PARAMETER_READ_PORTS),",
        "      .BANKS(PARAMETER_BANKS),",
        "      .PARAM_COUNT(OA_PARAM_COUNT), .PARAM_SLOTS(OA_PARAM_SLOTS),",
        "      .PARAM_ELEMENTS(OA_PARAM_ELEMENTS),",
        "      .PARAM_BASE(OA_P_BASE), .PARAM_SIZE(OA_P_COUNT),",
        "      .PARAM_STORAGE_BASE(OA_P_STORAGE_BASE), .PARAM_WORD_COUNT(OA_P_WORD_COUNT),",
        "      .PARAM_WIDTH(OA_P_WIDTH), .PARAM_SIGNED(OA_P_SIGNED),",
        "      .PARAM_ENCODING(OA_P_ENCODING)",
        "  ) parameter_store (",
        "      .clk(clk), .reset(reset),",
        "      .accept_enable(!running && input_count == 0),",
        "      .param_valid(param_valid), .param_ready(param_ready),",
        "      .param_id(param_id), .param_data(param_data), .full(parameters_full),",
        "      .read_address(parameter_read_address), .read_data(parameter_read_data),",
        "      .read_storage_data(parameter_read_storage_data),",
        "      .read_encoding(parameter_read_encoding)",
        "  );",
        "",
    ]
    if not parameter_ports:
        lines += ["  assign parameter_read_address[0] = 0;", ""]

    def emit_config_assign(prefix: str, config: dict) -> list[str]:
        result = []
        for key, value in config.items():
            if key == "output_int32":
                result.append(f"      {prefix}_{key} = 1'b{value};")
            else:
                result.append(f"      {prefix}_{key} = {s32(value)};")
        return result

    for engine_index, spec in enumerate(engine_specs):
        name = safe(spec["name"])
        shared = spec.get("shared", False)
        engine_weight_width = (
            4
            if spec["family"] == "linear"
            and all(parameter_encoding(node, "weight") == 2 for node in spec["nodes"])
            else 8
        )
        weight_port = parameter_ports.get((engine_index, "weight"))
        bias_port = parameter_ports.get((engine_index, "bias"))
        shift_port = parameter_ports.get((engine_index, "shift"))
        gamma_port = parameter_ports.get((engine_index, "gamma"))
        beta_port = parameter_ports.get((engine_index, "beta"))
        requant_multiplier_port = parameter_ports.get((engine_index, "rq_multiplier"))
        requant_shift_port = parameter_ports.get((engine_index, "rq_shift"))
        conv_weight_ports = [
            parameter_ports.get((engine_index, f"conv_weight_{lane}"))
            for lane in range(conv_mac_lanes)
        ]
        depthwise_bias_ports = [
            parameter_ports.get((engine_index, f"depth_bias_{channel_lane}"))
            for channel_lane in range(depthwise_channel_lanes)
        ]
        depthwise_weight_ports = [
            [
                parameter_ports.get((engine_index, f"depth_weight_{channel_lane}_{tap_lane}"))
                for tap_lane in range(conv_mac_lanes)
            ]
            for channel_lane in range(depthwise_channel_lanes)
        ]
        lines += [
            f"  // {spec['family']} engine: " + ", ".join(n["name"] for n in spec["nodes"]),
            f"  // Physical Linear/MatMul weight datapath: {engine_weight_width} bits.",
        ]
        if shared:
            lines += [
                f"  integer {name}_candidate;",
                f"  integer {name}_active;",
            ]
        lines += [
            f"  wire {name}_start;",
            f"  wire signed [31:0] {name}_selected;",
            f"  wire {name}_busy;",
            f"  wire {name}_done;",
        ]
        for key in configs[spec["nodes"][0]["index"]]:
            kind = "reg" if shared else "wire"
            width = kind if key == "output_int32" else f"{kind} signed [31:0]"
            lines.append(f"  {width} {name}_{key};")
        if shared:
            lines += [
                "  always @(*) begin",
                f"    {name}_candidate = -1;",
            ]
            for node in reversed(spec["nodes"]):
                lines.append(
                    f"    if ({ready_expression(node)}) {name}_candidate = {node['index']};"
                )
            lines += [
                "  end",
                f"  assign {name}_start = !{name}_busy && {name}_candidate >= 0;",
                f"  assign {name}_selected = {name}_busy ? {name}_active : {name}_candidate;",
            ]
        else:
            lines += [
                f"  assign {name}_start = {spec['start']};",
                f"  assign {name}_selected = {spec['selected']};",
            ]
        lines += [
            f"  wire [31:0] {name}_activation_address0, {name}_activation_address1;",
            f"  wire signed [31:0] {name}_activation_data0 = tensor_read({name}_activation_address0);",
            f"  wire signed [31:0] {name}_activation_data1 = tensor_read({name}_activation_address1);",
            f"  wire [31:0] {name}_conv_activation_address [0:OA_CONV_MAC_LANES-1];",
            f"  wire signed [31:0] {name}_conv_activation_data [0:OA_CONV_MAC_LANES-1];",
            f"  wire [31:0] {name}_conv_weight_address [0:OA_CONV_MAC_LANES-1];",
            f"  wire signed [31:0] {name}_conv_weight_data [0:OA_CONV_MAC_LANES-1];",
            f"  wire [31:0] {name}_depthwise_activation_address "
            "[0:OA_DEPTHWISE_CHANNEL_LANES-1][0:OA_CONV_MAC_LANES-1];",
            f"  wire signed [31:0] {name}_depthwise_activation_data "
            "[0:OA_DEPTHWISE_CHANNEL_LANES-1][0:OA_CONV_MAC_LANES-1];",
            f"  wire [31:0] {name}_depthwise_weight_address "
            "[0:OA_DEPTHWISE_CHANNEL_LANES-1][0:OA_CONV_MAC_LANES-1];",
            f"  wire signed [31:0] {name}_depthwise_weight_data "
            "[0:OA_DEPTHWISE_CHANNEL_LANES-1][0:OA_CONV_MAC_LANES-1];",
            f"  wire [31:0] {name}_depthwise_bias_address [0:OA_DEPTHWISE_CHANNEL_LANES-1];",
            f"  wire signed [31:0] {name}_depthwise_bias_data [0:OA_DEPTHWISE_CHANNEL_LANES-1];",
            f"  wire [31:0] {name}_weight_address, {name}_bias_address;",
            f"  wire [31:0] {name}_shift_address, {name}_gamma_address, {name}_beta_address;",
            f"  wire [31:0] {name}_requant_multiplier_address, {name}_requant_shift_address;",
        ]
        for lane in range(conv_mac_lanes):
            lines.append(
                f"  assign {name}_conv_activation_data[{lane}] = "
                f"tensor_read({name}_conv_activation_address[{lane}]);"
            )
            port = conv_weight_ports[lane]
            if port is None:
                lines.append(f"  assign {name}_conv_weight_data[{lane}] = 32'sd0;")
            else:
                lines += [
                    f"  assign parameter_read_address[{port}] = "
                    f"{name}_weight_base < 0 ? 0 : {name}_conv_weight_address[{lane}];",
                    f"  assign {name}_conv_weight_data[{lane}] = parameter_read_data[{port}];",
                ]
        for channel_lane in range(depthwise_channel_lanes):
            bias_lane_port = depthwise_bias_ports[channel_lane]
            if bias_lane_port is None:
                lines.append(f"  assign {name}_depthwise_bias_data[{channel_lane}] = 32'sd0;")
            else:
                lines += [
                    f"  assign parameter_read_address[{bias_lane_port}] = "
                    f"{name}_bias_base < 0 ? 0 : "
                    f"{name}_depthwise_bias_address[{channel_lane}];",
                    f"  assign {name}_depthwise_bias_data[{channel_lane}] = "
                    f"parameter_read_data[{bias_lane_port}];",
                ]
            for tap_lane in range(conv_mac_lanes):
                lines.append(
                    f"  assign {name}_depthwise_activation_data[{channel_lane}]"
                    f"[{tap_lane}] = tensor_read("
                    f"{name}_depthwise_activation_address[{channel_lane}][{tap_lane}]);"
                )
                weight_lane_port = depthwise_weight_ports[channel_lane][tap_lane]
                if weight_lane_port is None:
                    lines.append(
                        f"  assign {name}_depthwise_weight_data[{channel_lane}]"
                        f"[{tap_lane}] = 32'sd0;"
                    )
                else:
                    lines += [
                        f"  assign parameter_read_address[{weight_lane_port}] = "
                        f"{name}_weight_base < 0 ? 0 : "
                        f"{name}_depthwise_weight_address[{channel_lane}][{tap_lane}];",
                        f"  assign {name}_depthwise_weight_data[{channel_lane}]"
                        f"[{tap_lane}] = parameter_read_data[{weight_lane_port}];",
                    ]
        if weight_port is not None:
            lines.append(
                f"  assign parameter_read_address[{weight_port}] = "
                f"{name}_weight_base < 0 ? 0 : {name}_weight_address;"
            )
        if bias_port is not None:
            lines.append(
                f"  assign parameter_read_address[{bias_port}] = "
                f"{name}_bias_base < 0 ? 0 : {name}_bias_address;"
            )
        if shift_port is not None:
            lines.append(
                f"  assign parameter_read_address[{shift_port}] = "
                f"{name}_shift_base < 0 ? 0 : {name}_shift_address;"
            )
        if gamma_port is not None:
            lines.append(
                f"  assign parameter_read_address[{gamma_port}] = "
                f"{name}_gamma_base < 0 ? 0 : {name}_gamma_address;"
            )
        if beta_port is not None:
            lines.append(
                f"  assign parameter_read_address[{beta_port}] = "
                f"{name}_beta_base < 0 ? 0 : {name}_beta_address;"
            )
        if requant_multiplier_port is not None:
            lines.append(
                f"  assign parameter_read_address[{requant_multiplier_port}] = "
                f"{name}_rq_multiplier_base < 0 ? 0 : {name}_requant_multiplier_address;"
            )
        if requant_shift_port is not None:
            lines.append(
                f"  assign parameter_read_address[{requant_shift_port}] = "
                f"{name}_rq_shift_base < 0 ? 0 : {name}_requant_shift_address;"
            )
        weight_data = f"parameter_read_data[{weight_port}]" if weight_port is not None else "32'sd0"
        bias_data = f"parameter_read_data[{bias_port}]" if bias_port is not None else "32'sd0"
        gamma_data = f"parameter_read_data[{gamma_port}]" if gamma_port is not None else "32'sd0"
        beta_data = f"parameter_read_data[{beta_port}]" if beta_port is not None else "32'sd0"
        requant_multiplier_data = (
            f"parameter_read_data[{requant_multiplier_port}]"
            if requant_multiplier_port is not None
            else "32'sd0"
        )
        lines += [
            f"  wire signed [31:0] {name}_weight_data = {weight_data};",
            f"  wire signed [31:0] {name}_bias_data = {bias_data};",
            f"  wire signed [31:0] {name}_gamma_data = {gamma_data};",
            f"  wire signed [31:0] {name}_beta_data = {beta_data};",
            f"  wire signed [31:0] {name}_requant_multiplier_data = {requant_multiplier_data};",
            f"  wire [7:0] {name}_gelu_index;",
            f"  wire signed [7:0] {name}_gelu_data = "
            f"{name}_op == 27 ? OA_SIGMOID[{name}_gelu_index] : "
            f"({name}_op == 28 ? OA_TANH[{name}_gelu_index] : "
            f"({name}_op == 29 ? OA_SILU[{name}_gelu_index] : OA_GELU[{name}_gelu_index]));",
            f"  wire {name}_write_valid;",
            f"  wire {name}_write_ready;",
            f"  wire [31:0] {name}_write_address;",
            f"  wire signed [31:0] {name}_write_data;",
        ]
        if shared:
            lines += [
                "  reg _unused_" + name + ";",
                "  always @(*) begin",
                f"    _unused_{name} = 0;",
            ]
            defaults = {key: 0 for key in configs[spec["nodes"][0]["index"]]}
            defaults["weight_base"] = defaults["bias_base"] = defaults["shift_base"] = -1
            defaults["rq_multiplier_base"] = defaults["rq_shift_base"] = -1
            defaults["gamma_base"] = defaults["beta_base"] = -1
            lines += emit_config_assign(name, defaults)
            lines.append(f"    case ({name}_selected)")
            for node in spec["nodes"]:
                lines.append(f"      {node['index']}: begin")
                lines += emit_config_assign(name, configs[node["index"]])
                lines.append("      end")
            lines += ["      default: begin end", "    endcase", "  end"]
        else:
            for key, value in configs[spec["nodes"][0]["index"]].items():
                literal = f"1'b{value}" if key == "output_int32" else s32(value)
                lines.append(f"  assign {name}_{key} = {literal};")

        connection_keys = [
            "op",
            "fused_activation",
            "fused_parameter",
            "in0_base",
            "in1_base",
            "out_base",
            "in0_elements",
            "in1_elements",
            "out_elements",
            "in_d0",
            "in_d1",
            "in_d2",
            "out_d0",
            "out_d1",
            "out_d2",
            "in_rank",
            "kernel_h",
            "kernel_w",
            "stride_h",
            "stride_w",
            "padding_h",
            "padding_w",
            "dilation_h",
            "dilation_w",
            "pad_top",
            "pad_bottom",
            "pad_left",
            "pad_right",
            "start0",
            "start1",
            "start2",
            "step0",
            "step1",
            "step2",
            "scale_h",
            "scale_w",
            "axis",
            "groups",
            "parameter",
            "constant",
            "rq_multiplier",
            "rq_right_shift",
            "rq_divisor",
            "rq_multiplier_base",
            "rq_shift_base",
            "rq_channels",
            "rq_inner",
            "weight_base",
            "bias_base",
            "shift_base",
            "gamma_base",
            "beta_base",
            "output_int32",
        ]
        shift_data = f"parameter_read_data[{shift_port}][5:0]" if shift_port is not None else "6'd0"
        requant_shift_data = (
            f"parameter_read_data[{requant_shift_port}][5:0]"
            if requant_shift_port is not None
            else "6'd0"
        )
        lines += [
            f"  OpenAccelCnnNode #(.NODE_INDEX({spec['nodes'][0]['index']}), "
            f".ARRAY_M({ir['network_array']['rows']}), "
            f".ARRAY_N({ir['network_array']['cols']}), "
            f".ARRAY_MAX_K({ir['network_array']['max_k']}), "
            f".WEIGHT_WIDTH({engine_weight_width}), "
            f".CONV_MAC_LANES(OA_CONV_MAC_LANES), "
            f".DEPTHWISE_CHANNEL_LANES(OA_DEPTHWISE_CHANNEL_LANES), "
            f".USE_MATMUL({1 if spec['family'] == 'linear' else 0})) {name} (",
            f"    .clk(clk), .reset(reset), .start({name}_start), .busy({name}_busy), .done({name}_done),",
        ]
        for key in connection_keys:
            lines.append(f"    .cfg_{key}({name}_{key}),")
        lines += [
            f"    .activation_address0({name}_activation_address0), .activation_data0({name}_activation_data0),",
            f"    .activation_address1({name}_activation_address1), .activation_data1({name}_activation_data1),",
            f"    .weight_address({name}_weight_address), .weight_data({name}_weight_data),",
            f"    .conv_activation_address({name}_conv_activation_address),",
            f"    .conv_activation_data({name}_conv_activation_data),",
            f"    .conv_weight_address({name}_conv_weight_address),",
            f"    .conv_weight_data({name}_conv_weight_data),",
            f"    .depthwise_activation_address({name}_depthwise_activation_address),",
            f"    .depthwise_activation_data({name}_depthwise_activation_data),",
            f"    .depthwise_weight_address({name}_depthwise_weight_address),",
            f"    .depthwise_weight_data({name}_depthwise_weight_data),",
            f"    .depthwise_bias_address({name}_depthwise_bias_address),",
            f"    .depthwise_bias_data({name}_depthwise_bias_data),",
            f"    .bias_address({name}_bias_address), .bias_data({name}_bias_data),",
            f"    .shift_address({name}_shift_address), .shift_data({shift_data}),",
            f"    .requant_multiplier_address({name}_requant_multiplier_address),",
            f"    .requant_multiplier_data({name}_requant_multiplier_data),",
            f"    .requant_shift_address({name}_requant_shift_address),",
            f"    .requant_shift_data({requant_shift_data}),",
            f"    .gamma_address({name}_gamma_address), .gamma_data({name}_gamma_data),",
            f"    .beta_address({name}_beta_address), .beta_data({name}_beta_data),",
            f"    .gelu_index({name}_gelu_index), .gelu_data({name}_gelu_data),",
            f"    .write_valid({name}_write_valid), .write_ready({name}_write_ready),",
            f"    .write_address({name}_write_address),",
            f"    .write_data({name}_write_data)",
            "  );",
            "",
        ]

    # One physical write port per activation bank. A losing engine retains its
    # ready/valid request and retries; lower engine index has priority.
    for engine_index, spec in enumerate(engine_specs):
        name = safe(spec["name"])
        blockers = []
        for earlier_spec in engine_specs[:engine_index]:
            earlier = safe(earlier_spec["name"])
            blockers.append(
                f"({earlier}_write_valid && "
                f"({earlier}_write_address % ACTIVATION_BANKS == "
                f"{name}_write_address % ACTIVATION_BANKS))"
            )
        blocked = " || ".join(blockers) if blockers else "1'b0"
        lines.append(
            f"  assign {name}_write_ready = {name}_write_address < OA_STORAGE_WORDS && !({blocked});"
        )
    lines.append("")

    lines += [
        "  always @(posedge clk) begin",
        "    if (reset) begin",
        "      running <= 0; class_phase <= 0; input_count <= 0; score_count <= 0;",
        "      node_started <= 0; node_complete <= 0;",
    ]
    for spec in engine_specs:
        if spec.get("shared", False):
            lines.append(f"      {safe(spec['name'])}_active <= -1;")
    lines += [
        "    end else begin",
        "      if (input_valid && input_ready) begin",
        f"        tensor_storage[({input_buffer['storage_offset']} + input_count) % ACTIVATION_BANKS]",
        f"                      [({input_buffer['storage_offset']} + input_count) / ACTIVATION_BANKS]",
        "            <= {{24{input_data[7]}}, input_data};",
        "        if (input_count == OA_INPUT_COUNT - 1) begin",
        "          input_count <= 0; running <= 1; class_phase <= 0; score_count <= 0;",
        "          node_started <= 0; node_complete <= 0;",
        "        end else input_count <= input_count + 1;",
        "      end",
    ]
    for spec in engine_specs:
        name = safe(spec["name"])
        if spec.get("shared", False):
            lines += [
                f"      if ({name}_start) begin",
                f"        {name}_active <= {name}_candidate;",
                f"        node_started[{name}_candidate] <= 1;",
                "      end",
                f"      if ({name}_done) node_complete[{name}_active] <= 1;",
            ]
        else:
            node_id = spec["nodes"][0]["index"]
            lines += [
                f"      if ({name}_start) node_started[{node_id}] <= 1;",
                f"      if ({name}_done) node_complete[{node_id}] <= 1;",
            ]
        lines += [
            f"      if ({name}_write_valid && {name}_write_ready)",
            f"        tensor_storage[{name}_write_address % ACTIVATION_BANKS]",
            f"                      [{name}_write_address / ACTIVATION_BANKS] <= {name}_write_data;",
        ]
    # Accepted writes must target distinct banks. Contending valid requests
    # are legal because the losing engine observes ready=0 and retries.
    for left_index, left_spec in enumerate(engine_specs):
        left = safe(left_spec["name"])
        for right_spec in engine_specs[left_index + 1 :]:
            right = safe(right_spec["name"])
            lines += [
                f"      if ({left}_write_valid && {left}_write_ready &&",
                f"          {right}_write_valid && {right}_write_ready)",
                f"        assert ({left}_write_address % ACTIVATION_BANKS !=",
                f"                {right}_write_address % ACTIVATION_BANKS)",
                '          else $error("CNN arena accepted two writes for one bank");',
            ]
    lines += [
        "      if (score_valid && score_ready) begin",
        "        if (score_count == OA_SCORE_COUNT - 1) begin",
        "          class_phase <= 1;",
        "        end else score_count <= score_count + 1;",
        "      end",
        "      if (class_valid && class_ready) begin",
        "        running <= 0; class_phase <= 0; input_count <= 0; score_count <= 0;",
        "        node_started <= 0; node_complete <= 0;",
        "      end",
        "    end",
        "  end",
        "endmodule",
        "/* verilator lint_on UNUSED */",
        "/* verilator lint_on WIDTH */",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
