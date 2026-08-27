#!/usr/bin/env python3
"""Emit a static component-mapped CNN top from neutral IR and structure IR."""

from __future__ import annotations

import argparse
import json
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
        "module OpenAccelNetwork (",
        "  input wire clk, input wire reset, input wire enable,",
        "  input wire param_valid, output reg param_ready,",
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
        f"  localparam integer OA_PARAM_ELEMENTS = {max(1, ir['parameter_elements'])};",
        f"  localparam integer OA_STORAGE_WORDS = {max(1, structure['storage_words'])};",
        f"  localparam integer OA_INPUT_COUNT = {ir['input_elements']};",
        f"  localparam integer OA_SCORE_COUNT = {ir['score_count']};",
        "  reg signed [31:0] tensor_storage [0:OA_STORAGE_WORDS-1];",
        "  reg signed [31:0] parameters [0:OA_PARAM_ELEMENTS-1];",
        "  reg [31:0] parameter_count [0:OA_PARAM_COUNT-1];",
        "  reg [OA_NODE_COUNT-1:0] node_started;",
        "  reg [OA_NODE_COUNT-1:0] node_complete;",
        "  reg running;",
        "  reg class_phase;",
        "  integer input_count;",
        "  integer score_count;",
        "  integer parameter_loop;",
        "  reg parameters_full;",
        "  reg signed [31:0] best_score;",
        "  reg [15:0] best_class;",
    ]
    pbase = [parameters[index]["element_offset"] for index in range(len(parameters))]
    pcount = [parameters[index]["count"] for index in range(len(parameters))]
    psigned = [
        0 if parameters[index]["dtype"] == "uint8" else 1 for index in range(len(parameters))
    ]
    pwidth = [
        4 if parameters[index]["dtype"] == "int32-le" else 1 for index in range(len(parameters))
    ]
    lines += [
        f"  localparam integer OA_P_BASE [0:OA_PARAM_COUNT-1] = '{{{', '.join(map(str, pbase))}}};",
        f"  localparam integer OA_P_COUNT [0:OA_PARAM_COUNT-1] = '{{{', '.join(map(str, pcount))}}};",
        f"  localparam integer OA_P_SIGNED [0:OA_PARAM_COUNT-1] = '{{{', '.join(map(str, psigned))}}};",
        f"  localparam integer OA_P_WIDTH [0:OA_PARAM_COUNT-1] = '{{{', '.join(map(str, pwidth))}}};",
        "",
        "  always @(*) begin",
        "    parameters_full = 1;",
        "    for (parameter_loop = 0; parameter_loop < OA_PARAM_COUNT; parameter_loop = parameter_loop + 1)",
        "      if (parameter_count[parameter_loop] != OA_P_COUNT[parameter_loop])",
        "        parameters_full = 0;",
        "    param_ready = !running && input_count == 0 && param_id < OA_PARAM_COUNT &&",
        "                  parameter_count[param_id] < OA_P_COUNT[param_id];",
        "  end",
        "",
        "  assign input_ready = !running && parameters_full && enable && !param_valid;",
        f"  assign score_valid = running && node_complete[{output_node['index']}] && !class_phase;",
        "  assign score_index = score_count[15:0];",
        f"  assign score_data = tensor_storage[{output_base} + score_count];",
        "  assign class_valid = class_phase;",
        "  assign class_data = best_class;",
        "",
    ]

    def parameter_base(node: dict, role: str) -> int:
        pid = node.get("parameters", {}).get(role)
        return parameters[pid]["element_offset"] if pid is not None else -1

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
        shift_pid = (node.get("requantize") or {}).get("shift")
        if shift_pid is None:
            shift_pid = node.get("parameters", {}).get("shift")
        weight_base = parameter_base(node, "weight")
        if weight_base < 0:
            weight_base = parameter_base(node, "multiplier")
        requantize = node.get("requantize") or {}
        return {
            "op": next(item["opcode"] for item in ir["nodes"] if item["index"] == node["index"]),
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
            "weight_base": weight_base,
            "bias_base": parameter_base(node, "bias"),
            "shift_base": parameters[shift_pid]["element_offset"] if shift_pid is not None else -1,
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

    def emit_config_assign(prefix: str, config: dict) -> list[str]:
        result = []
        for key, value in config.items():
            if key == "output_int32":
                result.append(f"      {prefix}_{key} = 1'b{value};")
            else:
                result.append(f"      {prefix}_{key} = {s32(value)};")
        return result

    for spec in engine_specs:
        name = safe(spec["name"])
        shared = spec.get("shared", False)
        lines += [f"  // {spec['family']} engine: " + ", ".join(n["name"] for n in spec["nodes"])]
        if shared:
            lines += [
                f"  integer {name}_candidate;",
                f"  integer {name}_active;",
                f"  wire {name}_start;",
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
                f"  wire signed [31:0] {name}_selected = {name}_busy ? {name}_active : {name}_candidate;",
            ]
        else:
            lines += [
                f"  wire {name}_start = {spec['start']};",
                f"  wire signed [31:0] {name}_selected = {spec['selected']};",
            ]
        lines += [
            f"  wire {name}_busy;",
            f"  wire {name}_done;",
            f"  wire [31:0] {name}_activation_address0, {name}_activation_address1;",
            f"  wire signed [31:0] {name}_activation_data0 = tensor_storage[{name}_activation_address0];",
            f"  wire signed [31:0] {name}_activation_data1 = tensor_storage[{name}_activation_address1];",
            f"  wire [31:0] {name}_weight_address, {name}_bias_address;",
            f"  wire [31:0] {name}_shift_address;",
            f"  wire signed [31:0] {name}_weight_data = parameters[{name}_weight_address];",
            f"  wire signed [31:0] {name}_bias_data = parameters[{name}_bias_address];",
            f"  wire [7:0] {name}_gelu_index;",
            f"  wire signed [7:0] {name}_gelu_data = "
            f"{name}_op == 27 ? OA_SIGMOID[{name}_gelu_index] : "
            f"({name}_op == 28 ? OA_TANH[{name}_gelu_index] : "
            f"({name}_op == 29 ? OA_SILU[{name}_gelu_index] : OA_GELU[{name}_gelu_index]));",
            f"  wire {name}_write_valid;",
            f"  wire [31:0] {name}_write_address;",
            f"  wire signed [31:0] {name}_write_data;",
        ]
        for key in configs[spec["nodes"][0]["index"]]:
            kind = "reg" if shared else "wire"
            width = kind if key == "output_int32" else f"{kind} signed [31:0]"
            lines.append(f"  {width} {name}_{key};")
        if shared:
            lines += [
                "  reg _unused_" + name + ";",
                "  always @(*) begin",
                f"    _unused_{name} = 0;",
            ]
            defaults = {key: 0 for key in configs[spec["nodes"][0]["index"]]}
            defaults["weight_base"] = defaults["bias_base"] = defaults["shift_base"] = -1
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
            "weight_base",
            "bias_base",
            "shift_base",
            "output_int32",
        ]
        lines += [
            f"  OpenAccelCnnNode #(.NODE_INDEX({spec['nodes'][0]['index']}), "
            f".ARRAY_M({ir['network_array']['rows']}), "
            f".ARRAY_N({ir['network_array']['cols']}), "
            f".ARRAY_MAX_K({ir['network_array']['max_k']}), "
            f".USE_MATMUL({1 if spec['family'] == 'linear' else 0})) {name} (",
            f"    .clk(clk), .reset(reset), .start({name}_start), .busy({name}_busy), .done({name}_done),",
        ]
        for key in connection_keys:
            lines.append(f"    .cfg_{key}({name}_{key}),")
        lines += [
            f"    .activation_address0({name}_activation_address0), .activation_data0({name}_activation_data0),",
            f"    .activation_address1({name}_activation_address1), .activation_data1({name}_activation_data1),",
            f"    .weight_address({name}_weight_address), .weight_data({name}_weight_data),",
            f"    .bias_address({name}_bias_address), .bias_data({name}_bias_data),",
            f"    .shift_address({name}_shift_address),",
            f"    .requant_shift({name}_shift_base < 0 ? 6'd0 : parameters[{name}_shift_address][5:0]),",
            f"    .gelu_index({name}_gelu_index), .gelu_data({name}_gelu_data),",
            f"    .write_valid({name}_write_valid), .write_address({name}_write_address),",
            f"    .write_data({name}_write_data)",
            "  );",
            "",
        ]

    lines += [
        "  always @(posedge clk) begin",
        "    if (reset) begin",
        "      running <= 0; class_phase <= 0; input_count <= 0; score_count <= 0;",
        "      node_started <= 0; node_complete <= 0;",
        "      best_score <= -32'sh80000000; best_class <= 0;",
    ]
    for spec in engine_specs:
        if spec.get("shared", False):
            lines.append(f"      {safe(spec['name'])}_active <= -1;")
    lines += [
        "      for (parameter_loop = 0; parameter_loop < OA_PARAM_COUNT; parameter_loop = parameter_loop + 1)",
        "        parameter_count[parameter_loop] <= 0;",
        "    end else begin",
        "      if (param_valid && param_ready) begin",
        "        if (OA_P_WIDTH[param_id] == 4)",
        "          parameters[OA_P_BASE[param_id] + parameter_count[param_id]] <= param_data;",
        "        else if (OA_P_SIGNED[param_id])",
        "          parameters[OA_P_BASE[param_id] + parameter_count[param_id]] <=",
        "              {{24{param_data[7]}}, param_data[7:0]};",
        "        else",
        "          parameters[OA_P_BASE[param_id] + parameter_count[param_id]] <=",
        "              {24'd0, param_data[7:0]};",
        "        parameter_count[param_id] <= parameter_count[param_id] + 1;",
        "      end",
        "      if (input_valid && input_ready) begin",
        f"        tensor_storage[{input_buffer['storage_offset']} + input_count] <= {{{{24{{input_data[7]}}}}, input_data}};",
        "        if (input_count == OA_INPUT_COUNT - 1) begin",
        "          input_count <= 0; running <= 1; class_phase <= 0; score_count <= 0;",
        "          node_started <= 0; node_complete <= 0;",
        "          best_score <= -32'sh80000000; best_class <= 0;",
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
        lines.append(
            f"      if ({name}_write_valid) tensor_storage[{name}_write_address] <= {name}_write_data;"
        )
    lines += [
        "      if (score_valid && score_ready) begin",
        f"        if (tensor_storage[{output_base} + score_count] > best_score) begin",
        f"          best_score <= tensor_storage[{output_base} + score_count];",
        "          best_class <= score_count[15:0];",
        "        end",
        "        if (score_count == OA_SCORE_COUNT - 1) begin",
        f"          if (tensor_storage[{output_base} + score_count] > best_score)",
        "            best_class <= score_count[15:0];",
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
