#!/usr/bin/env python3
"""Emit the SystemVerilog descriptor package for one neutral network IR."""

import argparse
import json
from pathlib import Path


FIELDS = (
    ("OP", "opcode"),
    ("IN_C", ("input", "c")), ("IN_H", ("input", "h")),
    ("IN_W", ("input", "w")), ("IN_E", ("input", "elements")),
    ("OUT_C", ("output", "c")), ("OUT_H", ("output", "h")),
    ("OUT_W", ("output", "w")), ("OUT_E", ("output", "elements")),
    ("KH", ("kernel", "h")), ("KW", ("kernel", "w")),
    ("SH", ("stride", "h")), ("SW", ("stride", "w")),
    ("GROUPS", "groups"), ("PARAMETER", "parameter"),
    ("WEIGHT_KIND", "weight_kind"), ("WEIGHT_OFFSET", "weight_offset"),
    ("BIAS_OFFSET", "bias_offset"), ("SHIFT_OFFSET", "shift_offset"),
)


def get(layer, key):
    if isinstance(key, tuple):
        value = layer
        for part in key:
            value = value[part]
        return value
    return layer[key]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ir = json.loads(args.ir.read_text())
    layers = ir["layers"]
    counts = ir["parameter_counts"]
    lines = [
        "// Generated from backend-neutral network_ir.json; do not edit.",
        "package OpenAccelDescriptorPkg;",
        f"  localparam integer OA_LAYER_COUNT = {len(layers)};",
        f"  localparam integer OA_INPUT_COUNT = {ir['input_elements']};",
        f"  localparam integer OA_SCORE_COUNT = {ir['score_count']};",
        f"  localparam integer OA_MAX_TENSOR = {ir['max_tensor_elements']};",
        f"  localparam integer OA_KERNEL_COUNT = {counts['kernels']};",
        f"  localparam integer OA_WEIGHT_COUNT = {counts['weights']};",
        f"  localparam integer OA_BIAS_COUNT = {counts['biases']};",
        f"  localparam integer OA_SHIFT_COUNT = {counts['shifts']};",
    ]
    for sv_name, key in FIELDS:
        values = ", ".join(str(get(layer, key)) for layer in layers)
        lines.append(
            f"  localparam integer OA_{sv_name} [0:OA_LAYER_COUNT-1] = '{{{values}}};")
    lut = ", ".join(f"8'sd{value}" if value >= 0 else f"-8'sd{-value}"
                    for value in ir["gelu_q4_lut"])
    lines.append(f"  localparam logic signed [7:0] OA_GELU [0:255] = '{{{lut}}};")
    lines.extend(["endpackage", ""])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
