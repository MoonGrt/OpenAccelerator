#!/usr/bin/env python3
"""Generate build metadata for one validated OpenAccel network."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from config import (
    ConfigError,
    load_json,
    network_sha,
    parameter_counts,
    parameter_payload_bytes,
    sha256_bytes,
    validate_network,
)
from ir import IR_ABI_VERSION, compile_network, write_compiler_report, write_ir
from opcodes import OPCODE_ABI_VERSION
from structure import STRUCTURE_ABI_VERSION, compile_structure, write_structure


def quote(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--array-m", type=int, default=4)
    parser.add_argument("--array-n", type=int, default=4)
    parser.add_argument("--array-max-k", type=int, default=32)
    parser.add_argument("--conv-mac-lanes", type=int, default=1)
    parser.add_argument("--depthwise-channel-lanes", type=int, default=1)
    parser.add_argument("--activation-banks", type=int, default=4)
    parser.add_argument("--parameter-banks", type=int, default=4)
    parser.add_argument("--mapping", choices=("generic", "structural", "shared"), default="generic")
    parser.add_argument("--network-kind", choices=("cnn", "transformer"), default="transformer")
    args = parser.parse_args()
    try:
        config = validate_network(load_json(args.network))
        digest = network_sha(config)
        file_digest = sha256_bytes(args.network.read_bytes())
        counts = parameter_counts(config)
        ir = compile_network(config)
    except ConfigError as error:
        parser.error(str(error))

    valid_array_shape = (
        1 <= args.array_m <= 8 and 1 <= args.array_n <= 8 and 1 <= args.array_max_k <= 64
    )
    if not valid_array_shape:
        parser.error("network array dimensions are out of range")
    if args.conv_mac_lanes not in {1, 2, 4, 8}:
        parser.error("convolution MAC lanes must be 1, 2, 4, or 8")
    if args.depthwise_channel_lanes not in {1, 2, 4, 8}:
        parser.error("depthwise channel lanes must be 1, 2, 4, or 8")
    valid_banks = {1, 2, 4, 8}
    if args.activation_banks not in valid_banks or args.parameter_banks not in valid_banks:
        parser.error("network memory bank counts must be 1, 2, 4, or 8")
    ir["network_array"] = {
        "rows": args.array_m,
        "cols": args.array_n,
        "max_k": args.array_max_k,
    }
    ir["network_memory"] = {
        "activation_banks": args.activation_banks,
        "parameter_banks": args.parameter_banks,
    }
    ir["network_compute"] = {
        "conv_mac_lanes": args.conv_mac_lanes,
        "depthwise_channel_lanes": args.depthwise_channel_lanes,
    }
    if args.network_kind == "cnn" and args.mapping == "generic":
        parser.error("CNN networks require structural or shared mapping")
    if args.network_kind == "transformer" and args.mapping != "generic":
        parser.error("Transformer networks require generic mapping")
    ir["network_kind"] = args.network_kind
    ir["network_mapping"] = args.mapping
    input_count = math.prod(config["input"]["shape"])
    args.output.mkdir(parents=True, exist_ok=True)
    write_ir(args.output / "network_ir.json", ir)
    write_compiler_report(args.output / "network_report.json", ir)
    if args.network_kind == "cnn":
        try:
            structure = compile_structure(ir, args.mapping)
        except ValueError as error:
            parser.error(str(error))
        write_structure(args.output / "network_structure.json", structure)
    header = [
        "#ifndef OPENACCEL_GENERATED_NETWORK_METADATA_H",
        "#define OPENACCEL_GENERATED_NETWORK_METADATA_H",
        "#include <stddef.h>",
        f'static const char OA_NETWORK_SHA256[] = "{quote(digest)}";',
        f'static const char OA_NETWORK_FILE_SHA256[] = "{quote(file_digest)}";',
        f"static const size_t OA_INPUT_COUNT = {input_count}u;",
        f"static const size_t OA_SCORE_COUNT = {config['output']['classes']}u;",
        f"static const size_t OA_PARAM_TENSOR_COUNT = {counts['tensors']}u;",
        f"static const size_t OA_PARAMETER_ELEMENTS = {ir['parameter_elements']}u;",
        f"static const size_t OA_PARAMETER_STORAGE_WORDS = {ir['parameter_storage_words']}u;",
        "static const size_t OA_INFER_TIMEOUT_CYCLES = "
        f"{max(10000, ir['workload_cycles_scalar'] * 8)}u;",
        f"static const unsigned OA_IR_ABI_VERSION = {IR_ABI_VERSION}u;",
        f"static const unsigned OA_OPCODE_ABI_VERSION = {OPCODE_ABI_VERSION}u;",
        f"static const unsigned OA_STRUCTURE_ABI_VERSION = {STRUCTURE_ABI_VERSION}u;",
        f'static const char OA_NETWORK_MAPPING[] = "{args.mapping}";',
        f"static const unsigned OA_NETWORK_ARRAY_M = {args.array_m}u;",
        f"static const unsigned OA_NETWORK_ARRAY_N = {args.array_n}u;",
        f"static const unsigned OA_NETWORK_ARRAY_MAX_K = {args.array_max_k}u;",
        f"static const unsigned OA_NETWORK_MATRIX_WEIGHT_WIDTH = {ir['matrix_weight_width']}u;",
        f"static const unsigned OA_NETWORK_MATRIX_SPARSE_2_OF_4 = {int(ir['matrix_sparse_2_of_4'])}u;",
        f"static const unsigned OA_NETWORK_CONV_MAC_LANES = {args.conv_mac_lanes}u;",
        "static const unsigned OA_NETWORK_DEPTHWISE_CHANNEL_LANES = "
        f"{args.depthwise_channel_lanes}u;",
        f"static const unsigned OA_NETWORK_ACTIVATION_BANKS = {args.activation_banks}u;",
        f"static const unsigned OA_NETWORK_PARAMETER_BANKS = {args.parameter_banks}u;",
        "static const unsigned OA_PARAM_COUNTS[] = {"
        + ",".join(str(parameter["count"]) + "u" for parameter in ir["parameter_tensors"])
        + "};",
        "static const unsigned OA_PARAM_WIDTHS[] = {"
        + ",".join(
            "4u" if parameter["dtype"] == "int32-le" else "1u"
            for parameter in ir["parameter_tensors"]
        )
        + "};",
        "static const unsigned OA_PARAM_BYTES[] = {"
        + ",".join(
            str(parameter_payload_bytes(parameter)) + "u" for parameter in ir["parameter_tensors"]
        )
        + "};",
        "static const unsigned OA_PARAM_STREAM_WORDS[] = {"
        + ",".join(str(parameter["storage_words"]) + "u" for parameter in ir["parameter_tensors"])
        + "};",
        "static const unsigned OA_PARAM_ENCODINGS[] = {"
        + ",".join(
            "2u"
            if parameter["dtype"] == "int4"
            else (
                "3u"
                if parameter["dtype"] == "sparse2of4-int8"
                else ("1u" if parameter["dtype"] == "int32-le" else "0u")
            )
            for parameter in ir["parameter_tensors"]
        )
        + "};",
    ]
    header.extend(["#endif", ""])
    (args.output / "network_metadata.h").write_text(
        "\n".join(header),
        encoding="utf-8",
    )
    (args.output / "network.mk").write_text(
        f"NETWORK_SHA := {digest}\n"
        f"NETWORK_SHORT_SHA := {digest[:16]}\n"
        f"NETWORK_INPUT_COUNT := {input_count}\n"
        f"NETWORK_SCORE_COUNT := {config['output']['classes']}\n"
        f"IR_ABI_VERSION := {IR_ABI_VERSION}\n"
        f"OPCODE_ABI_VERSION := {OPCODE_ABI_VERSION}\n"
        f"STRUCTURE_ABI_VERSION := {STRUCTURE_ABI_VERSION}\n",
        encoding="utf-8",
    )
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
