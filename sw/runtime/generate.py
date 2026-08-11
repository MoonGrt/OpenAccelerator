#!/usr/bin/env python3
"""Generate build metadata for one validated OpenAccel network."""

from __future__ import annotations

import argparse
from pathlib import Path

from config import (ConfigError, load_json, network_sha, parameter_counts,
                    sha256_bytes, validate_network)
from ir import compile_network, write_ir


def quote(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = validate_network(load_json(args.network))
        digest = network_sha(config)
        file_digest = sha256_bytes(args.network.read_bytes())
        counts = parameter_counts(config)
        ir = compile_network(config)
    except ConfigError as error:
        parser.error(str(error))

    input_count = (config["input"]["shape"][0] * config["input"]["shape"][1] *
                   config["input"]["shape"][2])
    args.output.mkdir(parents=True, exist_ok=True)
    write_ir(args.output / "network_ir.json", ir)
    header = [
        "#ifndef OPENACCEL_GENERATED_NETWORK_METADATA_H",
        "#define OPENACCEL_GENERATED_NETWORK_METADATA_H",
        "#include <stddef.h>",
        f'static const char OA_NETWORK_SHA256[] = "{quote(digest)}";',
        f'static const char OA_NETWORK_FILE_SHA256[] = "{quote(file_digest)}";',
        f"static const size_t OA_INPUT_COUNT = {input_count}u;",
        f"static const size_t OA_SCORE_COUNT = {config['output']['classes']}u;",
        f"static const size_t OA_KERNEL_COUNT = {counts['kernels']}u;",
        f"static const size_t OA_WEIGHT_COUNT = {counts['weights']}u;",
        f"static const size_t OA_BIAS_COUNT = {counts['biases']}u;",
        f"static const size_t OA_SHIFT_COUNT = {counts['shifts']}u;",
    ]
    header.extend(["#endif", ""])
    (args.output / "network_metadata.h").write_text("\n".join(header), encoding="utf-8")
    (args.output / "network.mk").write_text(
        f"NETWORK_SHA := {digest}\n"
        f"NETWORK_SHORT_SHA := {digest[:16]}\n"
        f"NETWORK_INPUT_COUNT := {input_count}\n"
        f"NETWORK_SCORE_COUNT := {config['output']['classes']}\n",
        encoding="utf-8")
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
