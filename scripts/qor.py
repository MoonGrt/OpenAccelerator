#!/usr/bin/env python3
"""Collect reproducible coarse synthesis metrics for CNN parallelism choices.

The report intentionally targets the reusable OpenAccelCnnNode rather than a
whole generated network. Generated network tops include simulation-oriented
activation/parameter arrays whose asynchronous ports are expanded differently
by synthesis tools and would hide the compute-area trend being measured here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TOP = "OpenAccelCnnNode"
SUPPORTED_LANES = (1, 2, 4, 8)
SOURCES = (
    "hw/verilog/src/main/systemverilog/accel/OpenAccelOpcodePkg.sv",
    "hw/verilog/src/main/systemverilog/accel/OpenAccelCnnNode.sv",
    "hw/verilog/src/main/systemverilog/compute/array/MatMulEngine.sv",
    "hw/verilog/src/main/systemverilog/compute/array/SystolicArray.sv",
    "hw/verilog/src/main/systemverilog/compute/array/SystolicPe.sv",
    "hw/verilog/src/main/systemverilog/compute/primitive/PerChannelRequantize.sv",
    "hw/verilog/src/main/systemverilog/operators/activation/ActivationNode.sv",
    "hw/verilog/src/main/systemverilog/operators/cnn/ConvNode.sv",
    "hw/verilog/src/main/systemverilog/operators/cnn/DepthwiseChannelEngine.sv",
    "hw/verilog/src/main/systemverilog/operators/cnn/LinearNode.sv",
    "hw/verilog/src/main/systemverilog/operators/cnn/PoolNode.sv",
    "hw/verilog/src/main/systemverilog/operators/normalization/NormalizationNode.sv",
    "hw/verilog/src/main/systemverilog/operators/normalization/SoftmaxNode.sv",
    "hw/verilog/src/main/systemverilog/operators/reduction/ArgMax.sv",
    "hw/verilog/src/main/systemverilog/operators/reduction/ReductionNode.sv",
    "hw/verilog/src/main/systemverilog/operators/tensor/TensorNode.sv",
)


def source_digest() -> str:
    digest = hashlib.sha256()
    for relative in SOURCES:
        path = REPOSITORY_ROOT / relative
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def yosys_path(path: Path) -> str:
    """Return a path accepted by the Yosys command parser.

    Yosys commands do not apply shell quoting rules and read_slang currently
    rejects quoted source names. Reject ambiguous workspace paths explicitly.
    """

    value = str(path)
    if any(character.isspace() or character in ";\"'" for character in value):
        raise ValueError(f"Yosys paths may not contain whitespace or command delimiters: {value}")
    return value


def synthesize(yosys: str, conv_lanes: int, depthwise_lanes: int) -> dict[str, object]:
    with tempfile.TemporaryDirectory(
        prefix=f"openaccel-qor-c{conv_lanes}d{depthwise_lanes}-"
    ) as temporary:
        stat_path = Path(temporary) / "stat.json"
        source_arguments = " ".join(yosys_path(REPOSITORY_ROOT / relative) for relative in SOURCES)
        commands = (
            f"read_slang --top {TOP} -G CONV_MAC_LANES={conv_lanes} "
            f"-G DEPTHWISE_CHANNEL_LANES={depthwise_lanes} {source_arguments}; "
            "proc; flatten; opt_clean; wreduce; alumacc; "
            f"tee -o {yosys_path(stat_path)} stat -json"
        )
        result = subprocess.run(
            [yosys, "-q", "-p", commands],
            cwd=REPOSITORY_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Yosys failed for "
                f"conv={conv_lanes}, depthwise={depthwise_lanes} lanes:\n{result.stdout}"
            )
        warnings = [line for line in result.stdout.splitlines() if line.startswith("Warning:")]
        if warnings:
            raise RuntimeError(
                "Yosys reported warnings for "
                f"conv={conv_lanes}, depthwise={depthwise_lanes} lanes:\n"
                + "\n".join(warnings)
            )
        statistics = json.loads(stat_path.read_text())["design"]

    return {
        "conv_mac_lanes": conv_lanes,
        "depthwise_channel_lanes": depthwise_lanes,
        "cells": statistics["num_cells"],
        "wires": statistics["num_wires"],
        "wire_bits": statistics["num_wire_bits"],
        "ports": statistics["num_ports"],
        "port_bits": statistics["num_port_bits"],
        "memories": statistics["num_memories"],
        "memory_bits": statistics["num_memory_bits"],
        "cell_types": dict(sorted(statistics["num_cells_by_type"].items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--conv-mac-lanes",
        type=int,
        nargs="+",
        choices=SUPPORTED_LANES,
        default=list(SUPPORTED_LANES),
    )
    parser.add_argument(
        "--depthwise-channel-lanes",
        type=int,
        nargs="+",
        choices=SUPPORTED_LANES,
        default=list(SUPPORTED_LANES),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "hw/build/qor/cnn-parallelism.json",
    )
    args = parser.parse_args()

    yosys = shutil.which("yosys")
    if yosys is None:
        parser.error("yosys is required; install Yosys with the read_slang frontend")
    help_result = subprocess.run(
        [yosys, "-Q", "-p", "help read_slang"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if help_result.returncode != 0 or "Read SystemVerilog sources" not in help_result.stdout:
        parser.error("this Yosys build does not provide the read_slang frontend")

    version = subprocess.run(
        [yosys, "-V"], text=True, stdout=subprocess.PIPE, check=True
    ).stdout.strip()
    configurations = [
        *(dict.fromkeys((lanes, 1) for lanes in args.conv_mac_lanes)),
        *(dict.fromkeys((1, lanes) for lanes in args.depthwise_channel_lanes)),
    ]
    results = [
        synthesize(yosys, conv_lanes, depthwise_lanes)
        for conv_lanes, depthwise_lanes in dict.fromkeys(configurations)
    ]
    report = {
        "schema_version": 1,
        "tool": version,
        "backend": "verilog",
        "top": TOP,
        "source_sha256": source_digest(),
        "flow": ["read_slang", "proc", "flatten", "opt_clean", "wreduce", "alumacc"],
        "technology_mapping": None,
        "configurations": results,
    }
    output = args.output if args.output.is_absolute() else REPOSITORY_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    print("conv  depth  cells  wire-bits  mul  macc  mux")
    for item in results:
        cell_types = item["cell_types"]
        print(
            f"{item['conv_mac_lanes']:>4}  {item['depthwise_channel_lanes']:>5}  "
            f"{item['cells']:>5}  {item['wire_bits']:>9}  "
            f"{cell_types.get('$mul', 0):>3}  {cell_types.get('$macc_v2', 0):>4}  "
            f"{cell_types.get('$mux', 0):>4}"
        )
    print(f"OpenAccel QoR report: PASS ({output})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
