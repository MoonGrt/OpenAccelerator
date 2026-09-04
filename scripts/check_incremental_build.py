#!/usr/bin/env python3
"""Verify network cache isolation and a zero-rebuild second build."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REBUILD_MARKERS = (
    "verilator --cc",
    "runMain",
    "emit_cnn.py",
    "emit_network.py",
    " -c runtime/runtime.cpp",
    " -c launch.cpp",
)


def invoke(arguments: list[str], *, dry_run: bool = False) -> str:
    command = ["make"]
    if dry_run:
        command.append("-n")
    command.extend(arguments)
    result = subprocess.run(
        command,
        cwd=REPOSITORY_ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return result.stdout


def library_path(arguments: list[str]) -> Path:
    result = subprocess.run(
        ["make", "-s", "-C", "sw", *arguments, "print-library"],
        cwd=REPOSITORY_ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return Path(result.stdout.strip().splitlines()[-1])


def force_runtime_update(path: Path, arguments: list[str]) -> str:
    """Dry-run the owning runtime Makefile with one prerequisite made newer.

    GNU Make does not propagate a ``-W`` assumption through recursive makes.
    Temporarily advancing the real mtime lets every make layer observe the same
    source update; the exact original timestamps are restored in ``finally``.
    """

    metadata = path.stat()
    updated_mtime = max(time.time_ns() + 2_000_000_000, metadata.st_mtime_ns + 2_000_000_000)
    os.utime(path, ns=(metadata.st_atime_ns, updated_mtime))
    try:
        result = subprocess.run(
            ["make", "-n", "-C", "sw", *arguments, "WAVE=n", "build"],
            cwd=REPOSITORY_ROOT,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return result.stdout
    finally:
        os.utime(path, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))


def assert_no_rebuild(log: str, context: str) -> None:
    found = [marker for marker in REBUILD_MARKERS if marker in log]
    if found:
        raise RuntimeError(f"{context} unexpectedly rebuilds: {', '.join(found)}")


def assert_rebuild(log: str, marker: str, context: str) -> None:
    if marker not in log:
        raise RuntimeError(f"{context} does not rebuild after a relevant source update")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="LeNet5")
    parser.add_argument("--backend", choices=("verilog", "chisel", "spinal"), default="verilog")
    parser.add_argument("--tool", choices=("mill", "sbt"), default="mill")
    parser.add_argument("--mapping", default="structural")
    parser.add_argument(
        "--depthwise-channel-lanes", type=int, choices=(1, 2, 4, 8), default=1
    )
    parser.add_argument("--jobs", type=int, default=max(1, __import__("os").cpu_count() or 1))
    args = parser.parse_args()

    common = [
        "build",
        f"MODEL={args.model}",
        f"BACKEND={args.backend}",
        f"TOOL={args.tool}",
        f"NETWORK_MAPPING={args.mapping}",
        f"NETWORK_DEPTHWISE_CHANNEL_LANES={args.depthwise_channel_lanes}",
        f"BUILD_JOBS={args.jobs}",
        "WAVE=n",
    ]
    invoke(common)
    assert_no_rebuild(invoke(common), "second identical build")

    model_group = "transformer" if "Transformer" in args.model else "cnn"
    model_dir = REPOSITORY_ROOT / "tests" / model_group / args.model
    runtime_args = [
        f"BACKEND={args.backend}",
        f"TOOL={args.tool}",
        f"NETWORK_KIND={model_group}",
        f"NETWORK_MAPPING={args.mapping}",
        f"NETWORK_DEPTHWISE_CHANNEL_LANES={args.depthwise_channel_lanes}",
        f"NETWORK={model_dir / 'network.json'}",
        f"PARAMS={model_dir / 'params'}",
        f"BUILD_JOBS={args.jobs}",
    ]
    normal_library = library_path([*runtime_args, "WAVE=n"])
    trace_library = library_path([*runtime_args, "WAVE=y"])
    if normal_library == trace_library:
        raise RuntimeError("trace and non-trace libraries share one cache path")

    if model_group == "cnn":
        alternate_lanes = 2 if args.depthwise_channel_lanes == 1 else 1
        alternate_args = [
            argument
            for argument in runtime_args
            if not argument.startswith("NETWORK_DEPTHWISE_CHANNEL_LANES=")
        ]
        alternate_library = library_path(
            [*alternate_args, f"NETWORK_DEPTHWISE_CHANNEL_LANES={alternate_lanes}", "WAVE=n"]
        )
        if normal_library == alternate_library:
            raise RuntimeError("depthwise channel lane choices share one cache path")

    parameter_file = model_dir / "params/parameters.bin"
    parameter_log = force_runtime_update(parameter_file, runtime_args)
    assert_no_rebuild(parameter_log, "parameter-only update")

    unrelated = REPOSITORY_ROOT / "hw" / args.backend
    if args.backend == "verilog":
        unrelated /= "src/main/systemverilog/operators/activation/Activation.sv"
    else:
        unrelated /= "src/main/scala/operators/activation/Activation.scala"
    unrelated_log = force_runtime_update(unrelated, runtime_args)
    assert_no_rebuild(unrelated_log, "unrelated component update")

    if args.backend == "verilog":
        if model_group == "cnn":
            relevant = (
                REPOSITORY_ROOT
                / "hw/verilog/src/main/systemverilog/accel/OpenAccelCnnNode.sv"
            )
        else:
            relevant = (
                REPOSITORY_ROOT
                / "hw/verilog/src/main/systemverilog/memory/local/ReductionAddressGenerator.sv"
            )
        expected_marker = "verilator --cc"
    else:
        source = (
            "src/main/scala/accel/CnnNodeEngine.scala"
            if model_group == "cnn"
            else "src/main/scala/memory/local/ReductionAddressGenerator.scala"
        )
        relevant = REPOSITORY_ROOT / "hw" / args.backend / source
        expected_marker = "runMain"
    relevant_log = force_runtime_update(relevant, runtime_args)
    assert_rebuild(relevant_log, expected_marker, "relevant network source update")

    print("Incremental build regression: PASS")
    print(f"  library: {normal_library}")
    print(f"  trace library: {trace_library}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Incremental build regression: FAIL: {error}", file=sys.stderr)
        raise SystemExit(1) from error
