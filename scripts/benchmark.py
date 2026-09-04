#!/usr/bin/env python3
"""Measure the configuration-driven build and inference phases."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "sw/runtime"))

from config import load_json, validate_network  # noqa: E402
from ir import compile_network, compiler_report  # noqa: E402

MODEL_GROUPS = {
    "LeNet5": "cnn",
    "DepthwiseCNN": "cnn",
    "SqueezeNet": "cnn",
    "ResidualCNN": "cnn",
    "MobileNetBlock": "cnn",
    "TinyTransformer": "transformer",
    "HybridTransformer": "transformer",
}


def run(command: list[str], *, capture: bool = False) -> tuple[float, str]:
    start = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=REPOSITORY_ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )
    return time.perf_counter() - start, result.stdout if capture else ""


def make_arguments(args: argparse.Namespace) -> list[str]:
    return [
        f"MODEL={args.model}",
        f"BACKEND={args.backend}",
        f"TOOL={args.tool}",
        f"NETWORK_MAPPING={args.mapping}",
        f"NETWORK_ARRAY_M={args.array_m}",
        f"NETWORK_ARRAY_N={args.array_n}",
        f"NETWORK_ARRAY_MAX_K={args.array_max_k}",
        f"NETWORK_CONV_MAC_LANES={args.conv_mac_lanes}",
        f"NETWORK_DEPTHWISE_CHANNEL_LANES={args.depthwise_channel_lanes}",
        f"NETWORK_ACTIVATION_BANKS={args.activation_banks}",
        f"NETWORK_PARAMETER_BANKS={args.parameter_banks}",
        f"BUILD_JOBS={args.jobs}",
        "WAVE=n",
    ]


def runtime_arguments(args: argparse.Namespace, model_dir: Path) -> list[str]:
    depthwise_channel_lanes = (
        args.depthwise_channel_lanes if MODEL_GROUPS[args.model] == "cnn" else 1
    )
    return [
        f"BACKEND={args.backend}",
        f"TOOL={args.tool}",
        "WAVE=n",
        f"NETWORK_KIND={MODEL_GROUPS[args.model]}",
        f"NETWORK_MAPPING={args.mapping}",
        f"NETWORK={model_dir / 'network.json'}",
        f"PARAMS={model_dir / 'params'}",
        f"NETWORK_ARRAY_M={args.array_m}",
        f"NETWORK_ARRAY_N={args.array_n}",
        f"NETWORK_ARRAY_MAX_K={args.array_max_k}",
        f"NETWORK_CONV_MAC_LANES={args.conv_mac_lanes}",
        f"NETWORK_DEPTHWISE_CHANNEL_LANES={depthwise_channel_lanes}",
        f"NETWORK_ACTIVATION_BANKS={args.activation_banks}",
        f"NETWORK_PARAMETER_BANKS={args.parameter_banks}",
        f"BUILD_JOBS={args.jobs}",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_GROUPS, default="LeNet5")
    parser.add_argument("--backend", choices=("verilog", "chisel", "spinal"), default="verilog")
    parser.add_argument("--tool", choices=("mill", "sbt"), default="mill")
    parser.add_argument(
        "--mapping", choices=("auto", "structural", "shared", "generic"), default="auto"
    )
    parser.add_argument("--array-m", type=int, default=4)
    parser.add_argument("--array-n", type=int, default=4)
    parser.add_argument("--array-max-k", type=int, default=32)
    parser.add_argument("--conv-mac-lanes", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--depthwise-channel-lanes", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--activation-banks", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--parameter-banks", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--jobs", type=int, default=max(1, __import__("os").cpu_count() or 1))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if MODEL_GROUPS[args.model] == "transformer" and args.mapping not in ("auto", "generic"):
        parser.error("Transformer models require --mapping auto or generic")

    model_dir = REPOSITORY_ROOT / "tests" / MODEL_GROUPS[args.model] / args.model
    build_dir = model_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output or build_dir / f"benchmark-{args.backend}-{args.tool}.json"
    metrics_path = build_dir / f"launcher-metrics-{args.backend}-{args.tool}.json"
    actual_path = build_dir / f"benchmark-actual-{args.backend}-{args.tool}.bin"
    make_args = make_arguments(args)

    configuration_seconds, _ = run(
        [
            sys.executable,
            "sw/runtime/config.py",
            str(model_dir / "network.json"),
            "--params",
            str(model_dir / "params"),
        ]
    )
    prepare_seconds, _ = run(["make", "-C", str(model_dir), "prepare"])
    rtl_seconds, rtl_log = run(["make", "rtl", *make_args], capture=True)
    build_seconds, build_log = run(["make", "build", *make_args], capture=True)

    _, launch_text = run(
        ["make", "-s", "-C", "sw", *runtime_arguments(args, model_dir), "print-launch"],
        capture=True,
    )
    launcher = Path(launch_text.strip().splitlines()[-1])
    run(
        [
            str(launcher),
            "--network",
            str(model_dir / "network.json"),
            "--params",
            str(model_dir / "params"),
            "--input",
            str(build_dir / "inputs.i8"),
            "--output",
            str(actual_path),
            "--metrics",
            str(metrics_path),
        ]
    )

    network = validate_network(load_json(model_dir / "network.json"))
    network_ir = compile_network(network)
    network_ir["network_kind"] = MODEL_GROUPS[args.model]
    network_ir["network_mapping"] = args.mapping
    network_ir["network_array"] = {
        "rows": args.array_m,
        "cols": args.array_n,
        "max_k": args.array_max_k,
    }
    network_ir["network_memory"] = {
        "activation_banks": args.activation_banks,
        "parameter_banks": args.parameter_banks,
    }
    network_ir["network_compute"] = {
        "conv_mac_lanes": args.conv_mac_lanes,
        "depthwise_channel_lanes": (
            args.depthwise_channel_lanes if MODEL_GROUPS[args.model] == "cnn" else 1
        ),
    }
    run(
        [
            sys.executable,
            "sw/framework/compare.py",
            str(build_dir / "expected.bin"),
            str(actual_path),
        ]
    )

    report = {
        "schema_version": 1,
        "model": args.model,
        "backend": args.backend,
        "tool": args.tool,
        "mapping": args.mapping,
        "array": {"m": args.array_m, "n": args.array_n, "max_k": args.array_max_k},
        "compute": {
            "conv_mac_lanes": args.conv_mac_lanes,
            "depthwise_channel_lanes": (
                args.depthwise_channel_lanes if MODEL_GROUPS[args.model] == "cnn" else 1
            ),
        },
        "memory": {
            "activation_banks": args.activation_banks,
            "parameter_banks": args.parameter_banks,
        },
        "build_jobs": args.jobs,
        "phases": {
            "configuration_seconds": configuration_seconds,
            "prepare_seconds": prepare_seconds,
            "rtl_seconds": rtl_seconds,
            "verilator_build_seconds": build_seconds,
        },
        "cache": {
            "rtl_reused": not any(
                token in rtl_log for token in ("runMain", "emit_cnn.py", "emit_network.py")
            ),
            "library_reused": "verilator --cc" not in build_log and " -c " not in build_log,
        },
        "runtime": json.loads(metrics_path.read_text()),
        "network_profile": compiler_report(network_ir),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"OpenAccel benchmark: PASS ({report_path})")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
