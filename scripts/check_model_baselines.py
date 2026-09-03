#!/usr/bin/env python3
"""Regenerate deterministic model vectors and verify their committed hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPOSITORY_ROOT / "tests/baselines.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_registry() -> list[tuple[str, str]]:
    contents = (REPOSITORY_ROOT / "tests/models.mk").read_text()
    result: list[tuple[str, str]] = []
    for variable, group in (("CNN_MODELS", "cnn"), ("TRANSFORMER_MODELS", "transformer")):
        match = re.search(rf"^{variable}\s*:=\s*(.+)$", contents, re.MULTILINE)
        if not match:
            raise RuntimeError(f"tests/models.mk does not define {variable}")
        result.extend((name, group) for name in match.group(1).split())
    return result


def generate_record(name: str, group: str) -> dict[str, object]:
    model_dir = REPOSITORY_ROOT / "tests" / group / name
    network_path = model_dir / "network.json"
    network = json.loads(network_path.read_text())
    dataset = "CIFAR10" if network["input"]["shape"][0] == 3 else "MNIST"
    data_root = REPOSITORY_ROOT / "tests/data" / dataset
    with tempfile.TemporaryDirectory(prefix=f"openaccel-{name}-") as temporary:
        temporary_path = Path(temporary)
        input_path = temporary_path / "inputs.i8"
        expected_path = temporary_path / "expected.bin"
        subprocess.run(
            [
                sys.executable,
                str(REPOSITORY_ROOT / "sw/framework/prepare.py"),
                "--network",
                str(network_path),
                "--params",
                str(model_dir / "params"),
                "--data",
                str(data_root),
                "--dataset",
                dataset,
                "--input",
                str(input_path),
                "--expected",
                str(expected_path),
            ],
            cwd=REPOSITORY_ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return {
            "dataset": dataset,
            "network_sha256": sha256(network_path),
            "parameters_sha256": sha256(model_dir / "params/parameters.bin"),
            "inputs_sha256": sha256(input_path),
            "expected_oao1_sha256": sha256(expected_path),
            "input_bytes": input_path.stat().st_size,
            "expected_bytes": expected_path.stat().st_size,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="replace the committed baseline")
    args = parser.parse_args()

    records = {name: generate_record(name, group) for name, group in model_registry()}
    generated = {"schema_version": 1, "models": records}
    if args.update:
        BASELINE_PATH.write_text(json.dumps(generated, indent=2, sort_keys=True) + "\n")
        print(f"Model baselines updated: {BASELINE_PATH}")
        return 0
    if not BASELINE_PATH.is_file():
        raise RuntimeError(f"missing {BASELINE_PATH}; run with --update")
    expected = json.loads(BASELINE_PATH.read_text())
    if generated != expected:
        for name, record in records.items():
            if expected.get("models", {}).get(name) != record:
                print(f"model baseline mismatch: {name}", file=sys.stderr)
        raise RuntimeError("model baseline hashes changed")
    print(f"Model baselines: PASS ({len(records)} models)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Model baselines: FAIL: {error}", file=sys.stderr)
        raise SystemExit(1) from error
