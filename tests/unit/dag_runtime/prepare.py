#!/usr/bin/env python3
"""Create deterministic artifacts for the branch/Concat/transpose fixture."""

import hashlib
import json
import struct
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "sw/runtime"))

from config import load_json, network_sha, validate_network  # noqa: E402


def write_parameters(build_dir: Path, config: dict) -> None:
    """Write one zero-filled parameter tensor and its schema-v2 manifest."""
    blob = bytes(6)
    params_dir = build_dir / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    (params_dir / "parameters.bin").write_bytes(blob)

    manifest = {
        "artifact_schema": 2,
        "schema_version": 2,
        "architecture": "DagRuntimeFixture",
        "network_sha256": network_sha(config),
        "file": "parameters.bin",
        "byte_size": len(blob),
        "sha256": {"parameters.bin": hashlib.sha256(blob).hexdigest()},
        "tensors": [
            {
                "count": 6,
                "dtype": "int8",
                "id": 0,
                "name": "zero",
                "shape": [6],
                "offset_bytes": 0,
                "byte_size": 6,
            }
        ],
    }
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (params_dir / "manifest.json").write_text(manifest_text)


def write_vectors(build_dir: Path) -> None:
    """Write one input sample and its expected OAO1 result."""
    (build_dir / "inputs.i8").write_bytes(bytes((1, 2, 3, 4, 5, 6)))
    result = b"OAO1" + struct.pack("<IIiiHH", 1, 2, 71, 92, 1, 0)
    (build_dir / "expected.bin").write_bytes(result)


def main() -> None:
    config = validate_network(load_json(HERE / "network.json"))
    build_dir = HERE / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    write_parameters(build_dir, config)
    write_vectors(build_dir)


if __name__ == "__main__":
    main()
