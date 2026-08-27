#!/usr/bin/env python3
"""Create deterministic parameters, input, and golden output for the ABI-v4 fixture."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "sw/runtime"))
sys.path.insert(0, str(ROOT / "sw/framework"))

from config import load_json, network_sha, validate_network  # noqa: E402
from fixed import infer  # noqa: E402


def parameter_values() -> dict[int, np.ndarray]:
    """Return small values that exercise signed arithmetic without overflow."""
    weights = np.asarray(
        [[row - 5, 3 - row, (row % 3) - 1, 1] for row in range(10)],
        dtype=np.int8,
    )
    return {
        0: np.asarray([1], dtype="<i4"),
        1: np.asarray([0], dtype="<i4"),
        2: np.asarray([0], dtype=np.uint8),
        3: weights,
        4: np.arange(-5, 5, dtype="<i4"),
    }


def write_parameters(build: Path, config: dict) -> Path:
    """Serialize a schema-v2 aligned parameter blob and manifest."""
    params = build / "params"
    params.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    records = []
    values = parameter_values()
    for specification in config["parameter_tensors"]:
        while len(blob) % 4:
            blob.append(0)
        offset = len(blob)
        payload = values[specification["id"]].tobytes(order="C")
        blob.extend(payload)
        records.append(
            {
                **specification,
                "offset_bytes": offset,
                "byte_size": len(payload),
            }
        )

    parameter_file = params / "parameters.bin"
    parameter_file.write_bytes(blob)
    manifest = {
        "architecture": config["name"],
        "artifact_schema": 2,
        "byte_size": len(blob),
        "file": "parameters.bin",
        "network_sha256": network_sha(config),
        "schema_version": 2,
        "sha256": {"parameters.bin": hashlib.sha256(blob).hexdigest()},
        "tensors": records,
    }
    (params / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return params


def main() -> None:
    config = validate_network(load_json(HERE / "network.json"))
    build = HERE / "build"
    build.mkdir(parents=True, exist_ok=True)
    params = write_parameters(build, config)
    inputs = np.asarray([[[[-8, 4], [7, -2]]]], dtype=np.int8)
    (build / "inputs.i8").write_bytes(inputs.tobytes())
    logits = infer(inputs, config, params)[0].astype("<i4")
    category = int(np.argmax(logits))
    result = b"OAO1" + struct.pack("<II", 1, logits.size)
    result += logits.tobytes() + struct.pack("<HH", category, 0)
    (build / "expected.bin").write_bytes(result)


if __name__ == "__main__":
    main()
