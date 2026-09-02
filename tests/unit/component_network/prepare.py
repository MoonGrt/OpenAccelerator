#!/usr/bin/env python3
"""Create deterministic parameters, input, and golden output for component fixtures."""

from __future__ import annotations

import argparse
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


def write_bytes_if_changed(path: Path, payload: bytes) -> None:
    """Preserve mtime when a deterministic build artifact is byte-identical."""
    if path.exists() and path.read_bytes() == payload:
        return
    path.write_bytes(payload)


def write_text_if_changed(path: Path, payload: str) -> None:
    """Preserve mtime when deterministic JSON text is unchanged."""
    if path.exists() and path.read_text(encoding="utf-8") == payload:
        return
    path.write_text(payload, encoding="utf-8")


def parameter_values(config: dict) -> dict[int, np.ndarray]:
    """Return small values that exercise signed arithmetic without overflow."""
    if config["name"] == "EmbeddingNetworkFixture":
        embedding = np.asarray(
            [[token * 4 + feature - 16 for feature in range(4)] for token in range(8)],
            dtype=np.int8,
        )
        classifier = np.asarray(
            [[row - 5, 3 - row, (row % 3) - 1, 1] for row in range(10)],
            dtype=np.int8,
        )
        return {
            0: embedding,
            1: classifier,
            2: np.arange(-5, 5, dtype="<i4"),
        }
    if config["name"] == "GatherNetworkFixture":
        return {
            0: np.asarray([[row - 5, 4 - row] for row in range(10)], dtype=np.int8),
            1: np.arange(-5, 5, dtype="<i4"),
        }
    if config["name"] == "TextEncoderNetworkFixture":
        identity = (np.eye(4, dtype=np.int8) * 2).astype(np.int8)
        key = np.asarray(
            [[2, 0, 0, 0], [0, 0, 2, 0], [0, 2, 0, 0], [0, 0, 0, 2]],
            dtype=np.int8,
        )
        embedding = np.asarray(
            [
                [8, 0, -4, 2],
                [4, 6, -2, -4],
                [-3, 7, 5, 1],
                [2, -5, 8, 6],
                [1, 1, 1, 1],
                [-2, 3, -1, 4],
                [5, -3, 2, -6],
                [0, 4, -4, 2],
            ],
            dtype=np.int8,
        )
        mask = np.asarray(
            [[1 if column <= row % 4 else 0 for column in range(4)] for row in range(8)],
            dtype=np.int8,
        )
        classifier = np.asarray(
            [[row - 5, 3 - row, (row % 3) - 1, 1] for row in range(10)],
            dtype=np.int8,
        )
        return {
            0: embedding,
            1: mask,
            2: identity,
            3: np.zeros(4, dtype="<i4"),
            4: key,
            5: np.zeros(4, dtype="<i4"),
            6: identity,
            7: np.zeros(4, dtype="<i4"),
            8: np.asarray([1], dtype=np.uint8),
            9: np.asarray([16384, 11585], dtype="<i4"),
            10: np.asarray([0, 11585], dtype="<i4"),
            11: classifier,
            12: np.arange(-5, 5, dtype="<i4"),
        }
    if config["name"] == "PerChannelRequantizeNetworkFixture":
        classifier = np.asarray(
            [[row - 5, 3 - row, (row % 3) - 1, 1, -2, 2] for row in range(10)],
            dtype=np.int8,
        )
        return {
            0: np.asarray([1, 3], dtype="<i4"),
            1: np.asarray([0, 2], dtype=np.uint8),
            2: classifier,
            3: np.arange(-5, 5, dtype="<i4"),
        }
    if config["name"] == "ComponentNetworkCnnFixture":
        classifier = np.asarray(
            [[row - 5, 3 - row, (row % 3) - 1, 1] for row in range(10)],
            dtype=np.int8,
        )
        return {
            0: np.asarray([1], dtype="<i4"),
            1: np.asarray([0], dtype="<i4"),
            2: np.asarray([0], dtype=np.uint8),
            3: np.asarray([64, 32, 96, -64], dtype=np.int8),
            4: classifier,
            5: np.arange(-5, 5, dtype="<i4"),
        }
    if config["name"] == "DepthwiseTailNetworkFixture":
        classifier = np.asarray(
            [[((row * 5 + column * 3) % 11) - 5 for column in range(12)] for row in range(10)],
            dtype=np.int8,
        )
        return {
            0: np.asarray([2, -3, 4], dtype=np.int8).reshape(3, 1, 1, 1),
            1: np.asarray([1, -2, 3], dtype="<i4"),
            2: np.asarray([1], dtype=np.uint8),
            3: classifier,
            4: np.arange(-9, 11, 2, dtype="<i4"),
        }
    if config["name"] == "Int4LinearNetworkFixture":
        return {
            0: np.asarray(
                [[((row * 3 + column * 5) % 16) - 8 for column in range(4)] for row in range(10)],
                dtype=np.int8,
            ),
            1: np.arange(-9, 11, 2, dtype="<i4"),
        }
    if config["name"] == "Sparse2of4LinearNetworkFixture":
        patterns = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        weights = np.zeros((10, 4), dtype=np.int8)
        for row in range(10):
            first, second = patterns[row % len(patterns)]
            weights[row, first] = row + 1
            weights[row, second] = -(row + 2)
        return {0: weights, 1: np.arange(-9, 11, 2, dtype="<i4")}
    weights = np.asarray(
        [[row - 5, 3 - row, (row % 3) - 1, 1] for row in range(10)],
        dtype=np.int8,
    )
    return {
        0: np.asarray([1], dtype="<i4"),
        1: np.asarray([0], dtype="<i4"),
        2: np.asarray([0], dtype=np.uint8),
        3: np.asarray([64, 32, 96, -64], dtype=np.int8),
        4: np.asarray([16384, 11585], dtype="<i4"),
        5: np.asarray([0, 11585], dtype="<i4"),
        6: weights,
        7: np.arange(-5, 5, dtype="<i4"),
    }


def write_parameters(build: Path, config: dict) -> Path:
    """Serialize a schema-v2 aligned parameter blob and manifest."""
    params = build / "params"
    params.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    records = []
    values = parameter_values(config)
    for specification in config["parameter_tensors"]:
        while len(blob) % 4:
            blob.append(0)
        offset = len(blob)
        value = values[specification["id"]]
        if specification["dtype"] == "int4":
            flattened = np.asarray(value, dtype=np.int8).reshape(-1)
            if np.any(flattened < -8) or np.any(flattened > 7):
                raise ValueError(f"{specification['name']} exceeds signed int4")
            packed = np.zeros((flattened.size + 1) // 2, dtype=np.uint8)
            packed |= flattened[0::2].astype(np.uint8) & 0x0F
            packed[: flattened.size // 2] |= (flattened[1::2].astype(np.uint8) & 0x0F) << 4
            payload = packed.tobytes()
        elif specification["dtype"] == "sparse2of4-int8":
            groups = np.asarray(value, dtype=np.int8).reshape(-1, 4)
            patterns = {
                (0, 1): 0,
                (0, 2): 1,
                (0, 3): 2,
                (1, 2): 3,
                (1, 3): 4,
                (2, 3): 5,
            }
            encoded = bytearray()
            for group in groups:
                positions = tuple(int(index) for index in np.flatnonzero(group))
                if positions not in patterns:
                    raise ValueError(f"invalid sparse2of4 group {group}")
                encoded.extend((int(group[positions[0]]) & 0xFF, int(group[positions[1]]) & 0xFF))
                encoded.append(patterns[positions])
            payload = bytes(encoded)
        else:
            payload = value.tobytes(order="C")
        blob.extend(payload)
        records.append(
            {
                **specification,
                "offset_bytes": offset,
                "byte_size": len(payload),
            }
        )

    parameter_file = params / "parameters.bin"
    write_bytes_if_changed(parameter_file, bytes(blob))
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
    write_text_if_changed(
        params / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return params


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", default="network.json")
    parser.add_argument("--output", type=Path, default=HERE / "build")
    args = parser.parse_args()
    network = Path(args.network)
    if not network.is_absolute():
        network = HERE / network
    config = validate_network(load_json(network))
    build = args.output if args.output.is_absolute() else HERE / args.output
    build.mkdir(parents=True, exist_ok=True)
    params = write_parameters(build, config)
    if config["name"] == "EmbeddingNetworkFixture":
        inputs = np.asarray([[[[0, 3, 7, 1]]]], dtype=np.int8)
    elif config["name"] == "GatherNetworkFixture":
        inputs = np.asarray([[[[10, -20, 30, 40, 3, 1, 0, 0]]]], dtype=np.int8)
    elif config["name"] == "TextEncoderNetworkFixture":
        inputs = np.asarray([[[[0, 1, 2, 3]]]], dtype=np.int8)
    elif config["name"] == "PerChannelRequantizeNetworkFixture":
        inputs = np.asarray([[[[-8, -3, 4], [5, 7, 11]]]], dtype=np.int8)
    elif config["name"] == "DepthwiseTailNetworkFixture":
        inputs = np.asarray(
            [
                [
                    [[-8, 4], [7, -2]],
                    [[5, -6], [3, 9]],
                    [[-11, 2], [6, -4]],
                ]
            ],
            dtype=np.int8,
        )
    else:
        inputs = np.asarray([[[[-8, 4], [7, -2]]]], dtype=np.int8)
    write_bytes_if_changed(build / "inputs.i8", inputs.tobytes())
    logits = infer(inputs, config, params)[0].astype("<i4")
    category = int(np.argmax(logits))
    result = b"OAO1" + struct.pack("<II", 1, logits.size)
    result += logits.tobytes() + struct.pack("<HH", category, 0)
    write_bytes_if_changed(build / "expected.bin", result)


if __name__ == "__main__":
    main()
