#!/usr/bin/env python3
"""Compare two OpenAccel OAO1 result streams exactly."""

import argparse
import struct
from pathlib import Path


MAGIC = b"OAO1"
HEADER_BYTES = 12


def decode(path: str) -> list[tuple[tuple[int, ...], int]]:
    """Decode logits and classifications from one OAO1 result file."""
    data = Path(path).read_bytes()
    if len(data) < HEADER_BYTES or data[:4] != MAGIC:
        raise ValueError(f"invalid OAO1 file: {path}")

    sample_count, score_count = struct.unpack_from("<II", data, 4)
    bytes_per_sample = score_count * 4 + 4
    expected_size = HEADER_BYTES + sample_count * bytes_per_sample
    if len(data) != expected_size:
        raise ValueError(
            f"wrong OAO1 size for {path}: expected {expected_size}, got {len(data)}"
        )

    result = []
    offset = HEADER_BYTES
    for _ in range(sample_count):
        logits = struct.unpack_from(f"<{score_count}i", data, offset)
        classification_offset = offset + score_count * 4
        predicted, reserved = struct.unpack_from("<HH", data, classification_offset)
        if reserved:
            raise ValueError(f"non-zero OAO1 reserved field in {path}")
        result.append((logits, predicted))
        offset += bytes_per_sample
    return result


def compare(expected_path: str, actual_path: str) -> int:
    """Compare two decoded streams and return the number of samples."""
    expected = decode(expected_path)
    actual = decode(actual_path)
    if len(expected) != len(actual):
        raise SystemExit(
            f"sample count mismatch: expected {len(expected)}, got {len(actual)}"
        )

    for sample, (wanted, received) in enumerate(zip(expected, actual)):
        if wanted != received:
            raise SystemExit(
                f"sample {sample} mismatch: expected {wanted}, got {received}"
            )
    return len(actual)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("expected")
    parser.add_argument("actual")
    args = parser.parse_args()

    sample_count = compare(args.expected, args.actual)
    print(
        f"runtime regression: PASS {sample_count} samples, "
        "exact logits/classes"
    )


if __name__ == "__main__":
    main()
