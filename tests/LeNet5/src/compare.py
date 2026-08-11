#!/usr/bin/env python3
"""Compare two OpenAccel OAO1 result streams byte-for-byte."""

import argparse
import struct
from pathlib import Path


def decode(path):
    contents = Path(path).read_bytes()
    if len(contents) < 12 or contents[:4] != b"OAO1":
        raise ValueError(f"invalid OAO1 file: {path}")
    samples, scores = struct.unpack_from("<II", contents, 4)
    record_size = scores * 4 + 4
    if len(contents) != 12 + samples * record_size:
        raise ValueError(f"wrong OAO1 size: {path}")
    result = []
    offset = 12
    for _ in range(samples):
        logits = struct.unpack_from(f"<{scores}i", contents, offset)
        predicted, reserved = struct.unpack_from("<HH", contents, offset + scores * 4)
        if reserved != 0:
            raise ValueError(f"non-zero reserved field: {path}")
        result.append((logits, predicted))
        offset += record_size
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("expected")
    parser.add_argument("actual")
    args = parser.parse_args()
    expected = decode(args.expected)
    actual = decode(args.actual)
    if len(expected) != len(actual):
        raise SystemExit(f"sample count mismatch: expected {len(expected)}, got {len(actual)}")
    for sample, (wanted, got) in enumerate(zip(expected, actual)):
        if wanted != got:
            for index, (left, right) in enumerate(zip(wanted[0], got[0])):
                if left != right:
                    raise SystemExit(
                        f"sample {sample} score {index}: expected {left}, got {right}")
            raise SystemExit(
                f"sample {sample} class: expected {wanted[1]}, got {got[1]}")
    print(f"LeNet5 runtime regression: PASS {len(actual)}/10 classes, exact logits")


if __name__ == "__main__":
    main()
