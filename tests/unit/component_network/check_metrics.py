#!/usr/bin/env python3
"""Check that the RTL parameter stream consumes physical storage words."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def storage_words(parameter: dict) -> int:
    """Return the number of 32-bit handshakes required by one tensor."""
    count = parameter["count"]
    if parameter["dtype"] == "int4":
        return (count + 7) // 8
    if parameter["dtype"] == "sparse2of4-int8":
        return count // 4
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    args = parser.parse_args()

    network = json.loads(args.network.read_text(encoding="utf-8"))
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    expected = sum(storage_words(parameter) for parameter in network["parameter_tensors"])
    actual = metrics["rtl_cycles"]["parameter_load"]
    if actual != expected:
        raise SystemExit(f"parameter load cycles mismatch: expected {expected}, got {actual}")
    print(f"compact parameter stream: PASS ({actual} storage-word cycles)")


if __name__ == "__main__":
    main()
