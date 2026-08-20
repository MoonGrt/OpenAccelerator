#!/usr/bin/env python3
"""Print or verify the canonical OpenAccel signed-int8 Q4 GELU LUT."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sw" / "runtime"))
from ir import gelu_q4_lut  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("gelu_q4_lut.json"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    contents = (json.dumps({"dtype": "int8", "fraction_bits": 4,
                            "round": "nearest_away", "values": gelu_q4_lut()},
                           indent=2) + "\n").encode()
    if args.check:
        if not args.output.is_file() or args.output.read_bytes() != contents:
            print(f"stale GELU LUT: {args.output}", file=sys.stderr)
            return 2
        print(f"GELU LUT: PASS ({len(gelu_q4_lut())} entries)")
        return 0
    args.output.write_bytes(contents)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
