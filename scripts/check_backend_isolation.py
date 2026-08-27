#!/usr/bin/env python3
"""Reject source-level dependencies between HDL backend directories."""

from __future__ import annotations

import sys
from pathlib import Path

BACKENDS = ("verilog", "chisel", "spinal")
SOURCE_SUFFIXES = {".mk", ".py", ".scala", ".sv", ".v", ".sbt"}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    failures: list[str] = []
    for backend in BACKENDS:
        backend_root = root / "hw" / backend
        forbidden = [f"hw/{other}/" for other in BACKENDS if other != backend]
        for path in backend_root.rglob("*"):
            if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
                continue
            if any(part in {"build", "out", "target"} for part in path.parts):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for marker in forbidden:
                if marker in text:
                    failures.append(f"{path.relative_to(root)} references {marker}")
    if failures:
        print("Backend isolation: FAIL", file=sys.stderr)
        print("\n".join(failures), file=sys.stderr)
        return 1
    print("Backend isolation: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
