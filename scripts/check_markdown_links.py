#!/usr/bin/env python3
"""Check repository-local links in Markdown without accessing the network."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"(?<!!)\[[^]]*]\(([^)]+)\)")


def main() -> int:
    failures: list[str] = []
    for document in sorted(ROOT.rglob("*.md")):
        if any(part in {"build", "out", "target", ".git"} for part in document.parts):
            continue
        text = document.read_text(encoding="utf-8")
        for match in LINK.finditer(text):
            raw = match.group(1).strip().split(maxsplit=1)[0].strip("<>")
            if not raw or raw.startswith(("#", "http://", "https://", "mailto:")):
                continue
            relative = unquote(raw.split("#", 1)[0])
            target = (document.parent / relative).resolve()
            try:
                target.relative_to(ROOT)
            except ValueError:
                failures.append(f"{document.relative_to(ROOT)}: link escapes repository: {raw}")
                continue
            if not target.exists():
                failures.append(f"{document.relative_to(ROOT)}: missing link target: {raw}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print("Markdown links: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
