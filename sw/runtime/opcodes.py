#!/usr/bin/env python3
"""Load the stable OpenAccel network-opcode ABI from its single registry."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

REGISTRY_PATH = Path(__file__).with_name("opcodes.json")


def _load_registry() -> tuple[int, tuple[dict, ...]]:
    document = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    operations = tuple(document["operations"])
    values = [operation["value"] for operation in operations]
    names = [operation["name"] for operation in operations]
    symbols = [operation["symbol"] for operation in operations]
    sv_symbols = [operation["sv_symbol"] for operation in operations]

    if values != list(range(1, len(operations) + 1)):
        raise ValueError("opcode values must be dense, ordered, and start at one")
    if len(names) != len(set(names)):
        raise ValueError("opcode names must be unique")
    if len(symbols) != len(set(symbols)) or len(sv_symbols) != len(set(sv_symbols)):
        raise ValueError("backend opcode symbols must be unique")
    return document["abi_version"], operations


OPCODE_ABI_VERSION, OPCODE_REGISTRY = _load_registry()
OPCODE_NAMES = tuple(operation["name"] for operation in OPCODE_REGISTRY)
OPCODES = {operation["name"]: operation["value"] for operation in OPCODE_REGISTRY}

_families: defaultdict[str, set[str]] = defaultdict(set)
for _operation in OPCODE_REGISTRY:
    _families[_operation["family"]].add(_operation["name"])
OPCODE_FAMILIES = {name: frozenset(values) for name, values in _families.items()}
ALL_OPERATIONS = frozenset(OPCODE_NAMES)
