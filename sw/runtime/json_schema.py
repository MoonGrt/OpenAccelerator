#!/usr/bin/env python3
"""Small dependency-free validator for the JSON Schema features OpenAccel uses."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any


class JsonSchemaError(ValueError):
    """Raised when a document violates the machine-readable schema."""


@lru_cache(maxsize=None)
def _read_schema(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_reference(reference: str, schema_path: Path, root: dict) -> tuple[dict, Path, dict]:
    if reference.startswith("#/"):
        target: Any = root
        for part in reference[2:].split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")]
        return target, schema_path, root
    target_path = (schema_path.parent / reference).resolve()
    target_root = _read_schema(target_path)
    return target_root, target_path, target_root


def _matches_type(value: Any, expected: str) -> bool:
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
    }.get(expected, True)


def _validate(value: Any, schema: dict, schema_path: Path, root: dict, field: str) -> None:
    if "$ref" in schema:
        target, target_path, target_root = _resolve_reference(schema["$ref"], schema_path, root)
        _validate(value, target, target_path, target_root, field)
        return
    if "const" in schema and value != schema["const"]:
        raise JsonSchemaError(f"{field} must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        description = "uses unsupported op; " if field.endswith(".op") else ""
        raise JsonSchemaError(f"{field} {description}must be one of {schema['enum']}")

    expected_type = schema.get("type")
    if expected_type is not None and not _matches_type(value, expected_type):
        raise JsonSchemaError(f"{field} must be a JSON {expected_type}")

    if isinstance(value, dict):
        object_field = (
            f"{field} ({value['name']})"
            if field.startswith("$.nodes[") and isinstance(value.get("name"), str)
            else field
        )
        properties = schema.get("properties", {})
        for required in schema.get("required", []):
            if required not in value:
                raise JsonSchemaError(f"{object_field}.{required} is required")
        additional = schema.get("additionalProperties", True)
        for name, item in value.items():
            child = f"{object_field}.{name}"
            if name in properties:
                _validate(item, properties[name], schema_path, root, child)
            elif additional is False:
                raise JsonSchemaError(f"{child} is not allowed")
            elif isinstance(additional, dict):
                _validate(item, additional, schema_path, root, child)
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            raise JsonSchemaError(f"{field} has too few items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise JsonSchemaError(f"{field} has too many items")
        if "items" in schema:
            for index, item in enumerate(value):
                _validate(item, schema["items"], schema_path, root, f"{field}[{index}]")
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            raise JsonSchemaError(f"{field} is too short")
    elif isinstance(value, int) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise JsonSchemaError(f"{field} must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise JsonSchemaError(f"{field} must be at most {schema['maximum']}")


def validate_json_schema(document: dict, schema_path: Path) -> None:
    """Validate a document against the supported draft-2020-12 subset."""
    resolved = schema_path.resolve()
    root = _read_schema(resolved)
    _validate(document, root, resolved, root, "$")
