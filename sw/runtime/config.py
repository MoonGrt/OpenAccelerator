#!/usr/bin/env python3
"""Validate OpenAccel network configurations and parameter artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


SCHEMA_VERSION = 1
ACTIVATIONS = {"identity", "relu", "relu6", "leaky_relu", "hard_swish", "gelu_approx"}
CONVOLUTIONS = {"conv2d", "depthwise_conv2d", "pointwise_conv2d"}
POOLS = {"max_pool2d", "avg_pool2d", "global_avg_pool2d"}
SEQUENTIAL_OPS = CONVOLUTIONS | POOLS | ACTIVATIONS | {"flatten", "linear", "layer_norm"}


class ConfigError(ValueError):
    pass


def canonical_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"missing network configuration: {path}") from error
    except json.JSONDecodeError as error:
        raise ConfigError(f"invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ConfigError("network configuration root must be an object")
    return value


def _shape(value, field: str) -> list[int]:
    if not isinstance(value, list) or not value or any(not isinstance(item, int) or item <= 0 for item in value):
        raise ConfigError(f"{field} must be a non-empty list of positive integers")
    return value


def _pair(value, field: str, allow_zero: bool = False) -> tuple[int, int]:
    valid = (lambda item: isinstance(item, int) and item >= 0) if allow_zero else (
        lambda item: isinstance(item, int) and item > 0)
    if not isinstance(value, list) or len(value) != 2 or any(not valid(item) for item in value):
        raise ConfigError(f"{field} must contain two integers")
    return value[0], value[1]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _validate_layer(layer: dict, current: list[int], index: int) -> list[int]:
    prefix = f"layers[{index}]"
    _require(isinstance(layer, dict), f"{prefix} must be an object")
    name = layer.get("name")
    op = layer.get("op")
    _require(isinstance(name, str) and name, f"{prefix}.name must be non-empty")
    _require(op in SEQUENTIAL_OPS, f"{prefix} ({name}) uses unsupported op {op!r}")
    declared_input = _shape(layer.get("input_shape"), f"{prefix}.input_shape")
    _require(declared_input == current,
             f"{prefix} ({name}) input shape {declared_input} does not follow {current}")

    expected_weight = None
    expected_bias = None
    if op in CONVOLUTIONS:
        _require(len(current) == 3, f"{prefix} convolution input must be CHW")
        channels, height, width = current
        kernel_h, kernel_w = _pair(layer.get("kernel"), f"{prefix}.kernel")
        stride_h, stride_w = _pair(layer.get("stride"), f"{prefix}.stride")
        padding_h, padding_w = _pair(layer.get("padding"), f"{prefix}.padding", allow_zero=True)
        _require(padding_h == 0 and padding_w == 0,
                 f"{prefix} only zero padding is supported")
        out_channels = layer.get("out_channels")
        groups = layer.get("groups")
        _require(isinstance(out_channels, int) and out_channels > 0,
                 f"{prefix}.out_channels must be positive")
        _require(isinstance(groups, int) and groups > 0, f"{prefix}.groups must be positive")
        if op == "depthwise_conv2d":
            _require(groups == channels and out_channels == channels,
                     f"{prefix} depthwise convolution requires multiplier one")
        elif op == "pointwise_conv2d":
            _require(kernel_h == kernel_w == 1 and groups == 1,
                     f"{prefix} pointwise convolution requires 1x1 kernel and groups=1")
        else:
            _require(groups == 1, f"{prefix} standard convolution requires groups=1")
        expected_weight = out_channels * (channels // groups) * kernel_h * kernel_w
        expected_bias = out_channels
        out_h = (height - kernel_h) // stride_h + 1
        out_w = (width - kernel_w) // stride_w + 1
        _require(out_h > 0 and out_w > 0, f"{prefix} kernel exceeds input")
        computed = [out_channels, out_h, out_w]
    elif op in {"max_pool2d", "avg_pool2d"}:
        _require(len(current) == 3, f"{prefix} pooling input must be CHW")
        _require(_pair(layer.get("kernel"), f"{prefix}.kernel") == (2, 2) and
                 _pair(layer.get("stride"), f"{prefix}.stride") == (2, 2),
                 f"{prefix} supports only 2x2 stride-2 pooling")
        _require(current[1] % 2 == 0 and current[2] % 2 == 0,
                 f"{prefix} pooling input dimensions must be even")
        computed = [current[0], current[1] // 2, current[2] // 2]
    elif op == "global_avg_pool2d":
        _require(len(current) == 3, f"{prefix} global pooling input must be CHW")
        computed = [current[0], 1, 1]
    elif op == "flatten":
        total = 1
        for dimension in current:
            total *= dimension
        computed = [total]
    elif op == "linear":
        _require(len(current) == 1, f"{prefix} linear input must be a vector")
        features = layer.get("out_features")
        _require(isinstance(features, int) and features > 0,
                 f"{prefix}.out_features must be positive")
        expected_weight = features * current[0]
        expected_bias = features
        computed = [features]
    elif op == "layer_norm":
        _require(len(current) == 1, f"{prefix} LayerNorm input must be a vector")
        _require(layer.get("elements") == current[0],
                 f"{prefix}.elements must equal the input length")
        scale = layer.get("output_scale")
        _require(scale == 16, f"{prefix}.output_scale must be 16 for Q4 LayerNorm")
        computed = current
    else:
        # All remaining supported operations are element-wise activations.
        parameter = layer.get("parameter", 0)
        _require(isinstance(parameter, int) and 0 <= parameter <= 255,
                 f"{prefix}.parameter must fit uint8")
        expected_parameters = {
            "identity": 0, "relu": 0, "relu6": 96,
            "leaky_relu": 13, "hard_swish": 48, "gelu_approx": 0,
        }
        _require(parameter == expected_parameters[op],
                 f"{prefix}.parameter must be {expected_parameters[op]} for {op}")
        computed = current

    if expected_weight is not None:
        parameters = layer.get("parameters")
        _require(isinstance(parameters, dict), f"{prefix}.parameters is required")
        weight = parameters.get("weight")
        bias = parameters.get("bias")
        _require(isinstance(weight, dict) and isinstance(bias, dict),
                 f"{prefix} requires weight and bias bindings")
        expected_file = "kernels.bin" if op in CONVOLUTIONS else "weights.bin"
        _require(weight.get("file") == expected_file and weight.get("dtype") == "int8",
                 f"{prefix} has an invalid weight binding")
        _require(weight.get("count") == expected_weight and
                 isinstance(weight.get("offset"), int) and weight["offset"] >= 0,
                 f"{prefix} weight count/offset is invalid")
        _require(bias.get("file") == "biases.bin" and bias.get("dtype") == "int32-le",
                 f"{prefix} has an invalid bias binding")
        _require(bias.get("count") == expected_bias and
                 isinstance(bias.get("offset"), int) and bias["offset"] >= 0,
                 f"{prefix} bias count/offset is invalid")
        requantize = layer.get("requantize")
        if requantize is not None:
            _require(isinstance(requantize, dict) and requantize.get("file") == "shifts.bin" and
                     isinstance(requantize.get("offset"), int) and requantize["offset"] >= 0 and
                     requantize.get("round") == "nearest_away",
                     f"{prefix}.requantize is invalid")
    declared_output = _shape(layer.get("output_shape"), f"{prefix}.output_shape")
    _require(declared_output == computed,
             f"{prefix} ({name}) output shape {declared_output} should be {computed}")
    return computed


def validate_network(config: dict) -> dict:
    _require(config.get("schema_version") == SCHEMA_VERSION,
             f"schema_version must be {SCHEMA_VERSION}")
    _require(isinstance(config.get("name"), str) and config["name"], "name is required")
    input_spec = config.get("input")
    _require(isinstance(input_spec, dict), "input must be an object")
    _require(input_spec.get("dtype") == "int8", "only int8 input is supported")
    _require(input_spec.get("layout") == "CHW", "only CHW input layout is supported")
    _require(input_spec.get("batch") == 1, "only batch=1 hardware is supported")
    current = _shape(input_spec.get("shape"), "input.shape")
    _require(len(current) == 3, "input.shape must be CHW")
    layers = config.get("layers")
    _require(isinstance(layers, list) and layers, "layers must be a non-empty list")
    names: set[str] = set()
    for index, layer in enumerate(layers):
        _require(layer.get("name") not in names, f"duplicate layer name {layer.get('name')!r}")
        names.add(layer.get("name"))
        current = _validate_layer(layer, current, index)
    _require(layers[-1].get("op") == "linear", "the final layer must be linear")
    weighted_indices = [index for index, layer in enumerate(layers)
                        if layer.get("op") in CONVOLUTIONS | {"linear"}]
    for index in weighted_indices[:-1]:
        _require("requantize" in layers[index],
                 f"layers[{index}] requires an int8 requantization slot")
    _require("requantize" not in layers[weighted_indices[-1]],
             "the final linear layer must retain int32 logits")
    output = config.get("output")
    _require(isinstance(output, dict), "output must be an object")
    _require(output.get("dtype") == "int32", "output dtype must be int32")
    _require(output.get("shape") == current, "output shape must match the final layer")
    _require(output.get("classes") == current[0] and current[0] <= 65535,
             "output classes must match logits and fit uint16")
    parameters = config.get("parameters")
    _require(isinstance(parameters, dict) and isinstance(parameters.get("manifest"), str),
             "parameters.manifest is required")
    return config


def network_sha(config: dict) -> str:
    return sha256_bytes(canonical_bytes(validate_network(config)))


def parameter_counts(config: dict) -> dict[str, int]:
    """Return required artifact element counts and reject sparse bindings."""
    validated = validate_network(config)
    intervals: dict[str, list[tuple[int, int, str]]] = {
        "kernels": [], "weights": [], "biases": [], "shifts": []}
    file_kinds = {
        "kernels.bin": "kernels", "weights.bin": "weights",
        "biases.bin": "biases",
    }
    for layer in validated["layers"]:
        for binding in layer.get("parameters", {}).values():
            kind = file_kinds[binding["file"]]
            begin = binding["offset"]
            intervals[kind].append((begin, begin + binding["count"], layer["name"]))
        requantize = layer.get("requantize")
        if requantize:
            begin = requantize["offset"]
            intervals["shifts"].append((begin, begin + 1, layer["name"]))
    counts: dict[str, int] = {}
    for kind, ranges in intervals.items():
        cursor = 0
        for begin, end, name in sorted(ranges):
            _require(begin == cursor,
                     f"{kind} binding for {name!r} starts at {begin}, expected {cursor}")
            cursor = end
        counts[kind] = cursor
    return counts


def _safe_relative(path: str, field: str) -> Path:
    value = Path(path)
    if value.is_absolute() or ".." in value.parts:
        raise ConfigError(f"{field} must be a safe relative path")
    return value


def validate_artifacts(network_path: Path, parameter_root: Path | None = None) -> tuple[dict, dict, str]:
    config = validate_network(load_json(network_path))
    digest = network_sha(config)
    manifest_rel = _safe_relative(config["parameters"]["manifest"], "parameters.manifest")
    _require(manifest_rel.name == "manifest.json",
             "parameters.manifest must name manifest.json")
    manifest_path = (parameter_root / manifest_rel.name if parameter_root is not None
                     else network_path.parent / manifest_rel)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"missing parameter manifest: {manifest_path}") from error
    except json.JSONDecodeError as error:
        raise ConfigError(f"invalid parameter manifest {manifest_path}: {error}") from error
    _require(manifest.get("network_sha256") == digest,
             "parameter manifest was exported for a different network configuration")
    root = parameter_root if parameter_root is not None else manifest_path.parent
    files = manifest.get("sha256")
    _require(isinstance(files, dict) and files, "manifest.sha256 must list parameter files")
    for name, expected in files.items():
        relative = _safe_relative(name, f"manifest.sha256[{name!r}]")
        path = root / relative
        try:
            contents = path.read_bytes()
        except FileNotFoundError as error:
            raise ConfigError(f"missing trained parameter file: {path}") from error
        actual = sha256_bytes(contents)
        _require(actual == expected, f"SHA256 mismatch for {path}")
    counts = manifest.get("counts", {})
    required_counts = parameter_counts(config)
    for kind, required in required_counts.items():
        _require(counts.get(kind) == required,
                 f"manifest count for {kind} is {counts.get(kind)!r}, expected {required}")
    expected_sizes = {
        "kernels.bin": counts.get("kernels", -1),
        "weights.bin": counts.get("weights", -1),
        "biases.bin": counts.get("biases", -1) * 4,
        "shifts.bin": counts.get("shifts", -1),
    }
    for name, size in expected_sizes.items():
        _require(isinstance(size, int) and size >= 0, f"invalid count for {name}")
        path = root / name
        _require(path.is_file(), f"missing trained parameter file: {path}")
        _require(path.stat().st_size == size, f"wrong file size for {path}")
    shifts_path = root / "shifts.bin"
    if shifts_path.is_file():
        _require(all(value <= 63 for value in shifts_path.read_bytes()),
                 f"shift value exceeds the 6-bit interface in {shifts_path}")
    return config, manifest, digest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("network", type=Path)
    parser.add_argument("--params", type=Path)
    parser.add_argument("--print-sha", action="store_true")
    args = parser.parse_args()
    try:
        _, _, digest = validate_artifacts(args.network, args.params)
    except ConfigError as error:
        print(f"OpenAccel configuration error: {error}", file=sys.stderr)
        return 2
    if args.print_sha:
        print(digest)
    else:
        print(f"OpenAccel network configuration: PASS ({digest[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
