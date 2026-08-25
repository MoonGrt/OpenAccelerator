#!/usr/bin/env python3
"""Validate OpenAccel schema-v1/v2 network configurations and artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path


SCHEMA_VERSION = 2
ACTIVATIONS = {"identity", "relu", "relu6", "leaky_relu", "hard_swish", "gelu_approx"}
CONVOLUTIONS = {"conv2d", "depthwise_conv2d", "pointwise_conv2d"}
POOLS = {"max_pool2d", "avg_pool2d", "global_avg_pool2d"}
V1_OPS = CONVOLUTIONS | POOLS | ACTIVATIONS | {"flatten", "linear", "layer_norm"}
V2_OPS = V1_OPS | {
    "reshape", "permute", "tensor_add", "parameter_add", "matmul",
    "requantize", "softmax", "reduce_mean", "layer_norm_affine", "concat",
}
PARAM_DTYPES = {"int8": 1, "uint8": 1, "int32-le": 4}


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


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _shape(value, field: str, ranks: set[int] | None = None) -> list[int]:
    _require(isinstance(value, list) and value and
             all(isinstance(item, int) and item > 0 for item in value),
             f"{field} must be a non-empty list of positive integers")
    if ranks is not None:
        _require(len(value) in ranks, f"{field} rank must be one of {sorted(ranks)}")
    return value


def _elements(shape: list[int]) -> int:
    return math.prod(shape)


def _pair(value, field: str, allow_zero: bool = False) -> tuple[int, int]:
    valid = ((lambda item: isinstance(item, int) and item >= 0) if allow_zero else
             (lambda item: isinstance(item, int) and item > 0))
    _require(isinstance(value, list) and len(value) == 2 and all(valid(item) for item in value),
             f"{field} must contain two integers")
    return value[0], value[1]


def _activation_parameter(op: str) -> int:
    return {"identity": 0, "relu": 0, "relu6": 96,
            "leaky_relu": 13, "hard_swish": 48, "gelu_approx": 0}[op]


def _validate_v1_layer(layer: dict, current: list[int], index: int) -> list[int]:
    prefix = f"layers[{index}]"
    _require(isinstance(layer, dict), f"{prefix} must be an object")
    name, op = layer.get("name"), layer.get("op")
    _require(isinstance(name, str) and name, f"{prefix}.name must be non-empty")
    _require(op in V1_OPS, f"{prefix} ({name}) uses unsupported op {op!r}")
    _require(_shape(layer.get("input_shape"), f"{prefix}.input_shape") == current,
             f"{prefix} ({name}) input shape does not follow {current}")
    expected_weight = expected_bias = None
    if op in CONVOLUTIONS:
        _require(len(current) == 3, f"{prefix} convolution input must be CHW")
        channels, height, width = current
        kh, kw = _pair(layer.get("kernel"), f"{prefix}.kernel")
        sh, sw = _pair(layer.get("stride"), f"{prefix}.stride")
        ph, pw = _pair(layer.get("padding"), f"{prefix}.padding", True)
        _require(ph == pw == 0, f"{prefix} only zero padding is supported")
        out_channels, groups = layer.get("out_channels"), layer.get("groups")
        _require(isinstance(out_channels, int) and out_channels > 0,
                 f"{prefix}.out_channels must be positive")
        _require(isinstance(groups, int) and groups > 0 and channels % groups == 0 and
                 out_channels % groups == 0, f"{prefix}.groups is invalid")
        if op == "depthwise_conv2d":
            _require(groups == channels == out_channels,
                     f"{prefix} depthwise convolution requires multiplier one")
        elif op == "pointwise_conv2d":
            _require((kh, kw, groups) == (1, 1, 1),
                     f"{prefix} pointwise convolution requires 1x1 groups=1")
        else:
            _require(groups == 1, f"{prefix} standard convolution requires groups=1")
        out_h, out_w = (height - kh) // sh + 1, (width - kw) // sw + 1
        _require(out_h > 0 and out_w > 0, f"{prefix} kernel exceeds input")
        expected_weight = out_channels * (channels // groups) * kh * kw
        expected_bias = out_channels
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
        computed = [_elements(current)]
    elif op == "linear":
        _require(len(current) == 1, f"{prefix} linear input must be a vector")
        features = layer.get("out_features")
        _require(isinstance(features, int) and features > 0,
                 f"{prefix}.out_features must be positive")
        expected_weight, expected_bias = features * current[-1], features
        computed = [features]
    elif op == "layer_norm":
        _require(len(current) == 1 and layer.get("elements") == current[-1],
                 f"{prefix} LayerNorm length is invalid")
        _require(layer.get("output_scale") == 16,
                 f"{prefix}.output_scale must be 16 for Q4 LayerNorm")
        computed = current
    else:
        _require(layer.get("parameter", 0) == _activation_parameter(op),
                 f"{prefix}.parameter is invalid for {op}")
        computed = current
    if expected_weight is not None:
        parameters = layer.get("parameters")
        _require(isinstance(parameters, dict), f"{prefix}.parameters is required")
        weight, bias = parameters.get("weight"), parameters.get("bias")
        _require(isinstance(weight, dict) and isinstance(bias, dict),
                 f"{prefix} requires weight and bias bindings")
        expected_file = "kernels.bin" if op in CONVOLUTIONS else "weights.bin"
        _require(weight.get("file") == expected_file and weight.get("dtype") == "int8" and
                 weight.get("count") == expected_weight and
                 isinstance(weight.get("offset"), int) and weight["offset"] >= 0,
                 f"{prefix} weight binding is invalid")
        _require(bias.get("file") == "biases.bin" and bias.get("dtype") == "int32-le" and
                 bias.get("count") == expected_bias and
                 isinstance(bias.get("offset"), int) and bias["offset"] >= 0,
                 f"{prefix} bias binding is invalid")
    _require(_shape(layer.get("output_shape"), f"{prefix}.output_shape") == computed,
             f"{prefix} ({name}) output shape should be {computed}")
    return computed


def _validate_v1(config: dict) -> dict:
    input_spec = config.get("input")
    _require(isinstance(input_spec, dict) and input_spec.get("batch") == 1 and
             input_spec.get("dtype") == "int8" and input_spec.get("layout") == "CHW",
             "schema v1 input must be batch-one int8 CHW")
    current = _shape(input_spec.get("shape"), "input.shape", {3})
    layers = config.get("layers")
    _require(isinstance(layers, list) and layers, "layers must be a non-empty list")
    names: set[str] = set()
    for index, layer in enumerate(layers):
        _require(layer.get("name") not in names, f"duplicate layer name {layer.get('name')!r}")
        names.add(layer.get("name"))
        current = _validate_v1_layer(layer, current, index)
    _require(layers[-1].get("op") == "linear", "the final layer must be linear")
    output = config.get("output")
    _require(isinstance(output, dict) and output.get("dtype") == "int32" and
             output.get("shape") == current and output.get("classes") == current[-1],
             "schema v1 output must match final int32 logits")
    _require(isinstance(config.get("parameters"), dict) and
             isinstance(config["parameters"].get("manifest"), str),
             "parameters.manifest is required")
    return config


def _parameter_map(config: dict) -> dict[int, dict]:
    values = config.get("parameter_tensors")
    _require(isinstance(values, list), "parameter_tensors must be a list")
    result: dict[int, dict] = {}
    names: set[str] = set()
    for index, value in enumerate(values):
        prefix = f"parameter_tensors[{index}]"
        _require(isinstance(value, dict), f"{prefix} must be an object")
        ident, name, dtype = value.get("id"), value.get("name"), value.get("dtype")
        _require(ident == index, f"{prefix}.id must be dense and equal {index}")
        _require(isinstance(name, str) and name and name not in names,
                 f"{prefix}.name must be unique")
        _require(dtype in PARAM_DTYPES, f"{prefix}.dtype is unsupported")
        shape = _shape(value.get("shape"), f"{prefix}.shape", {1, 2, 3, 4})
        _require(value.get("count") == _elements(shape), f"{prefix}.count must match shape")
        result[ident] = value
        names.add(name)
    return result


def _param(parameters: dict[int, dict], ident, dtype: str, shape: list[int], field: str) -> int:
    _require(isinstance(ident, int) and ident in parameters, f"{field} has invalid parameter ID")
    value = parameters[ident]
    _require(value["dtype"] == dtype and value["shape"] == shape,
             f"{field} expects {dtype} {shape}, got {value['dtype']} {value['shape']}")
    return ident


def _v2_output_shape(node: dict, inputs: list[list[int]], parameters: dict[int, dict],
                     prefix: str) -> list[int]:
    op = node.get("op")
    attrs = node.get("attrs", {})
    params = node.get("parameters", {})
    _require(op in V2_OPS, f"{prefix} uses unsupported op {op!r}")
    _require(isinstance(attrs, dict) and isinstance(params, dict),
             f"{prefix}.attrs and parameters must be objects")
    unary = len(inputs) == 1
    if op in CONVOLUTIONS:
        _require(unary and len(inputs[0]) == 3, f"{prefix} convolution requires CHW input")
        channels, height, width = inputs[0]
        out_channels = attrs.get("out_channels")
        kh, kw = _pair(attrs.get("kernel"), f"{prefix}.attrs.kernel")
        sh, sw = _pair(attrs.get("stride"), f"{prefix}.attrs.stride")
        ph, pw = _pair(attrs.get("padding", [0, 0]), f"{prefix}.attrs.padding", True)
        groups = attrs.get("groups", 1)
        _require(isinstance(out_channels, int) and out_channels > 0 and
                 isinstance(groups, int) and groups > 0 and channels % groups == 0 and
                 out_channels % groups == 0, f"{prefix} convolution attributes are invalid")
        if op == "depthwise_conv2d":
            _require(groups == channels == out_channels, f"{prefix} depthwise multiplier must be one")
        elif op == "pointwise_conv2d":
            _require((kh, kw, groups) == (1, 1, 1), f"{prefix} pointwise shape is invalid")
        else:
            _require(groups == 1, f"{prefix} standard convolution groups must be one")
        _param(parameters, params.get("weight"), "int8",
               [out_channels, channels // groups, kh, kw], f"{prefix}.parameters.weight")
        _param(parameters, params.get("bias"), "int32-le", [out_channels],
               f"{prefix}.parameters.bias")
        out_h = (height + 2 * ph - kh) // sh + 1
        out_w = (width + 2 * pw - kw) // sw + 1
        _require(out_h > 0 and out_w > 0, f"{prefix} kernel exceeds input")
        return [out_channels, out_h, out_w]
    if op == "linear":
        _require(unary and 1 <= len(inputs[0]) <= 3, f"{prefix} linear input rank is invalid")
        features = attrs.get("out_features")
        _require(isinstance(features, int) and features > 0, f"{prefix}.out_features is invalid")
        _param(parameters, params.get("weight"), "int8", [features, inputs[0][-1]],
               f"{prefix}.parameters.weight")
        _param(parameters, params.get("bias"), "int32-le", [features],
               f"{prefix}.parameters.bias")
        return inputs[0][:-1] + [features]
    if op in {"layer_norm", "layer_norm_affine"}:
        _require(unary and attrs.get("elements") == inputs[0][-1] and
                 attrs.get("output_scale") == 16, f"{prefix} LayerNorm attributes are invalid")
        if op == "layer_norm_affine":
            _param(parameters, params.get("gamma"), "int8", [inputs[0][-1]],
                   f"{prefix}.parameters.gamma")
            _param(parameters, params.get("beta"), "int8", [inputs[0][-1]],
                   f"{prefix}.parameters.beta")
        return inputs[0]
    if op in ACTIVATIONS:
        _require(unary and attrs.get("parameter", 0) == _activation_parameter(op),
                 f"{prefix} activation attributes are invalid")
        return inputs[0]
    if op in {"max_pool2d", "avg_pool2d"}:
        _require(unary and len(inputs[0]) == 3 and
                 _pair(attrs.get("kernel"), f"{prefix}.attrs.kernel") == (2, 2) and
                 _pair(attrs.get("stride"), f"{prefix}.attrs.stride") == (2, 2) and
                 inputs[0][1] % 2 == 0 and inputs[0][2] % 2 == 0,
                 f"{prefix} pooling attributes are invalid")
        return [inputs[0][0], inputs[0][1] // 2, inputs[0][2] // 2]
    if op == "global_avg_pool2d":
        _require(unary and len(inputs[0]) == 3, f"{prefix} GAP requires CHW input")
        return [inputs[0][0], 1, 1]
    if op == "flatten":
        _require(unary, f"{prefix} flatten requires one input")
        return [_elements(inputs[0])]
    if op == "reshape":
        _require(unary, f"{prefix} reshape requires one input")
        shape = _shape(attrs.get("shape"), f"{prefix}.attrs.shape", {1, 2, 3, 4})
        _require(_elements(shape) == _elements(inputs[0]), f"{prefix} reshape changes element count")
        return shape
    if op == "permute":
        _require(unary, f"{prefix} permute requires one input")
        order = attrs.get("order")
        _require(isinstance(order, list) and sorted(order) == list(range(len(inputs[0]))),
                 f"{prefix}.attrs.order is not a permutation")
        return [inputs[0][axis] for axis in order]
    if op == "tensor_add":
        _require(len(inputs) == 2 and inputs[0] == inputs[1],
                 f"{prefix} tensor_add requires equal shapes")
        return inputs[0]
    if op == "parameter_add":
        _require(unary, f"{prefix} parameter_add requires one activation input")
        _param(parameters, params.get("value"), "int8", inputs[0],
               f"{prefix}.parameters.value")
        return inputs[0]
    if op == "matmul":
        _require(len(inputs) == 2 and len(inputs[0]) in {2, 3} and len(inputs[1]) == len(inputs[0]),
                 f"{prefix} matmul requires two rank-2/3 tensors")
        ta, tb = bool(attrs.get("transpose_a", False)), bool(attrs.get("transpose_b", False))
        a, b = inputs
        am, ak = (a[-1], a[-2]) if ta else (a[-2], a[-1])
        bk, bn = (b[-1], b[-2]) if tb else (b[-2], b[-1])
        _require(ak == bk and (len(a) == 2 or a[0] == b[0]), f"{prefix} matmul dimensions mismatch")
        return ([a[0]] if len(a) == 3 else []) + [am, bn]
    if op == "requantize":
        _require(unary, f"{prefix} requantize requires one input")
        _validate_requantize(attrs, parameters, f"{prefix}.attrs")
        return inputs[0]
    if op == "softmax":
        _require(unary and attrs.get("axis", -1) in {-1, len(inputs[0]) - 1},
                 f"{prefix} supports softmax on the last axis only")
        return inputs[0]
    if op == "reduce_mean":
        _require(unary, f"{prefix} reduce_mean requires one input")
        axis = attrs.get("axis")
        _require(isinstance(axis, int) and 0 <= axis < len(inputs[0]),
                 f"{prefix}.attrs.axis is invalid")
        result = inputs[0][:axis] + inputs[0][axis + 1:]
        return result or [1]
    if op == "concat":
        _require(len(inputs) == 2 and len(inputs[0]) == len(inputs[1]),
                 f"{prefix} concat requires equal ranks")
        axis = attrs.get("axis")
        _require(isinstance(axis, int) and 0 <= axis < len(inputs[0]) and
                 all(inputs[0][i] == inputs[1][i] for i in range(len(inputs[0])) if i != axis),
                 f"{prefix} concat dimensions mismatch")
        result = list(inputs[0]); result[axis] += inputs[1][axis]
        return result
    raise ConfigError(f"{prefix} has unsupported op {op!r}")


def _validate_requantize(value, parameters: dict[int, dict], field: str) -> None:
    _require(isinstance(value, dict), f"{field} must be an object")
    modes = sum(key in value for key in ("shift", "multiplier", "divisor"))
    _require(modes == 1, f"{field} requires exactly one scaling mode")
    if "shift" in value:
        _param(parameters, value["shift"], "uint8", [1], f"{field}.shift")
    elif "multiplier" in value:
        _require(isinstance(value["multiplier"], int) and 0 < value["multiplier"] <= 32767 and
                 isinstance(value.get("right_shift"), int) and 0 <= value["right_shift"] <= 63,
                 f"{field} multiplier/right_shift is invalid")
    else:
        _require(isinstance(value["divisor"], int) and value["divisor"] > 0,
                 f"{field}.divisor must be positive")
    _require(value.get("round") == "nearest_away", f"{field}.round must be nearest_away")


def _validate_v2(config: dict) -> dict:
    input_spec = config.get("input")
    _require(isinstance(input_spec, dict) and input_spec.get("tensor") == "input" and
             input_spec.get("batch") == 1 and input_spec.get("dtype") == "int8" and
             input_spec.get("layout") == "CHW" and input_spec.get("frac_bits") == 7,
             "schema v2 input must be tensor 'input', batch-one int8 Q7 CHW")
    input_shape = _shape(input_spec.get("shape"), "input.shape", {3})
    parameters = _parameter_map(config)
    nodes = config.get("nodes")
    _require(isinstance(nodes, list) and nodes, "nodes must be a non-empty list")
    tensors: dict[str, dict] = {
        "input": {"shape": input_shape, "dtype": "int8", "frac_bits": 7, "producer": -1}
    }
    node_names: set[str] = set()
    for index, node in enumerate(nodes):
        prefix = f"nodes[{index}]"
        _require(isinstance(node, dict), f"{prefix} must be an object")
        name, inputs, output = node.get("name"), node.get("inputs"), node.get("output")
        _require(isinstance(name, str) and name and name not in node_names,
                 f"{prefix}.name must be unique")
        _require(isinstance(inputs, list) and inputs and all(isinstance(item, str) for item in inputs),
                 f"{prefix}.inputs must be tensor names")
        _require(all(item in tensors for item in inputs), f"{prefix} references undefined/future tensor")
        _require(isinstance(output, str) and output and output not in tensors,
                 f"{prefix}.output must be a new tensor")
        computed = _v2_output_shape(node, [tensors[item]["shape"] for item in inputs],
                                    parameters, prefix)
        _require(_shape(node.get("output_shape"), f"{prefix}.output_shape") == computed,
                 f"{prefix}.output_shape should be {computed}")
        dtype = node.get("output_dtype", "int8")
        _require(dtype in {"int8", "int32"}, f"{prefix}.output_dtype is invalid")
        frac = node.get("output_frac_bits")
        if dtype == "int8":
            _require(isinstance(frac, int) and 0 <= frac <= 7,
                     f"{prefix}.output_frac_bits must be 0..7")
        else:
            _require(frac is None, f"{prefix} int32 output must not declare frac bits")
        requantize = node.get("requantize")
        if requantize is not None:
            _require(dtype == "int8", f"{prefix} requantize requires int8 output")
            _validate_requantize(requantize, parameters, f"{prefix}.requantize")
        tensors[output] = {"shape": computed, "dtype": dtype, "frac_bits": frac,
                           "producer": index}
        node_names.add(name)
    output = config.get("output")
    _require(isinstance(output, dict) and output.get("tensor") in tensors,
             "output.tensor must reference a produced tensor")
    value = tensors[output["tensor"]]
    _require(value["dtype"] == "int32" and output.get("dtype") == "int32" and
             output.get("shape") == value["shape"] and len(value["shape"]) == 1 and
             output.get("classes") == value["shape"][0] and value["shape"][0] <= 65535,
             "output must be a one-dimensional int32 logits tensor")
    _require(isinstance(config.get("parameters"), dict) and
             config["parameters"].get("manifest") == "params/manifest.json" and
             config["parameters"].get("file") == "params/parameters.bin",
             "schema v2 parameters must use params/manifest.json and params/parameters.bin")
    return config


def validate_network(config: dict) -> dict:
    _require(isinstance(config.get("name"), str) and config["name"], "name is required")
    version = config.get("schema_version")
    _require(version in {1, 2}, "schema_version must be 1 or 2")
    return _validate_v1(config) if version == 1 else _validate_v2(config)


def network_sha(config: dict) -> str:
    return sha256_bytes(canonical_bytes(validate_network(config)))


def parameter_tensors(config: dict) -> list[dict]:
    """Return logical parameter tensors for either schema version."""
    config = validate_network(config)
    if config["schema_version"] == 2:
        return list(config["parameter_tensors"])
    result = []
    next_id = 0
    for layer in config["layers"]:
        for role in ("weight", "bias"):
            binding = layer.get("parameters", {}).get(role)
            if binding is None:
                continue
            result.append({"id": next_id, "name": f"{layer['name']}.{role}",
                           "dtype": binding["dtype"], "shape": [binding["count"]],
                           "count": binding["count"], "legacy": binding})
            next_id += 1
        requantize = layer.get("requantize")
        if requantize is not None:
            result.append({"id": next_id, "name": f"{layer['name']}.shift",
                           "dtype": "uint8", "shape": [1], "count": 1,
                           "legacy": {"file": "shifts.bin", "offset": requantize["offset"],
                                      "count": 1, "dtype": "uint8"}})
            next_id += 1
    return result


def parameter_counts(config: dict) -> dict[str, int]:
    tensors = parameter_tensors(config)
    return {
        "tensors": len(tensors),
        "int8": sum(item["count"] for item in tensors if item["dtype"] in {"int8", "uint8"}),
        "int32": sum(item["count"] for item in tensors if item["dtype"] == "int32-le"),
    }


def _safe_relative(path: str, field: str) -> Path:
    value = Path(path)
    _require(not value.is_absolute() and ".." not in value.parts, f"{field} must be a safe relative path")
    return value


def _validate_v2_artifact(config: dict, root: Path, manifest: dict, digest: str) -> None:
    _require(manifest.get("artifact_schema") == 2, "manifest artifact_schema must be 2")
    _require(manifest.get("network_sha256") == digest,
             "parameter manifest was exported for a different network configuration")
    blob = root / "parameters.bin"
    try:
        contents = blob.read_bytes()
    except FileNotFoundError as error:
        raise ConfigError(f"missing trained parameter file: {blob}") from error
    expected_sha = manifest.get("sha256", {}).get("parameters.bin")
    _require(isinstance(expected_sha, str) and sha256_bytes(contents) == expected_sha,
             f"SHA256 mismatch for {blob}")
    entries = manifest.get("tensors")
    expected = config["parameter_tensors"]
    _require(isinstance(entries, list) and len(entries) == len(expected),
             "manifest tensor table length mismatch")
    end = 0
    for index, (entry, spec) in enumerate(zip(entries, expected)):
        prefix = f"manifest.tensors[{index}]"
        for key in ("id", "name", "dtype", "shape", "count"):
            _require(entry.get(key) == spec.get(key), f"{prefix}.{key} does not match network")
        offset = entry.get("offset_bytes")
        _require(isinstance(offset, int) and offset >= end and offset % 4 == 0,
                 f"{prefix}.offset_bytes must be aligned and non-overlapping")
        _require(all(byte == 0 for byte in contents[end:offset]), f"{prefix} padding must be zero")
        end = offset + entry["count"] * PARAM_DTYPES[entry["dtype"]]
        _require(end <= len(contents), f"{prefix} exceeds parameters.bin")
    _require(all(byte == 0 for byte in contents[end:]), "trailing parameter padding must be zero")


def _validate_v1_artifact(config: dict, root: Path, manifest: dict, digest: str) -> None:
    _require(manifest.get("network_sha256") == digest,
             "parameter manifest was exported for a different network configuration")
    files = manifest.get("sha256")
    _require(isinstance(files, dict) and files, "manifest.sha256 must list parameter files")
    for name, expected in files.items():
        path = root / _safe_relative(name, f"manifest.sha256[{name!r}]")
        try:
            contents = path.read_bytes()
        except FileNotFoundError as error:
            raise ConfigError(f"missing trained parameter file: {path}") from error
        _require(sha256_bytes(contents) == expected, f"SHA256 mismatch for {path}")


def validate_artifacts(network_path: Path, parameter_root: Path | None = None) -> tuple[dict, dict, str]:
    config = validate_network(load_json(network_path))
    digest = network_sha(config)
    manifest_rel = _safe_relative(config["parameters"]["manifest"], "parameters.manifest")
    root = parameter_root if parameter_root is not None else network_path.parent / manifest_rel.parent
    manifest_path = root / manifest_rel.name
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"missing parameter manifest: {manifest_path}") from error
    except json.JSONDecodeError as error:
        raise ConfigError(f"invalid parameter manifest {manifest_path}: {error}") from error
    if config["schema_version"] == 2:
        _validate_v2_artifact(config, root, manifest, digest)
    else:
        _validate_v1_artifact(config, root, manifest, digest)
    return config, manifest, digest


def main() -> int:
    import argparse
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
    print(digest if args.print_sha else f"OpenAccel network configuration: PASS ({digest[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
