#!/usr/bin/env python3
"""Validate OpenAccel schema-v2 network configurations and artifacts."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

from json_schema import JsonSchemaError, validate_json_schema
from opcodes import ALL_OPERATIONS, OPCODE_FAMILIES

SCHEMA_VERSION = 2
SCHEMA_PATH = Path(__file__).with_name("schema") / "network-v2.schema.json"
ACTIVATIONS = OPCODE_FAMILIES["activation"]
CONVOLUTIONS = OPCODE_FAMILIES["convolution"]
POOLS = OPCODE_FAMILIES["pooling"]
OPS = ALL_OPERATIONS
PARAM_DTYPES = {
    "int4": 0,
    "int8": 1,
    "sparse2of4-int8": 0,
    "uint8": 1,
    "int32-le": 4,
}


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
    _require(
        isinstance(value, list)
        and value
        and all(isinstance(item, int) and item > 0 for item in value),
        f"{field} must be a non-empty list of positive integers",
    )
    if ranks is not None:
        _require(len(value) in ranks, f"{field} rank must be one of {sorted(ranks)}")
    return value


def _elements(shape: list[int]) -> int:
    return math.prod(shape)


def _broadcast_shape(lhs: list[int], rhs: list[int], field: str) -> list[int]:
    """Return the NumPy trailing-axis broadcast shape or reject the pair."""
    rank = max(len(lhs), len(rhs))
    padded_lhs = [1] * (rank - len(lhs)) + lhs
    padded_rhs = [1] * (rank - len(rhs)) + rhs
    result = []
    for axis, (lhs_dimension, rhs_dimension) in enumerate(zip(padded_lhs, padded_rhs)):
        _require(
            lhs_dimension == rhs_dimension or lhs_dimension == 1 or rhs_dimension == 1,
            f"{field} cannot broadcast axis {axis}: {lhs_dimension} versus {rhs_dimension}",
        )
        result.append(max(lhs_dimension, rhs_dimension))
    return result


def _pair(value, field: str, allow_zero: bool = False) -> tuple[int, int]:
    valid = (
        (lambda item: isinstance(item, int) and item >= 0)
        if allow_zero
        else (lambda item: isinstance(item, int) and item > 0)
    )
    _require(
        isinstance(value, list) and len(value) == 2 and all(valid(item) for item in value),
        f"{field} must contain two integers",
    )
    return value[0], value[1]


def _activation_parameter(op: str) -> int:
    return {
        "identity": 0,
        "relu": 0,
        "relu6": 96,
        "leaky_relu": 13,
        "hard_swish": 48,
        "gelu_approx": 0,
        "sigmoid": 0,
        "tanh": 0,
        "silu": 0,
    }[op]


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
        _require(
            isinstance(name, str) and name and name not in names, f"{prefix}.name must be unique"
        )
        _require(dtype in PARAM_DTYPES, f"{prefix}.dtype is unsupported")
        shape = _shape(value.get("shape"), f"{prefix}.shape", {1, 2, 3, 4})
        _require(value.get("count") == _elements(shape), f"{prefix}.count must match shape")
        result[ident] = value
        names.add(name)
    return result


def _param(parameters: dict[int, dict], ident, dtype: str, shape: list[int], field: str) -> int:
    _require(isinstance(ident, int) and ident in parameters, f"{field} has invalid parameter ID")
    value = parameters[ident]
    _require(
        value["dtype"] == dtype and value["shape"] == shape,
        f"{field} expects {dtype} {shape}, got {value['dtype']} {value['shape']}",
    )
    return ident


def _weight_param(parameters: dict[int, dict], ident, shape: list[int], field: str) -> int:
    """Validate a signed dense weight tensor supported by network MAC paths."""
    _require(isinstance(ident, int) and ident in parameters, f"{field} has invalid parameter ID")
    value = parameters[ident]
    _require(
        value["dtype"] in {"int4", "int8", "sparse2of4-int8"} and value["shape"] == shape,
        f"{field} expects int4/int8/sparse2of4-int8 {shape}, "
        f"got {value['dtype']} {value['shape']}",
    )
    if value["dtype"] == "sparse2of4-int8":
        _require(
            math.prod(shape[1:]) % 4 == 0,
            f"{field} sparse2of4 reduction dimension must be divisible by four",
        )
    return ident


def _v2_output_shape(
    node: dict, inputs: list[list[int]], parameters: dict[int, dict], prefix: str
) -> list[int]:
    op = node.get("op")
    attrs = node.get("attrs", {})
    params = node.get("parameters", {})
    _require(op in OPS, f"{prefix} uses unsupported op {op!r}")
    _require(
        isinstance(attrs, dict) and isinstance(params, dict),
        f"{prefix}.attrs and parameters must be objects",
    )
    unary = len(inputs) == 1
    if op in CONVOLUTIONS:
        _require(unary and len(inputs[0]) == 3, f"{prefix} convolution requires CHW input")
        channels, height, width = inputs[0]
        out_channels = attrs.get("out_channels")
        kh, kw = _pair(attrs.get("kernel"), f"{prefix}.attrs.kernel")
        sh, sw = _pair(attrs.get("stride"), f"{prefix}.attrs.stride")
        ph, pw = _pair(attrs.get("padding", [0, 0]), f"{prefix}.attrs.padding", True)
        dh, dw = _pair(attrs.get("dilation", [1, 1]), f"{prefix}.attrs.dilation")
        groups = attrs.get("groups", 1)
        _require(
            isinstance(out_channels, int)
            and out_channels > 0
            and isinstance(groups, int)
            and groups > 0
            and channels % groups == 0
            and out_channels % groups == 0,
            f"{prefix} convolution attributes are invalid",
        )
        if op == "depthwise_conv2d":
            _require(
                groups == channels == out_channels, f"{prefix} depthwise multiplier must be one"
            )
        elif op == "pointwise_conv2d":
            _require((kh, kw, groups) == (1, 1, 1), f"{prefix} pointwise shape is invalid")
        _weight_param(
            parameters,
            params.get("weight"),
            [out_channels, channels // groups, kh, kw],
            f"{prefix}.parameters.weight",
        )
        _param(
            parameters, params.get("bias"), "int32-le", [out_channels], f"{prefix}.parameters.bias"
        )
        effective_h, effective_w = dh * (kh - 1) + 1, dw * (kw - 1) + 1
        out_h = (height + 2 * ph - effective_h) // sh + 1
        out_w = (width + 2 * pw - effective_w) // sw + 1
        _require(out_h > 0 and out_w > 0, f"{prefix} kernel exceeds input")
        return [out_channels, out_h, out_w]
    if op == "linear":
        _require(unary and 1 <= len(inputs[0]) <= 3, f"{prefix} linear input rank is invalid")
        features = attrs.get("out_features")
        _require(isinstance(features, int) and features > 0, f"{prefix}.out_features is invalid")
        _weight_param(
            parameters,
            params.get("weight"),
            [features, inputs[0][-1]],
            f"{prefix}.parameters.weight",
        )
        _param(parameters, params.get("bias"), "int32-le", [features], f"{prefix}.parameters.bias")
        return inputs[0][:-1] + [features]
    if op in {"layer_norm", "layer_norm_affine", "rms_norm"}:
        _require(
            unary and attrs.get("elements") == inputs[0][-1] and attrs.get("output_scale") == 16,
            f"{prefix} normalization attributes are invalid",
        )
        if op == "layer_norm_affine":
            _param(
                parameters,
                params.get("gamma"),
                "int8",
                [inputs[0][-1]],
                f"{prefix}.parameters.gamma",
            )
            _param(
                parameters, params.get("beta"), "int8", [inputs[0][-1]], f"{prefix}.parameters.beta"
            )
        elif op == "rms_norm":
            _param(
                parameters,
                params.get("gamma"),
                "int8",
                [inputs[0][-1]],
                f"{prefix}.parameters.gamma",
            )
        return inputs[0]
    if op == "rope":
        _require(
            unary and inputs[0][-1] % 2 == 0 and attrs.get("coefficient_fraction_bits", 14) == 14,
            f"{prefix} RoPE requires an even last dimension and Q1.14 coefficients",
        )
        coefficient_shape = [inputs[0][-1] // 2]
        _param(
            parameters,
            params.get("cosine"),
            "int32-le",
            coefficient_shape,
            f"{prefix}.parameters.cosine",
        )
        _param(
            parameters,
            params.get("sine"),
            "int32-le",
            coefficient_shape,
            f"{prefix}.parameters.sine",
        )
        return inputs[0]
    if op == "embedding":
        vocabulary_size = attrs.get("vocab_size")
        embedding_dim = attrs.get("embedding_dim")
        _require(
            unary
            and 1 <= len(inputs[0]) <= 3
            and isinstance(vocabulary_size, int)
            and 1 <= vocabulary_size <= 256
            and isinstance(embedding_dim, int)
            and embedding_dim > 0,
            f"{prefix} embedding requires rank-1..3 token IDs, vocab_size 1..256, "
            "and a positive embedding_dim",
        )
        _param(
            parameters,
            params.get("weight"),
            "int8",
            [vocabulary_size, embedding_dim],
            f"{prefix}.parameters.weight",
        )
        return inputs[0] + [embedding_dim]
    if op == "gather":
        axis = attrs.get("axis")
        _require(
            len(inputs) == 2
            and 1 <= len(inputs[0]) <= 4
            and len(inputs[1]) == 1
            and isinstance(axis, int)
            and 0 <= axis < len(inputs[0]),
            f"{prefix} gather requires a rank-1 index tensor and a valid static axis",
        )
        result = list(inputs[0])
        result[axis] = inputs[1][0]
        return result
    if op in ACTIVATIONS:
        _require(
            unary and attrs.get("parameter", 0) == _activation_parameter(op),
            f"{prefix} activation attributes are invalid",
        )
        return inputs[0]
    if op in {"max_pool2d", "avg_pool2d"}:
        _require(unary and len(inputs[0]) == 3, f"{prefix} pooling requires CHW input")
        kh, kw = _pair(attrs.get("kernel"), f"{prefix}.attrs.kernel")
        sh, sw = _pair(attrs.get("stride"), f"{prefix}.attrs.stride")
        ph, pw = _pair(attrs.get("padding", [0, 0]), f"{prefix}.attrs.padding", True)
        out_h = (inputs[0][1] + 2 * ph - kh) // sh + 1
        out_w = (inputs[0][2] + 2 * pw - kw) // sw + 1
        _require(out_h > 0 and out_w > 0, f"{prefix} pooling kernel exceeds input")
        return [inputs[0][0], out_h, out_w]
    if op == "global_avg_pool2d":
        _require(unary and len(inputs[0]) == 3, f"{prefix} GAP requires CHW input")
        return [inputs[0][0], 1, 1]
    if op == "flatten":
        _require(unary, f"{prefix} flatten requires one input")
        return [_elements(inputs[0])]
    if op == "reshape":
        _require(unary, f"{prefix} reshape requires one input")
        shape = _shape(attrs.get("shape"), f"{prefix}.attrs.shape", {1, 2, 3, 4})
        _require(
            _elements(shape) == _elements(inputs[0]), f"{prefix} reshape changes element count"
        )
        return shape
    if op == "permute":
        _require(unary, f"{prefix} permute requires one input")
        order = attrs.get("order")
        _require(
            isinstance(order, list) and sorted(order) == list(range(len(inputs[0]))),
            f"{prefix}.attrs.order is not a permutation",
        )
        return [inputs[0][axis] for axis in order]
    if op in {"tensor_add", "tensor_mul", "tensor_max", "tensor_min"}:
        _require(len(inputs) == 2, f"{prefix} elementwise operation requires two inputs")
        output_shape = _broadcast_shape(inputs[0], inputs[1], prefix)
        if op == "tensor_mul":
            _require(node.get("requantize") is not None, f"{prefix} tensor_mul requires requantize")
        return output_shape
    if op == "parameter_add":
        _require(unary, f"{prefix} parameter_add requires one activation input")
        _param(parameters, params.get("value"), "int8", inputs[0], f"{prefix}.parameters.value")
        return inputs[0]
    if op == "matmul":
        _require(
            len(inputs) == 2 and len(inputs[0]) in {2, 3} and len(inputs[1]) == len(inputs[0]),
            f"{prefix} matmul requires two rank-2/3 tensors",
        )
        ta, tb = bool(attrs.get("transpose_a", False)), bool(attrs.get("transpose_b", False))
        a, b = inputs
        am, ak = (a[-1], a[-2]) if ta else (a[-2], a[-1])
        bk, bn = (b[-1], b[-2]) if tb else (b[-2], b[-1])
        _require(ak == bk and (len(a) == 2 or a[0] == b[0]), f"{prefix} matmul dimensions mismatch")
        return ([a[0]] if len(a) == 3 else []) + [am, bn]
    if op == "requantize":
        _require(unary, f"{prefix} requantize requires one input")
        _validate_requantize(attrs, parameters, inputs[0], f"{prefix}.attrs")
        return inputs[0]
    if op in {"softmax", "masked_softmax"}:
        expected_inputs = 2 if op == "masked_softmax" else 1
        _require(
            len(inputs) == expected_inputs
            and (op != "masked_softmax" or inputs[0] == inputs[1])
            and attrs.get("axis", -1) in {-1, len(inputs[0]) - 1},
            f"{prefix} supports {op} on the last axis with equal value/mask shapes",
        )
        return inputs[0]
    if op in {"reduce_mean", "reduce_sum", "reduce_max"}:
        _require(unary, f"{prefix} reduction requires one input")
        axis = attrs.get("axis")
        _require(
            isinstance(axis, int) and 0 <= axis < len(inputs[0]), f"{prefix}.attrs.axis is invalid"
        )
        result = inputs[0][:axis] + inputs[0][axis + 1 :]
        return result or [1]
    if op == "batch_norm2d":
        _require(unary and len(inputs[0]) == 3, f"{prefix} BatchNorm requires CHW input")
        channels = inputs[0][0]
        _param(
            parameters,
            params.get("multiplier"),
            "int32-le",
            [channels],
            f"{prefix}.parameters.multiplier",
        )
        _param(parameters, params.get("bias"), "int32-le", [channels], f"{prefix}.parameters.bias")
        _param(parameters, params.get("shift"), "uint8", [channels], f"{prefix}.parameters.shift")
        return inputs[0]
    if op == "pad2d":
        _require(unary and len(inputs[0]) == 3, f"{prefix} pad2d requires CHW input")
        padding = attrs.get("padding")
        _require(
            isinstance(padding, list)
            and len(padding) == 4
            and all(isinstance(v, int) and v >= 0 for v in padding),
            f"{prefix}.attrs.padding is invalid",
        )
        _require(
            isinstance(attrs.get("value", 0), int) and -128 <= attrs.get("value", 0) <= 127,
            f"{prefix}.attrs.value is invalid",
        )
        top, bottom, left, right = padding
        return [inputs[0][0], inputs[0][1] + top + bottom, inputs[0][2] + left + right]
    if op == "slice":
        _require(unary, f"{prefix} slice requires one input")
        starts, ends, steps = attrs.get("starts"), attrs.get("ends"), attrs.get("steps")
        rank = len(inputs[0])
        _require(
            all(isinstance(v, list) and len(v) == rank for v in (starts, ends, steps)),
            f"{prefix} slice vectors must match rank",
        )
        result = []
        for axis, size in enumerate(inputs[0]):
            _require(
                0 <= starts[axis] < ends[axis] <= size
                and isinstance(steps[axis], int)
                and steps[axis] > 0,
                f"{prefix} slice axis {axis} is invalid",
            )
            result.append((ends[axis] - starts[axis] + steps[axis] - 1) // steps[axis])
        return result
    if op == "resize_nearest2d":
        _require(unary and len(inputs[0]) == 3, f"{prefix} resize requires CHW input")
        scales = attrs.get("scale")
        _require(
            isinstance(scales, list)
            and len(scales) == 2
            and all(isinstance(v, int) and v > 0 for v in scales),
            f"{prefix}.attrs.scale is invalid",
        )
        return [inputs[0][0], inputs[0][1] * scales[0], inputs[0][2] * scales[1]]
    if op == "concat":
        _require(
            len(inputs) == 2 and len(inputs[0]) == len(inputs[1]),
            f"{prefix} concat requires equal ranks",
        )
        axis = attrs.get("axis")
        _require(
            isinstance(axis, int)
            and 0 <= axis < len(inputs[0])
            and all(inputs[0][i] == inputs[1][i] for i in range(len(inputs[0])) if i != axis),
            f"{prefix} concat dimensions mismatch",
        )
        result = list(inputs[0])
        result[axis] += inputs[1][axis]
        return result
    raise ConfigError(f"{prefix} has unsupported op {op!r}")


def _validate_requantize(
    value, parameters: dict[int, dict], output_shape: list[int], field: str
) -> None:
    _require(isinstance(value, dict), f"{field} must be an object")
    channel_fields = ("multipliers", "shifts")
    channel_mode = any(key in value for key in channel_fields)
    modes = sum(key in value for key in ("shift", "multiplier", "divisor")) + channel_mode
    _require(modes == 1, f"{field} requires exactly one scaling mode")
    if channel_mode:
        _require(
            all(key in value for key in channel_fields),
            f"{field} per-channel mode requires multipliers and shifts",
        )
        axis = value.get("axis")
        _require(
            isinstance(axis, int) and 0 <= axis < len(output_shape),
            f"{field}.axis is invalid for output shape {output_shape}",
        )
        channels = output_shape[axis]
        _param(parameters, value["multipliers"], "int32-le", [channels], f"{field}.multipliers")
        _param(parameters, value["shifts"], "uint8", [channels], f"{field}.shifts")
    elif "shift" in value:
        _param(parameters, value["shift"], "uint8", [1], f"{field}.shift")
    elif "multiplier" in value:
        _require(
            isinstance(value["multiplier"], int)
            and 0 < value["multiplier"] <= 32767
            and isinstance(value.get("right_shift"), int)
            and 0 <= value["right_shift"] <= 63,
            f"{field} multiplier/right_shift is invalid",
        )
    else:
        _require(
            isinstance(value["divisor"], int) and value["divisor"] > 0,
            f"{field}.divisor must be positive",
        )
    _require(value.get("round") == "nearest_away", f"{field}.round must be nearest_away")


def _lower_split_nodes(config: dict) -> dict:
    """Lower schema-level multi-output Split nodes to canonical Slice nodes.

    The public schema can express one producer with multiple tensor outputs,
    while the stable execution IR intentionally keeps one output per node. A
    static split is exactly a set of disjoint row-major slices, so this lowering
    preserves semantics without adding a multi-write transaction to every
    backend scheduler.
    """
    result = copy.deepcopy(config)
    input_spec = result.get("input", {})
    tensors: dict[str, dict] = {
        "input": {
            "shape": input_spec.get("shape"),
            "dtype": input_spec.get("dtype"),
            "frac_bits": input_spec.get("frac_bits"),
        }
    }
    lowered = []
    for index, node in enumerate(result.get("nodes", [])):
        if not isinstance(node, dict) or node.get("op") != "split":
            if isinstance(node, dict):
                prefix = f"nodes[{index}] ({node.get('name')})"
                _require(
                    "outputs" not in node and "output_shapes" not in node,
                    f"{prefix} only split may declare multiple outputs",
                )
                _require(
                    isinstance(node.get("output"), str) and "output_shape" in node,
                    f"{prefix} requires output and output_shape",
                )
                tensors[node["output"]] = {
                    "shape": node["output_shape"],
                    "dtype": node.get("output_dtype"),
                    "frac_bits": node.get("output_frac_bits"),
                }
            lowered.append(node)
            continue

        name = node.get("name")
        prefix = f"nodes[{index}] ({name})"
        inputs = node.get("inputs")
        _require(
            isinstance(inputs, list) and len(inputs) == 1 and inputs[0] in tensors,
            f"{prefix} split requires one previously produced input",
        )
        _require(
            "output" not in node and "output_shape" not in node,
            f"{prefix} split uses outputs and output_shapes",
        )
        outputs = node.get("outputs")
        output_shapes = node.get("output_shapes")
        attrs = node.get("attrs")
        _require(
            isinstance(outputs, list)
            and 2 <= len(outputs) <= 4
            and all(isinstance(output, str) and output for output in outputs)
            and len(set(outputs)) == len(outputs),
            f"{prefix}.outputs must contain two to four unique tensor names",
        )
        _require(
            isinstance(output_shapes, list) and len(output_shapes) == len(outputs),
            f"{prefix}.output_shapes must match outputs",
        )
        _require(
            isinstance(attrs, dict) and set(attrs) == {"axis", "split_sizes"},
            f"{prefix}.attrs must contain only axis and split_sizes",
        )
        source = tensors[inputs[0]]
        source_shape = _shape(source["shape"], f"{prefix} input shape", {1, 2, 3, 4})
        axis = attrs["axis"]
        split_sizes = attrs["split_sizes"]
        _require(
            isinstance(axis, int) and 0 <= axis < len(source_shape),
            f"{prefix}.attrs.axis is invalid",
        )
        _require(
            isinstance(split_sizes, list)
            and len(split_sizes) == len(outputs)
            and all(isinstance(size, int) and size > 0 for size in split_sizes)
            and sum(split_sizes) == source_shape[axis],
            f"{prefix}.attrs.split_sizes must be positive and sum to axis {axis}",
        )
        _require(
            node.get("parameters") == {} and node.get("requantize") is None,
            f"{prefix} split cannot bind parameters or requantize",
        )
        _require(
            node.get("output_dtype") == source["dtype"]
            and node.get("output_frac_bits") == source["frac_bits"],
            f"{prefix} split must preserve input dtype and fractional bits",
        )

        start = 0
        for part, (output, size, declared_shape) in enumerate(
            zip(outputs, split_sizes, output_shapes)
        ):
            expected_shape = list(source_shape)
            expected_shape[axis] = size
            _require(
                output not in tensors,
                f"{prefix}.outputs[{part}] must be a new tensor",
            )
            _require(
                declared_shape == expected_shape,
                f"{prefix}.output_shapes[{part}] expected {expected_shape}, got {declared_shape}",
            )
            starts = [0] * len(source_shape)
            ends = list(source_shape)
            steps = [1] * len(source_shape)
            starts[axis] = start
            ends[axis] = start + size
            lowered.append(
                {
                    "name": f"{name}__part{part}",
                    "op": "slice",
                    "inputs": list(inputs),
                    "output": output,
                    "output_shape": expected_shape,
                    "output_dtype": node["output_dtype"],
                    **(
                        {"output_frac_bits": node["output_frac_bits"]}
                        if node["output_dtype"] == "int8"
                        else {}
                    ),
                    "attrs": {"starts": starts, "ends": ends, "steps": steps},
                    "parameters": {},
                }
            )
            tensors[output] = {
                "shape": expected_shape,
                "dtype": node["output_dtype"],
                "frac_bits": node.get("output_frac_bits"),
            }
            start += size
    result["nodes"] = lowered
    return result


def _validate_v2(config: dict) -> dict:
    input_spec = config.get("input")
    _require(
        isinstance(input_spec, dict)
        and input_spec.get("tensor") == "input"
        and input_spec.get("batch") == 1
        and input_spec.get("dtype") == "int8"
        and input_spec.get("layout") == "CHW"
        and input_spec.get("frac_bits") == 7,
        "schema v2 input must be tensor 'input', batch-one int8 Q7 CHW",
    )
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
        _require(
            isinstance(name, str) and name and name not in node_names,
            f"{prefix}.name must be unique",
        )
        node_context = f"{prefix} ({name})"
        _require(
            isinstance(inputs, list) and inputs and all(isinstance(item, str) for item in inputs),
            f"{node_context}.inputs must be tensor names",
        )
        missing_inputs = [item for item in inputs if item not in tensors]
        _require(
            not missing_inputs,
            f"{node_context} references undefined/future tensor(s) {missing_inputs}",
        )
        _require(
            isinstance(output, str) and output and output not in tensors,
            f"{node_context}.output must be a new tensor",
        )
        if node.get("op") == "gather":
            _require(
                len(inputs) == 2 and tensors[inputs[1]]["dtype"] == "int8",
                f"{node_context} gather index tensor must be int8",
            )
        computed = _v2_output_shape(
            node, [tensors[item]["shape"] for item in inputs], parameters, node_context
        )
        declared_shape = _shape(node.get("output_shape"), f"{node_context}.output_shape")
        _require(
            declared_shape == computed,
            f"{node_context}.output_shape expected {computed}, got {declared_shape}",
        )
        dtype = node.get("output_dtype", "int8")
        _require(dtype in {"int8", "int32"}, f"{prefix}.output_dtype is invalid")
        frac = node.get("output_frac_bits")
        if dtype == "int8":
            _require(
                isinstance(frac, int) and 0 <= frac <= 7, f"{prefix}.output_frac_bits must be 0..7"
            )
        else:
            _require(frac is None, f"{prefix} int32 output must not declare frac bits")
        requantize = node.get("requantize")
        if requantize is None and node.get("op") == "requantize":
            requantize = node.get("attrs")
        if requantize is not None:
            _require(dtype == "int8", f"{prefix} requantize requires int8 output")
            _validate_requantize(requantize, parameters, computed, f"{prefix}.requantize")
            if "multipliers" in requantize:
                _require(
                    node.get("op") in CONVOLUTIONS | {"linear", "matmul", "requantize"},
                    f"{prefix} per-channel requantize is supported on convolution, linear, "
                    "matmul, or requantize nodes",
                )
        tensors[output] = {"shape": computed, "dtype": dtype, "frac_bits": frac, "producer": index}
        node_names.add(name)
    output = config.get("output")
    _require(
        isinstance(output, dict) and output.get("tensor") in tensors,
        "output.tensor must reference a produced tensor",
    )
    value = tensors[output["tensor"]]
    _require(
        value["dtype"] == "int32"
        and output.get("dtype") == "int32"
        and output.get("shape") == value["shape"]
        and len(value["shape"]) == 1
        and output.get("classes") == value["shape"][0]
        and value["shape"][0] <= 65535,
        "output must be a one-dimensional int32 logits tensor",
    )
    _require(
        isinstance(config.get("parameters"), dict)
        and config["parameters"].get("manifest") == "params/manifest.json"
        and config["parameters"].get("file") == "params/parameters.bin",
        "schema v2 parameters must use params/manifest.json and params/parameters.bin",
    )
    return config


def validate_network(config: dict) -> dict:
    try:
        validate_json_schema(config, SCHEMA_PATH)
    except JsonSchemaError as error:
        raise ConfigError(f"schema validation failed: {error}") from error
    _require(isinstance(config.get("name"), str) and config["name"], "name is required")
    _require(
        config.get("schema_version") == SCHEMA_VERSION, f"schema_version must be {SCHEMA_VERSION}"
    )
    return _validate_v2(_lower_split_nodes(config))


def network_sha(config: dict) -> str:
    return sha256_bytes(canonical_bytes(validate_network(config)))


def parameter_tensors(config: dict) -> list[dict]:
    """Return the schema-v2 logical parameter tensor table."""
    return list(validate_network(config)["parameter_tensors"])


def parameter_counts(config: dict) -> dict[str, int]:
    tensors = parameter_tensors(config)
    return {
        "tensors": len(tensors),
        "int4": sum(item["count"] for item in tensors if item["dtype"] == "int4"),
        "sparse2of4": sum(
            item["count"] for item in tensors if item["dtype"] == "sparse2of4-int8"
        ),
        "int8": sum(item["count"] for item in tensors if item["dtype"] in {"int8", "uint8"}),
        "int32": sum(item["count"] for item in tensors if item["dtype"] == "int32-le"),
    }


def parameter_payload_bytes(specification: dict) -> int:
    """Return canonical on-disk bytes for one logical parameter tensor.

    Signed int4 tensors pack consecutive logical elements low-nibble first.
    An odd final element uses the low nibble and requires a zero high nibble.
    The runtime expands each nibble before presenting it on ``param_data``.
    """
    if specification["dtype"] == "int4":
        return (specification["count"] + 1) // 2
    if specification["dtype"] == "sparse2of4-int8":
        return specification["count"] // 4 * 3
    return specification["count"] * PARAM_DTYPES[specification["dtype"]]


def _safe_relative(path: str, field: str) -> Path:
    value = Path(path)
    _require(
        not value.is_absolute() and ".." not in value.parts, f"{field} must be a safe relative path"
    )
    return value


def _validate_v2_artifact(config: dict, root: Path, manifest: dict, digest: str) -> None:
    _require(manifest.get("artifact_schema") == 2, "manifest artifact_schema must be 2")
    _require(
        manifest.get("network_sha256") == digest,
        "parameter manifest was exported for a different network configuration",
    )
    blob = root / "parameters.bin"
    try:
        contents = blob.read_bytes()
    except FileNotFoundError as error:
        raise ConfigError(f"missing trained parameter file: {blob}") from error
    expected_sha = manifest.get("sha256", {}).get("parameters.bin")
    _require(
        isinstance(expected_sha, str) and sha256_bytes(contents) == expected_sha,
        f"SHA256 mismatch for {blob}",
    )
    entries = manifest.get("tensors")
    expected = config["parameter_tensors"]
    _require(
        isinstance(entries, list) and len(entries) == len(expected),
        "manifest tensor table length mismatch",
    )
    end = 0
    for index, (entry, spec) in enumerate(zip(entries, expected)):
        prefix = f"manifest.tensors[{index}]"
        for key in ("id", "name", "dtype", "shape", "count"):
            _require(entry.get(key) == spec.get(key), f"{prefix}.{key} does not match network")
        offset = entry.get("offset_bytes")
        _require(
            isinstance(offset, int) and offset >= end and offset % 4 == 0,
            f"{prefix}.offset_bytes must be aligned and non-overlapping",
        )
        _require(all(byte == 0 for byte in contents[end:offset]), f"{prefix} padding must be zero")
        payload_bytes = parameter_payload_bytes(entry)
        _require(
            entry.get("byte_size") == payload_bytes,
            f"{prefix}.byte_size does not match encoded tensor size",
        )
        end = offset + payload_bytes
        _require(end <= len(contents), f"{prefix} exceeds parameters.bin")
        if entry["dtype"] == "int4" and entry["count"] % 2:
            _require(
                contents[end - 1] & 0xF0 == 0,
                f"{prefix} odd int4 tensor must zero its unused high nibble",
            )
        if entry["dtype"] == "sparse2of4-int8":
            _require(entry["count"] % 4 == 0, f"{prefix} sparse2of4 count must divide by four")
            for group in range(entry["count"] // 4):
                value0, value1, pattern = contents[offset + group * 3 : offset + group * 3 + 3]
                _require(pattern < 6, f"{prefix} has invalid sparse2of4 pattern {pattern}")
                _require(
                    value0 != 0 and value1 != 0,
                    f"{prefix} sparse2of4 stored values must both be non-zero",
                )
    _require(all(byte == 0 for byte in contents[end:]), "trailing parameter padding must be zero")


def validate_artifacts(
    network_path: Path, parameter_root: Path | None = None
) -> tuple[dict, dict, str]:
    config = validate_network(load_json(network_path))
    digest = network_sha(config)
    manifest_rel = _safe_relative(config["parameters"]["manifest"], "parameters.manifest")
    root = (
        parameter_root if parameter_root is not None else network_path.parent / manifest_rel.parent
    )
    manifest_path = root / manifest_rel.name
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"missing parameter manifest: {manifest_path}") from error
    except json.JSONDecodeError as error:
        raise ConfigError(f"invalid parameter manifest {manifest_path}: {error}") from error
    _validate_v2_artifact(config, root, manifest, digest)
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
