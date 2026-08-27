#!/usr/bin/env python3
"""Export supported PyTorch graphs as deterministic OpenAccel schema-v2 JSON."""

from __future__ import annotations

import argparse
import inspect
import math
import operator
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sw" / "runtime"))
from config import canonical_bytes, validate_network  # noqa: E402


def pair(value) -> list[int]:
    return [value, value] if isinstance(value, int) else [int(value[0]), int(value[1])]


def product(shape) -> int:
    return math.prod(int(item) for item in shape)


def activation_shape(node) -> list[int]:
    meta = node.meta.get("tensor_meta")
    if meta is None:
        raise ValueError(f"FX node {node.name!r} has no tensor shape")
    shape = list(meta.shape)
    if not shape or shape[0] != 1:
        raise ValueError(f"FX node {node.name!r} must have static batch=1")
    result = [int(item) for item in shape[1:]]
    return result or [1]


def raw_shape(node) -> list[int]:
    meta = node.meta.get("tensor_meta")
    if meta is None:
        raise ValueError(f"FX node {node.name!r} has no tensor shape")
    return [int(item) for item in meta.shape]


def scale_multiplier(value: float) -> tuple[int, int]:
    """Return the most precise positive signed-16 multiplier/right shift."""
    if not 0.0 < value < 1.0:
        raise ValueError(f"requantization scale {value} must be in (0,1)")
    for shift in range(30, 0, -1):
        multiplier = int(math.floor(value * (1 << shift) + 0.5))
        if 0 < multiplier <= 32767:
            return multiplier, shift
    raise ValueError(f"cannot encode requantization scale {value}")


def transpose_order(node, first: int, second: int) -> list[int]:
    full_rank = len(raw_shape(node.args[0]))
    first = first + full_rank if first < 0 else first
    second = second + full_rank if second < 0 else second
    if first == 0 or second == 0:
        raise ValueError(f"FX node {node.name!r} may not transpose the batch axis")
    order = list(range(full_rank))
    order[first], order[second] = order[second], order[first]
    if order[0] != 0:
        raise ValueError(f"FX node {node.name!r} moves the batch axis")
    return [axis - 1 for axis in order[1:]]


def export_graph(model_dir: Path) -> dict:
    import torch
    from torch import nn
    from torch.fx import symbolic_trace
    from torch.fx.passes.shape_prop import ShapeProp

    model_source = model_dir if (model_dir / "model.py").is_file() else model_dir / "src"
    sys.path.insert(0, str(model_source.resolve()))
    import model as model_definition

    model_name = model_definition.MODEL_NAME
    input_shape = tuple(getattr(model_definition, "INPUT_SHAPE", (1, 28, 28)))
    if len(input_shape) != 3 or any(int(size) <= 0 for size in input_shape):
        raise ValueError(f"{model_name} INPUT_SHAPE must be positive CHW")

    model = model_definition.build_model().eval()
    # A few historical models expose an optional diagnostics argument.  Keep
    # that Python-only convenience out of the hardware graph without adding
    # FX assertion nodes or a second hardware input.
    if len(inspect.signature(model.forward).parameters) > 1:

        class InferenceOnly(nn.Module):
            def __init__(self, wrapped):
                super().__init__()
                self.wrapped = wrapped

            def forward(self, value):
                return self.wrapped(value, False)

        model = InferenceOnly(model)
        module_prefix = "wrapped."
    else:
        module_prefix = ""
    traced = symbolic_trace(model)
    ShapeProp(traced).propagate(torch.zeros(1, *input_shape))
    modules = dict(traced.named_modules())
    output_node = next(node for node in traced.graph.nodes if node.op == "output")
    final_fx = output_node.args[0]

    parameter_specs: list[dict] = []
    parameter_ids: dict[str, int] = {}

    def register_parameter(name: str, dtype: str, shape: list[int]) -> int:
        if name in parameter_ids:
            return parameter_ids[name]
        ident = len(parameter_specs)
        parameter_ids[name] = ident
        parameter_specs.append(
            {"id": ident, "name": name, "dtype": dtype, "shape": shape, "count": product(shape)}
        )
        return ident

    tensor_names = {}
    tensor_fracs = {}
    attribute_parameters = {}
    nodes = []
    # LeNet5 uses four calibrated activation domains rather than common Q4.
    # They are part of its committed bit-exact quantization contract.
    calibrated_output_fracs = (
        {"conv1": 5, "conv2": 3, "fc1": 2, "fc2": 2} if model_name == "LeNet5" else {}
    )

    for fx_node in traced.graph.nodes:
        if fx_node.op == "placeholder":
            tensor_names[fx_node] = "input"
            tensor_fracs[fx_node] = 7
            continue
        if fx_node.op == "get_attr":
            value = traced.get_parameter(str(fx_node.target)).detach()
            name = str(fx_node.target)
            attribute_parameters[fx_node] = register_parameter(name, "int8", list(value.shape))
            continue
        if fx_node.op == "output":
            continue

        output_name = fx_node.name
        output_shape = activation_shape(fx_node)
        node = {
            "name": fx_node.name,
            "output": output_name,
            "output_shape": output_shape,
            "attrs": {},
            "parameters": {},
        }

        if fx_node.op == "call_module":
            module = modules[str(fx_node.target)]
            source = fx_node.args[0]
            node["inputs"] = [tensor_names[source]]
            module_name = str(fx_node.target)
            if module_prefix and module_name.startswith(module_prefix):
                module_name = module_name[len(module_prefix) :]
            if isinstance(module, nn.Conv2d):
                kernel = pair(module.kernel_size)
                op = (
                    "depthwise_conv2d"
                    if module.groups == module.in_channels == module.out_channels
                    else "pointwise_conv2d"
                    if kernel == [1, 1] and module.groups == 1
                    else "conv2d"
                )
                node["op"] = op
                node["attrs"] = {
                    "out_channels": int(module.out_channels),
                    "kernel": kernel,
                    "stride": pair(module.stride),
                    "padding": pair(module.padding),
                    "groups": int(module.groups),
                }
                if pair(module.dilation) != [1, 1]:
                    node["attrs"]["dilation"] = pair(module.dilation)
                node["parameters"] = {
                    "weight": register_parameter(
                        module_name + ".weight", "int8", list(module.weight.shape)
                    ),
                    "bias": register_parameter(
                        module_name + ".bias", "int32-le", list(module.bias.shape)
                    ),
                }
                shift = register_parameter(module_name + ".shift", "uint8", [1])
                node["requantize"] = {"shift": shift, "round": "nearest_away"}
                node["output_dtype"] = "int8"
                node["output_frac_bits"] = calibrated_output_fracs.get(module_name, 4)
            elif isinstance(module, nn.Linear):
                node["op"] = "linear"
                node["attrs"] = {"out_features": int(module.out_features)}
                node["parameters"] = {
                    "weight": register_parameter(
                        module_name + ".weight", "int8", list(module.weight.shape)
                    ),
                    "bias": register_parameter(
                        module_name + ".bias", "int32-le", list(module.bias.shape)
                    ),
                }
                if fx_node is final_fx:
                    node["output_dtype"] = "int32"
                else:
                    shift = register_parameter(module_name + ".shift", "uint8", [1])
                    node["requantize"] = {"shift": shift, "round": "nearest_away"}
                    node["output_dtype"] = "int8"
                    node["output_frac_bits"] = calibrated_output_fracs.get(module_name, 4)
            elif isinstance(module, nn.LayerNorm):
                node["op"] = "layer_norm_affine" if module.elementwise_affine else "layer_norm"
                node["attrs"] = {"elements": int(module.normalized_shape[-1]), "output_scale": 16}
                if module.elementwise_affine:
                    node["parameters"] = {
                        "gamma": register_parameter(
                            module_name + ".weight", "int8", list(module.weight.shape)
                        ),
                        "beta": register_parameter(
                            module_name + ".bias", "int8", list(module.bias.shape)
                        ),
                    }
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[source]
            elif isinstance(module, nn.BatchNorm2d):
                if module.training or not module.track_running_stats:
                    raise ValueError(
                        f"BatchNorm {fx_node.target!r} must use evaluation running statistics"
                    )
                channels = int(module.num_features)
                node["op"] = "batch_norm2d"
                node["parameters"] = {
                    "multiplier": register_parameter(
                        module_name + ".integer_multiplier", "int32-le", [channels]
                    ),
                    "bias": register_parameter(
                        module_name + ".integer_bias", "int32-le", [channels]
                    ),
                    "shift": register_parameter(
                        module_name + ".integer_shift", "uint8", [channels]
                    ),
                }
                node["attrs"] = {"source_epsilon": float(module.eps)}
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[source]
            elif isinstance(module, nn.Flatten):
                node["op"] = "flatten"
                node["output_dtype"] = "int8"
                node["output_frac_bits"] = tensor_fracs[source]
            elif isinstance(module, (nn.MaxPool2d, nn.AvgPool2d)):
                node["op"] = "max_pool2d" if isinstance(module, nn.MaxPool2d) else "avg_pool2d"
                node["attrs"] = {
                    "kernel": pair(module.kernel_size),
                    "stride": pair(module.stride or module.kernel_size),
                }
                if pair(module.padding) != [0, 0]:
                    node["attrs"]["padding"] = pair(module.padding)
                node["output_dtype"] = "int8"
                node["output_frac_bits"] = tensor_fracs[source]
            elif isinstance(module, nn.AdaptiveAvgPool2d):
                if module.output_size not in {1, (1, 1)}:
                    raise ValueError(f"unsupported adaptive pool {module.output_size}")
                node["op"] = "global_avg_pool2d"
                node["output_dtype"] = "int8"
                node["output_frac_bits"] = tensor_fracs[source]
            elif isinstance(
                module,
                (
                    nn.Identity,
                    nn.Dropout,
                    nn.Dropout2d,
                    nn.ReLU,
                    nn.ReLU6,
                    nn.LeakyReLU,
                    nn.Hardswish,
                    nn.GELU,
                    nn.Sigmoid,
                    nn.Tanh,
                    nn.SiLU,
                ),
            ):
                if isinstance(module, (nn.Identity, nn.Dropout, nn.Dropout2d)):
                    op, parameter = "identity", 0
                elif isinstance(module, nn.ReLU6):
                    op, parameter = "relu6", 96
                elif isinstance(module, nn.ReLU):
                    op, parameter = "relu", 0
                elif isinstance(module, nn.LeakyReLU):
                    op, parameter = "leaky_relu", round(module.negative_slope * 128)
                elif isinstance(module, nn.Hardswish):
                    op, parameter = "hard_swish", 48
                elif isinstance(module, nn.Sigmoid):
                    op, parameter = "sigmoid", 0
                elif isinstance(module, nn.Tanh):
                    op, parameter = "tanh", 0
                elif isinstance(module, nn.SiLU):
                    op, parameter = "silu", 0
                else:
                    op, parameter = "gelu_approx", 0
                node["op"], node["attrs"] = op, {"parameter": parameter}
                node["output_dtype"] = "int8"
                node["output_frac_bits"] = tensor_fracs[source]
            else:
                raise ValueError(f"unsupported module {fx_node.target!r}: {type(module).__name__}")

        elif fx_node.op == "call_method":
            source = fx_node.args[0]
            node["inputs"] = [tensor_names[source]]
            if fx_node.target in {"flatten", "unflatten", "reshape", "view"}:
                node["op"] = "reshape"
                node["attrs"] = {"shape": output_shape}
            elif fx_node.target == "transpose":
                node["op"] = "permute"
                node["attrs"] = {
                    "order": transpose_order(fx_node, int(fx_node.args[1]), int(fx_node.args[2]))
                }
            elif fx_node.target in {"mean", "sum", "amax", "max"}:
                full_rank = len(raw_shape(source))
                axis = int(
                    fx_node.kwargs.get("dim", fx_node.args[1] if len(fx_node.args) > 1 else 0)
                )
                axis = axis + full_rank if axis < 0 else axis
                if axis == 0:
                    raise ValueError("batch-axis reduction is unsupported")
                reduction = {
                    "mean": "reduce_mean",
                    "sum": "reduce_sum",
                    "amax": "reduce_max",
                    "max": "reduce_max",
                }[str(fx_node.target)]
                node["op"], node["attrs"] = reduction, {"axis": axis - 1}
            else:
                raise ValueError(f"unsupported method {fx_node.target!r} at {fx_node.name}")
            node["output_dtype"] = "int8"
            node["output_frac_bits"] = tensor_fracs[source]

        elif fx_node.op == "call_function":
            target = fx_node.target
            function = getattr(target, "__name__", str(target))
            if target is operator.getitem or function == "getitem":
                source, selection = fx_node.args[:2]
                source_shape = raw_shape(source)
                keys = list(selection) if isinstance(selection, tuple) else [selection]
                keys.extend([slice(None)] * (len(source_shape) - len(keys)))
                if len(keys) != len(source_shape) or keys[0] != slice(None):
                    raise ValueError(f"{fx_node.name} may not slice or remove the batch axis")
                starts, ends, steps = [], [], []
                for axis, (key, size) in enumerate(zip(keys[1:], source_shape[1:])):
                    if not isinstance(key, slice):
                        raise ValueError(
                            f"{fx_node.name} axis {axis} requires a static slice, not indexing"
                        )
                    start, end, step = key.indices(size)
                    if step <= 0 or start >= end:
                        raise ValueError(f"{fx_node.name} axis {axis} has an empty/reversed slice")
                    starts.append(start)
                    ends.append(end)
                    steps.append(step)
                node["op"] = "slice"
                node["inputs"] = [tensor_names[source]]
                node["attrs"] = {"starts": starts, "ends": ends, "steps": steps}
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[source]
            elif target is operator.add or function == "add":
                lhs, rhs = fx_node.args[:2]
                if lhs in attribute_parameters or rhs in attribute_parameters:
                    parameter_node = lhs if lhs in attribute_parameters else rhs
                    source = rhs if parameter_node is lhs else lhs
                    node["op"] = "parameter_add"
                    node["inputs"] = [tensor_names[source]]
                    node["parameters"] = {"value": attribute_parameters[parameter_node]}
                else:
                    node["op"] = "tensor_add"
                    node["inputs"] = [tensor_names[lhs], tensor_names[rhs]]
                node["output_dtype"], node["output_frac_bits"] = "int8", 4
            elif target is operator.mul or function == "mul":
                lhs, rhs = fx_node.args[:2]
                if not hasattr(lhs, "meta") or not hasattr(rhs, "meta"):
                    raise ValueError(f"{fx_node.name} only supports tensor-by-tensor multiply")
                node["op"] = "tensor_mul"
                node["inputs"] = [tensor_names[lhs], tensor_names[rhs]]
                node["requantize"] = {
                    "divisor": 1 << tensor_fracs[lhs],
                    "round": "nearest_away",
                }
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[lhs]
            elif target is operator.truediv or function == "truediv":
                source, divisor = fx_node.args[:2]
                if not isinstance(divisor, (int, float)):
                    raise ValueError(f"{fx_node.name} divisor must be constant")
                multiplier, shift = scale_multiplier(1.0 / (16.0 * float(divisor)))
                node["op"] = "requantize"
                node["inputs"] = [tensor_names[source]]
                node["attrs"] = {
                    "multiplier": multiplier,
                    "right_shift": shift,
                    "round": "nearest_away",
                }
                node["output_dtype"], node["output_frac_bits"] = "int8", 4
            elif function == "matmul":
                lhs, rhs = fx_node.args[:2]
                node["op"] = "matmul"
                node["inputs"] = [tensor_names[lhs], tensor_names[rhs]]
                node["attrs"] = {"transpose_a": False, "transpose_b": False}
                if (
                    nodes
                    and nodes[-1]["op"] == "softmax"
                    and tensor_names[lhs] == nodes[-1]["output"]
                ):
                    node["requantize"] = {"divisor": 128, "round": "nearest_away"}
                    node["output_dtype"], node["output_frac_bits"] = "int8", 4
                else:
                    node["output_dtype"] = "int32"
            elif function == "softmax":
                source = fx_node.args[0]
                node["op"] = "softmax"
                node["inputs"] = [tensor_names[source]]
                node["attrs"] = {"axis": -1}
                node["output_dtype"], node["output_frac_bits"] = "int8", 7
            elif function in {"cat", "concat"}:
                values = fx_node.args[0]
                if not isinstance(values, (tuple, list)) or len(values) != 2:
                    raise ValueError(f"{fx_node.name} requires exactly two concat inputs")
                dimension = int(
                    fx_node.kwargs.get(
                        "dim",
                        fx_node.args[1] if len(fx_node.args) > 1 else 0,
                    )
                )
                full_rank = len(raw_shape(values[0]))
                dimension = dimension + full_rank if dimension < 0 else dimension
                if dimension == 0:
                    raise ValueError(f"{fx_node.name} may not concat the batch axis")
                lhs, rhs = values
                if tensor_fracs[lhs] != tensor_fracs[rhs]:
                    raise ValueError(f"{fx_node.name} inputs use different Q formats")
                node["op"] = "concat"
                node["inputs"] = [tensor_names[lhs], tensor_names[rhs]]
                node["attrs"] = {"axis": dimension - 1}
                node["output_dtype"] = "int8"
                node["output_frac_bits"] = tensor_fracs[lhs]
            elif function in {"relu", "gelu", "hardswish", "sigmoid", "tanh", "silu"}:
                source = fx_node.args[0]
                op = {
                    "relu": "relu",
                    "gelu": "gelu_approx",
                    "hardswish": "hard_swish",
                    "sigmoid": "sigmoid",
                    "tanh": "tanh",
                    "silu": "silu",
                }[function]
                node["op"], node["inputs"] = op, [tensor_names[source]]
                node["attrs"] = {
                    "parameter": {
                        "relu": 0,
                        "gelu_approx": 0,
                        "hard_swish": 48,
                        "sigmoid": 0,
                        "tanh": 0,
                        "silu": 0,
                    }[op]
                }
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[source]
            elif function in {"maximum", "minimum", "max", "min"}:
                lhs, rhs = fx_node.args[:2]
                if not hasattr(lhs, "meta") or not hasattr(rhs, "meta"):
                    raise ValueError(f"{fx_node.name} requires two tensor inputs")
                node["op"] = "tensor_max" if function in {"maximum", "max"} else "tensor_min"
                node["inputs"] = [tensor_names[lhs], tensor_names[rhs]]
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[lhs]
            elif function in {"mean", "sum", "amax"}:
                source = fx_node.args[0]
                full_rank = len(raw_shape(source))
                axis = int(
                    fx_node.kwargs.get("dim", fx_node.args[1] if len(fx_node.args) > 1 else 0)
                )
                axis = axis + full_rank if axis < 0 else axis
                if axis == 0:
                    raise ValueError(f"{fx_node.name} may not reduce the batch axis")
                node["op"] = {"mean": "reduce_mean", "sum": "reduce_sum", "amax": "reduce_max"}[
                    function
                ]
                node["inputs"] = [tensor_names[source]]
                node["attrs"] = {"axis": axis - 1}
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[source]
            elif function == "pad":
                source = fx_node.args[0]
                padding = fx_node.args[1] if len(fx_node.args) > 1 else fx_node.kwargs["pad"]
                mode = fx_node.kwargs.get(
                    "mode", fx_node.args[2] if len(fx_node.args) > 2 else "constant"
                )
                value = fx_node.kwargs.get("value", fx_node.args[3] if len(fx_node.args) > 3 else 0)
                if (
                    mode != "constant"
                    or len(padding) != 4
                    or not all(isinstance(item, int) and item >= 0 for item in padding)
                ):
                    raise ValueError(f"{fx_node.name} requires static nonnegative 2D constant pad")
                left, right, top, bottom = map(int, padding)
                node["op"] = "pad2d"
                node["inputs"] = [tensor_names[source]]
                node["attrs"] = {
                    "padding": [top, bottom, left, right],
                    "value": int(round(float(value) * (1 << tensor_fracs[source]))),
                }
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[source]
            elif function == "interpolate":
                source = fx_node.args[0]
                mode = fx_node.kwargs.get("mode", "nearest")
                scale = fx_node.kwargs.get("scale_factor")
                if mode != "nearest" or scale is None:
                    raise ValueError(
                        f"{fx_node.name} requires nearest mode and integer scale_factor"
                    )
                scale_pair = pair(scale)
                if any(value <= 0 for value in scale_pair):
                    raise ValueError(f"{fx_node.name} scale_factor must be positive")
                node["op"] = "resize_nearest2d"
                node["inputs"] = [tensor_names[source]]
                node["attrs"] = {"scale": scale_pair}
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[source]
            elif function in {"dropout", "dropout2d"}:
                source = fx_node.args[0]
                node["op"] = "identity"
                node["inputs"] = [tensor_names[source]]
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[source]
            elif function in {"max_pool2d", "avg_pool2d"}:
                source = fx_node.args[0]
                kernel = fx_node.args[1] if len(fx_node.args) > 1 else fx_node.kwargs["kernel_size"]
                stride = fx_node.kwargs.get("stride")
                if stride is None:
                    stride = kernel
                padding = fx_node.kwargs.get("padding", 0)
                node["op"] = "max_pool2d" if function == "max_pool2d" else "avg_pool2d"
                node["inputs"] = [tensor_names[source]]
                node["attrs"] = {
                    "kernel": pair(kernel),
                    "stride": pair(stride),
                }
                if pair(padding) != [0, 0]:
                    node["attrs"]["padding"] = pair(padding)
                node["output_dtype"], node["output_frac_bits"] = "int8", tensor_fracs[source]
            else:
                raise ValueError(f"unsupported function at FX node {fx_node.name!r}: {function}")
        else:
            raise ValueError(f"unsupported FX node {fx_node.name!r}: {fx_node.op} {fx_node.target}")

        nodes.append(node)
        tensor_names[fx_node] = output_name
        tensor_fracs[fx_node] = node.get("output_frac_bits")

    final_tensor = tensor_names[final_fx]
    config = {
        "schema_version": 2,
        "name": model_name,
        "input": {
            "tensor": "input",
            "batch": 1,
            "dtype": "int8",
            "layout": "CHW",
            "shape": list(input_shape),
            "frac_bits": 7,
        },
        "parameter_tensors": parameter_specs,
        "nodes": nodes,
        "output": {
            "tensor": final_tensor,
            "dtype": "int32",
            "shape": activation_shape(final_fx),
            "classes": activation_shape(final_fx)[-1],
            "emit_argmax": True,
        },
        "parameters": {"manifest": "params/manifest.json", "file": "params/parameters.bin"},
    }
    return validate_network(config)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        output = args.output or args.model_dir / "network.json"
        contents = canonical_bytes(export_graph(args.model_dir))
    except (ImportError, ValueError) as error:
        print(f"network configuration export failed: {error}", file=sys.stderr)
        return 2
    if args.check:
        try:
            current = output.read_bytes()
        except FileNotFoundError:
            print(f"missing committed configuration: {output}", file=sys.stderr)
            return 2
        if current != contents:
            print(f"committed configuration is stale: {output}", file=sys.stderr)
            return 2
        print(f"network configuration is current: {output}")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(contents)
    print(f"network configuration written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
