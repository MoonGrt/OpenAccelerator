#!/usr/bin/env python3
"""Export a supported sequential PyTorch model as deterministic schema-v1 JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sw" / "runtime"))

from config import canonical_bytes, validate_network  # noqa: E402


def tensor_shape(node) -> list[int]:
    meta = node.meta.get("tensor_meta")
    if meta is None:
        raise ValueError(f"FX node {node.name!r} has no tensor shape")
    shape = list(meta.shape)
    if not shape or shape[0] != 1:
        raise ValueError(f"FX node {node.name!r} must have batch dimension one")
    return [int(value) for value in shape[1:]]


def input_nodes(value):
    from torch.fx import Node

    if isinstance(value, Node):
        return [value]
    if isinstance(value, (tuple, list)):
        result = []
        for item in value:
            result.extend(input_nodes(item))
        return result
    if isinstance(value, dict):
        result = []
        for item in value.values():
            result.extend(input_nodes(item))
        return result
    return []


def pair(value) -> list[int]:
    if isinstance(value, int):
        return [value, value]
    return [int(value[0]), int(value[1])]


def is_global_pool_size(value) -> bool:
    return value == 1 or (isinstance(value, (tuple, list)) and list(value) == [1, 1])


def export_graph(model_dir: Path) -> dict:
    import torch
    from torch import nn
    from torch.fx import symbolic_trace
    from torch.fx.passes.shape_prop import ShapeProp

    model_source = model_dir if (model_dir / "model.py").is_file() else model_dir / "src"
    sys.path.insert(0, str(model_source.resolve()))
    from model import MODEL_NAME, build_model

    class InferenceGraph(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = build_model().eval()

        def forward(self, value):
            return self.model(value)

    module = InferenceGraph().eval()
    traced = symbolic_trace(module)
    ShapeProp(traced).propagate(torch.zeros(1, 1, 28, 28))
    named_modules = dict(traced.named_modules())
    layers = []
    previous = None
    weighted = []

    for node in traced.graph.nodes:
        if node.op == "placeholder":
            if previous is not None:
                raise ValueError("only one input tensor is supported")
            previous = node
            continue
        if node.op == "output":
            dependencies = input_nodes(node.args)
            if dependencies != [previous]:
                raise ValueError("network output is not a single sequential tensor")
            continue
        dependencies = input_nodes((node.args, node.kwargs))
        tensor_dependencies = [item for item in dependencies if item.op != "get_attr"]
        if previous is None or not tensor_dependencies or tensor_dependencies[0] is not previous:
            raise ValueError(f"FX node {node.name!r} creates a branch or non-sequential dependency")
        if any(item is not previous for item in tensor_dependencies):
            raise ValueError(f"FX node {node.name!r} has multiple tensor inputs")

        input_shape = tensor_shape(previous)
        output_shape = tensor_shape(node)
        layer = {"name": node.name, "input_shape": input_shape, "output_shape": output_shape}

        if node.op == "call_module":
            target = named_modules[node.target]
            layer["name"] = str(node.target).removeprefix("model.")
            if isinstance(target, nn.Conv2d):
                kernel = pair(target.kernel_size)
                if target.groups == target.in_channels == target.out_channels:
                    op = "depthwise_conv2d"
                elif kernel == [1, 1] and target.groups == 1:
                    op = "pointwise_conv2d"
                else:
                    op = "conv2d"
                layer.update({
                    "op": op,
                    "out_channels": int(target.out_channels),
                    "kernel": kernel,
                    "stride": pair(target.stride),
                    "padding": pair(target.padding),
                    "groups": int(target.groups),
                })
                weighted.append((layer, int(target.weight.numel()), int(target.bias.numel())))
            elif isinstance(target, nn.Linear):
                layer.update({"op": "linear", "out_features": int(target.out_features)})
                weighted.append((layer, int(target.weight.numel()), int(target.bias.numel())))
            elif isinstance(target, nn.Flatten):
                layer["op"] = "flatten"
            elif isinstance(target, (nn.MaxPool2d, nn.AvgPool2d)):
                kernel = pair(target.kernel_size)
                stride = pair(target.stride if target.stride is not None else target.kernel_size)
                layer.update({
                    "op": "max_pool2d" if isinstance(target, nn.MaxPool2d) else "avg_pool2d",
                    "kernel": kernel,
                    "stride": stride,
                })
            elif isinstance(target, nn.AdaptiveAvgPool2d):
                size = target.output_size
                if not is_global_pool_size(size):
                    raise ValueError(
                        f"unsupported adaptive pooling at FX node {node.name!r}: {size}")
                layer["op"] = "global_avg_pool2d"
            elif isinstance(target, nn.LayerNorm):
                layer.update({"op": "layer_norm", "elements": input_shape[-1], "output_scale": 16})
            elif isinstance(target, nn.Identity):
                layer.update({"op": "identity", "parameter": 0})
            elif isinstance(target, nn.ReLU):
                layer.update({"op": "relu", "parameter": 0})
            elif isinstance(target, nn.ReLU6):
                layer.update({"op": "relu6", "parameter": 96})
            elif isinstance(target, nn.LeakyReLU):
                layer.update({"op": "leaky_relu", "parameter": round(float(target.negative_slope) * 128)})
            elif isinstance(target, nn.Hardswish):
                layer.update({"op": "hard_swish", "parameter": 48})
            elif isinstance(target, nn.GELU):
                layer.update({"op": "gelu_approx", "parameter": 0})
            else:
                raise ValueError(f"unsupported module {node.target!r}: {type(target).__name__}")
        elif node.op == "call_function":
            function = getattr(node.target, "__name__", str(node.target))
            if function == "relu":
                layer.update({"op": "relu", "parameter": 0})
            elif function in {"max_pool2d", "avg_pool2d"}:
                kernel = node.args[1] if len(node.args) > 1 else node.kwargs["kernel_size"]
                stride = node.kwargs.get("stride") or kernel
                layer.update({
                    "op": "max_pool2d" if function == "max_pool2d" else "avg_pool2d",
                    "kernel": pair(kernel),
                    "stride": pair(stride),
                })
            elif function == "adaptive_avg_pool2d":
                size = node.args[1] if len(node.args) > 1 else node.kwargs["output_size"]
                if not is_global_pool_size(size):
                    raise ValueError(
                        f"unsupported adaptive pooling at FX node {node.name!r}: {size}")
                layer["op"] = "global_avg_pool2d"
            elif function == "hardswish":
                layer.update({"op": "hard_swish", "parameter": 48})
            elif function == "gelu":
                layer.update({"op": "gelu_approx", "parameter": 0})
            else:
                raise ValueError(f"unsupported function at FX node {node.name!r}: {function}")
        elif node.op == "call_method" and node.target == "flatten":
            layer["op"] = "flatten"
        else:
            raise ValueError(f"unsupported FX node {node.name!r}: {node.op} {node.target}")
        layers.append(layer)
        previous = node

    kernel_offset = 0
    weight_offset = 0
    bias_offset = 0
    shift_offset = 0
    for index, (layer, weight_count, bias_count) in enumerate(weighted):
        is_convolution = layer["op"] in {"conv2d", "depthwise_conv2d", "pointwise_conv2d"}
        offset = kernel_offset if is_convolution else weight_offset
        weight_file = "kernels.bin" if is_convolution else "weights.bin"
        layer["parameters"] = {
            "weight": {"file": weight_file, "offset": offset, "count": weight_count, "dtype": "int8"},
            "bias": {"file": "biases.bin", "offset": bias_offset, "count": bias_count, "dtype": "int32-le"},
        }
        if index != len(weighted) - 1:
            layer["requantize"] = {"file": "shifts.bin", "offset": shift_offset, "round": "nearest_away"}
            shift_offset += 1
        if is_convolution:
            kernel_offset += weight_count
        else:
            weight_offset += weight_count
        bias_offset += bias_count

    config = {
        "schema_version": 1,
        "name": MODEL_NAME,
        "input": {"batch": 1, "dtype": "int8", "layout": "CHW", "shape": [1, 28, 28]},
        "layers": layers,
        "output": {"dtype": "int32", "shape": layers[-1]["output_shape"],
                   "classes": layers[-1]["output_shape"][0], "emit_argmax": True},
        "parameters": {"manifest": "params/manifest.json"},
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
        print(f"LeNet5 configuration export failed: {error}", file=sys.stderr)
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
