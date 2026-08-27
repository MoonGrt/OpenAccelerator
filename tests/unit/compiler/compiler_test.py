#!/usr/bin/env python3
"""Schema-v2 DAG, structural mapping, and static-arena regression."""

import copy
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT / "sw/runtime"))

from config import (  # noqa: E402
    ConfigError,
    load_json,
    network_sha,
    validate_artifacts,
    validate_network,
)
from ir import (  # noqa: E402
    IR_ABI_VERSION,
    OPCODES,
    blocked_matmul_cycles,
    compile_network,
    gelu_q4_lut,
    softmax_q7_lut,
    write_ir,
)
from structure import (  # noqa: E402
    FAMILIES,
    STRUCTURE_ABI_VERSION,
    compile_structure,
    write_structure,
)

MODEL_PATHS = (
    REPOSITORY_ROOT / "tests/cnn/LeNet5/network.json",
    REPOSITORY_ROOT / "tests/cnn/DepthwiseCNN/network.json",
    REPOSITORY_ROOT / "tests/cnn/SqueezeNet/network.json",
    REPOSITORY_ROOT / "tests/transformer/TinyTransformer/network.json",
    REPOSITORY_ROOT / "tests/transformer/HybridTransformer/network.json",
)

REQUIRED_OPERATIONS = {
    "conv2d",
    "depthwise_conv2d",
    "pointwise_conv2d",
    "linear",
    "layer_norm",
    "layer_norm_affine",
    "reshape",
    "permute",
    "tensor_add",
    "parameter_add",
    "concat",
    "matmul",
    "requantize",
    "softmax",
    "reduce_mean",
    "batch_norm2d",
    "sigmoid",
    "tanh",
    "silu",
    "tensor_mul",
    "tensor_max",
    "tensor_min",
    "reduce_sum",
    "reduce_max",
    "pad2d",
    "slice",
    "resize_nearest2d",
}


def assert_rejected(config, message_fragment):
    try:
        validate_network(config)
    except ConfigError as error:
        assert message_fragment in str(error), (message_fragment, str(error))
        return
    raise AssertionError(f"configuration unexpectedly accepted ({message_fragment})")


def operator_coverage_fixture():
    """Cover sequential operators intentionally absent from retained models."""
    return {
        "schema_version": 2,
        "name": "OperatorCoverage",
        "input": {
            "batch": 1,
            "dtype": "int8",
            "layout": "CHW",
            "shape": [1, 4, 4],
            "tensor": "input",
            "frac_bits": 7,
        },
        "parameter_tensors": [
            {
                "id": 0,
                "name": "fc.weight",
                "dtype": "int8",
                "shape": [10, 4],
                "count": 40,
            },
            {
                "id": 1,
                "name": "fc.bias",
                "dtype": "int32-le",
                "shape": [10],
                "count": 10,
            },
        ],
        "nodes": [
            {
                "name": "leaky",
                "op": "leaky_relu",
                "inputs": ["input"],
                "output": "leaky",
                "output_shape": [1, 4, 4],
                "output_dtype": "int8",
                "output_frac_bits": 4,
                "attrs": {"parameter": 13},
                "parameters": {},
            },
            {
                "name": "average",
                "op": "avg_pool2d",
                "inputs": ["leaky"],
                "output": "average",
                "output_shape": [1, 2, 2],
                "output_dtype": "int8",
                "output_frac_bits": 4,
                "attrs": {"kernel": [2, 2], "stride": [2, 2]},
                "parameters": {},
            },
            {
                "name": "flatten",
                "op": "flatten",
                "inputs": ["average"],
                "output": "flat",
                "output_shape": [4],
                "output_dtype": "int8",
                "output_frac_bits": 4,
                "attrs": {},
                "parameters": {},
            },
            {
                "name": "normalize",
                "op": "layer_norm",
                "inputs": ["flat"],
                "output": "normalized",
                "output_shape": [4],
                "output_dtype": "int8",
                "output_frac_bits": 4,
                "attrs": {"elements": 4, "output_scale": 16},
                "parameters": {},
            },
            {
                "name": "fc",
                "op": "linear",
                "inputs": ["normalized"],
                "output": "logits",
                "output_shape": [10],
                "output_dtype": "int32",
                "attrs": {"out_features": 10},
                "parameters": {"weight": 0, "bias": 1},
            },
        ],
        "output": {
            "tensor": "logits",
            "dtype": "int32",
            "shape": [10],
            "classes": 10,
            "emit_argmax": True,
        },
        "parameters": {
            "manifest": "params/manifest.json",
            "file": "params/parameters.bin",
        },
    }


def extended_operator_fixture():
    """Exercise every ABI-v4 component opcode without requiring training data."""
    parameters = [
        {"id": 0, "name": "bn.integer_multiplier", "dtype": "int32-le", "shape": [1], "count": 1},
        {"id": 1, "name": "bn.integer_bias", "dtype": "int32-le", "shape": [1], "count": 1},
        {"id": 2, "name": "bn.integer_shift", "dtype": "uint8", "shape": [1], "count": 1},
        {"id": 3, "name": "fc.weight", "dtype": "int8", "shape": [10, 4], "count": 40},
        {"id": 4, "name": "fc.bias", "dtype": "int32-le", "shape": [10], "count": 10},
    ]

    def unary(name, operation, source, shape, *, attrs=None, dtype="int8", frac=4):
        return {
            "name": name,
            "op": operation,
            "inputs": [source],
            "output": name,
            "output_shape": shape,
            "output_dtype": dtype,
            "output_frac_bits": frac,
            "attrs": attrs or {},
            "parameters": {},
        }

    nodes = [
        unary(
            "pad", "pad2d", "input", [1, 4, 4], attrs={"padding": [1, 1, 1, 1], "value": -3}, frac=7
        ),
        unary("resize", "resize_nearest2d", "pad", [1, 8, 8], attrs={"scale": [2, 2]}, frac=7),
        unary(
            "slice",
            "slice",
            "resize",
            [1, 4, 4],
            attrs={"starts": [0, 0, 0], "ends": [1, 8, 8], "steps": [1, 2, 2]},
            frac=7,
        ),
        {
            **unary(
                "bn", "batch_norm2d", "slice", [1, 4, 4], attrs={"source_epsilon": 1e-5}, frac=7
            ),
            "parameters": {"multiplier": 0, "bias": 1, "shift": 2},
        },
        unary("sigmoid", "sigmoid", "bn", [1, 4, 4], attrs={"parameter": 0}, frac=7),
        unary("tanh", "tanh", "bn", [1, 4, 4], attrs={"parameter": 0}, frac=7),
        unary("silu", "silu", "bn", [1, 4, 4], attrs={"parameter": 0}),
        {
            "name": "maximum",
            "op": "tensor_max",
            "inputs": ["sigmoid", "tanh"],
            "output": "maximum",
            "output_shape": [1, 4, 4],
            "output_dtype": "int8",
            "output_frac_bits": 7,
            "attrs": {},
            "parameters": {},
        },
        {
            "name": "minimum",
            "op": "tensor_min",
            "inputs": ["maximum", "maximum"],
            "output": "minimum",
            "output_shape": [1, 4, 4],
            "output_dtype": "int8",
            "output_frac_bits": 7,
            "attrs": {},
            "parameters": {},
        },
        {
            "name": "multiply",
            "op": "tensor_mul",
            "inputs": ["silu", "silu"],
            "output": "multiply",
            "output_shape": [1, 4, 4],
            "output_dtype": "int8",
            "output_frac_bits": 4,
            "attrs": {},
            "parameters": {},
            "requantize": {"divisor": 16, "round": "nearest_away"},
        },
        unary("sum", "reduce_sum", "minimum", [1, 4], attrs={"axis": 1}, frac=7),
        unary("maximum_reduce", "reduce_max", "sum", [4], attrs={"axis": 0}, frac=7),
        {
            "name": "fc",
            "op": "linear",
            "inputs": ["maximum_reduce"],
            "output": "logits",
            "output_shape": [10],
            "output_dtype": "int32",
            "attrs": {"out_features": 10},
            "parameters": {"weight": 3, "bias": 4},
        },
    ]
    return {
        "schema_version": 2,
        "name": "ExtendedOperatorCoverage",
        "input": {
            "batch": 1,
            "dtype": "int8",
            "layout": "CHW",
            "shape": [1, 2, 2],
            "tensor": "input",
            "frac_bits": 7,
        },
        "parameter_tensors": parameters,
        "nodes": nodes,
        "output": {
            "tensor": "logits",
            "dtype": "int32",
            "shape": [10],
            "classes": 10,
            "emit_argmax": True,
        },
        "parameters": {"manifest": "params/manifest.json", "file": "params/parameters.bin"},
    }


def run_configure(directory, source):
    output = directory / "network.json"
    (directory / "model.py").write_text(textwrap.dedent(source))
    result = subprocess.run(
        [
            sys.executable,
            str(REPOSITORY_ROOT / "sw/framework/configure.py"),
            "--model-dir",
            str(directory),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    return result, output


def check_ir(config):
    ir = compile_network(config)
    assert ir["ir_abi_version"] == IR_ABI_VERSION == 4
    assert len(ir["nodes"]) == len(config["nodes"])
    assert all(node["opcode"] == OPCODES[node["op"]] for node in ir["nodes"])
    assert ir["activation_arena_words"] <= sum(tensor["elements"] for tensor in ir["tensors"])
    assert all("arena_offset" in tensor for tensor in ir["tensors"])
    assert [item["id"] for item in ir["parameter_tensors"]] == list(
        range(len(ir["parameter_tensors"]))
    )


def main():
    configs = [validate_network(load_json(path)) for path in MODEL_PATHS]
    configs_by_name = {config["name"]: config for config in configs}
    assert all(config["schema_version"] == 2 for config in configs)

    coverage = validate_network(operator_coverage_fixture())
    check_ir(coverage)
    extended_coverage = validate_network(extended_operator_fixture())
    check_ir(extended_coverage)

    fixture = validate_network(load_json(REPOSITORY_ROOT / "tests/unit/dag_runtime/network.json"))
    fixture_ir = compile_network(fixture)
    transpose_node = next(node for node in fixture_ir["nodes"] if node["op"] == "matmul")
    assert transpose_node["attrs"]["transpose_a"]
    assert not transpose_node["attrs"]["transpose_b"]

    operations = {
        node["op"]
        for config in (*configs, fixture, coverage, extended_coverage)
        for node in config["nodes"]
    }
    assert REQUIRED_OPERATIONS <= operations, REQUIRED_OPERATIONS - operations
    for config in configs:
        check_ir(config)

    cnn_configs = configs[:3]
    for config in cnn_configs:
        ir = compile_network(config)
        structural = compile_structure(ir, "structural")
        shared = compile_structure(ir, "shared")
        assert structural["structure_abi_version"] == STRUCTURE_ABI_VERSION == 2
        assert len(structural["nodes"]) == len(ir["nodes"])
        assert not structural["shared_engines"]
        assert len({node["instance"] for node in structural["nodes"]}) == len(ir["nodes"])
        assert all(
            node["instance"].startswith(f"u_n{node['index']:02d}_") for node in structural["nodes"]
        )
        expected_families = {
            FAMILIES[node["op"]] for node in ir["nodes"] if FAMILIES[node["op"]] != "view"
        }
        assert {engine["family"] for engine in shared["shared_engines"]} == expected_families
        assert len(shared["shared_engines"]) == len(expected_families)
        for buffer in structural["buffers"]:
            assert buffer["read_ports"] == max(1, len(buffer["readers"]))

    squeeze_structure = compile_structure(
        compile_network(configs_by_name["SqueezeNet"]), "structural"
    )
    assert any(len(buffer["readers"]) > 1 for buffer in squeeze_structure["buffers"])
    assert any(buffer["read_ports"] > 1 for buffer in squeeze_structure["buffers"])
    try:
        compile_structure(compile_network(configs_by_name["LeNet5"]), "generic")
    except ValueError as error:
        assert "unsupported CNN mapping" in str(error)
    else:
        raise AssertionError("CNN generic mapping unexpectedly accepted")

    # Scala backends elaborate IR directly.  A backend-local Python emitter or
    # handwritten SV executor would silently bypass the native component graph.
    for backend in ("chisel", "spinal"):
        backend_root = REPOSITORY_ROOT / "hw" / backend
        assert not (backend_root / "scripts" / "emit_cnn.py").exists()
        assert not (backend_root / "vsrc" / "accel" / "OpenAccelNetwork.sv").exists()
        assert not (backend_root / "vsrc" / "accel" / "OpenAccelCnnNode.sv").exists()
        generator = (backend_root / "src/main/scala/accel/CnnStructureGenerator.scala").read_text()
        network = (backend_root / "src/main/scala/accel/OpenAccelNetwork.scala").read_text()
        assert "new OpenAccelNetwork(NetworkIr.load" in generator
        assert "scala.sys.process" not in generator
        assert "NetworkDescriptor.emit" not in network

    # The hand-written SystemVerilog backend retains its native structural
    # emitter; it must still preserve stable node/shared-engine hierarchy.
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        squeeze_ir = compile_network(configs_by_name["SqueezeNet"])
        squeeze_ir["network_array"] = {"rows": 4, "cols": 4, "max_k": 32}
        ir_path = directory / "network_ir.json"
        write_ir(ir_path, squeeze_ir)
        for mapping in ("structural", "shared"):
            write_structure(
                directory / "network_structure.json", compile_structure(squeeze_ir, mapping)
            )
            output = directory / f"verilog-{mapping}.sv"
            subprocess.run(
                [
                    sys.executable,
                    str(REPOSITORY_ROOT / "hw/verilog/scripts/emit_cnn.py"),
                    "--ir",
                    str(ir_path),
                    "--structure",
                    str(directory / "network_structure.json"),
                    "--output",
                    str(output),
                ],
                check=True,
            )
            rtl = output.read_text()
            assert "OpenAccelDescriptorPkg" not in rtl and "node_index" not in rtl
            if mapping == "structural":
                assert rtl.count("OpenAccelCnnNode #") == len(squeeze_ir["nodes"])
            else:
                assert "u_shared_convolution" in rtl and "u_shared_activation" in rtl

    hybrid = configs_by_name["HybridTransformer"]
    assert hybrid["input"]["shape"] == [3, 32, 32]
    assert sum(node["op"] == "conv2d" for node in hybrid["nodes"]) == 2

    assert len(gelu_q4_lut()) == 256
    assert len(softmax_q7_lut()) == 256
    assert softmax_q7_lut()[0] == 32767
    assert blocked_matmul_cycles(16, 16, 16, 4, 4, 32) == 2704
    assert blocked_matmul_cycles(16, 16, 16, 4, 4, 32) < 4096

    transformer = configs_by_name["TinyTransformer"]
    broken = copy.deepcopy(transformer)
    broken["nodes"][0]["op"] = "unknown"
    assert_rejected(broken, "unsupported op")

    broken = copy.deepcopy(transformer)
    broken["nodes"][3]["inputs"] = ["future"]
    assert_rejected(broken, "undefined/future")

    broken = copy.deepcopy(transformer)
    broken["nodes"][22]["inputs"][1] = "patch_embed"
    assert_rejected(broken, "equal shapes")

    broken = copy.deepcopy(transformer)
    broken["parameter_tensors"][2]["id"] = 99
    assert_rejected(broken, "dense")

    try:
        validate_artifacts(
            MODEL_PATHS[0],
            REPOSITORY_ROOT / "tests/cnn/DepthwiseCNN/params",
        )
    except ConfigError as error:
        assert "different network" in str(error)
    else:
        raise AssertionError("mismatched manifest accepted")

    assert all(len(network_sha(config)) == 64 for config in configs)

    with tempfile.TemporaryDirectory() as temporary:
        result, output = run_configure(
            Path(temporary),
            """
            from torch import nn
            MODEL_NAME = "Bad"

            def build_model():
                return nn.Sequential(nn.Upsample(scale_factor=1.5, mode="bilinear"), nn.Flatten(), nn.Linear(1764, 10))
            """,
        )
        assert result.returncode
        assert "unsupported module" in result.stderr
        assert not output.exists()

    with tempfile.TemporaryDirectory() as temporary:
        result, output = run_configure(
            Path(temporary),
            """
            import torch
            from torch import nn

            MODEL_NAME = "Branch"

            class Branch(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.flatten = nn.Flatten()
                    self.left = nn.Linear(784, 16)
                    self.right = nn.Linear(784, 16)
                    self.output = nn.Linear(16, 10)

                def forward(self, value):
                    value = self.flatten(value)
                    return self.output(self.left(value) + self.right(value))

            def build_model():
                return Branch()
            """,
        )
        graph = validate_network(load_json(output)) if result.returncode == 0 else None
        assert graph
        assert any(node["op"] == "tensor_add" for node in graph["nodes"])

    with tempfile.TemporaryDirectory() as temporary:
        result, output = run_configure(
            Path(temporary),
            """
            import torch
            from torch import nn
            from torch.nn import functional as F

            MODEL_NAME = "FxComponentCoverage"
            INPUT_SHAPE = (1, 8, 8)

            class ComponentCoverage(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv = nn.Conv2d(1, 1, 3, padding=2, dilation=2)
                    self.norm = nn.BatchNorm2d(1)
                    self.sigmoid = nn.Sigmoid()
                    self.tanh = nn.Tanh()
                    self.silu = nn.SiLU()
                    self.pool = nn.AvgPool2d((2, 3), stride=(1, 2), padding=(0, 1))
                    self.dropout = nn.Dropout()
                    self.flatten = nn.Flatten()
                    self.classifier = nn.Linear(5, 10)

                def forward(self, value):
                    value = self.norm(self.conv(value))
                    sigmoid = self.sigmoid(value)
                    tanh = self.tanh(value)
                    silu = self.silu(value)
                    value = torch.minimum(torch.maximum(sigmoid, tanh), silu) * silu
                    value = F.pad(value, (1, 1, 1, 1), value=-0.25)
                    value = F.interpolate(value, scale_factor=2, mode="nearest")
                    value = value[:, :, ::2, ::2]
                    value = self.pool(value).sum(dim=2).amax(dim=1)
                    return self.classifier(self.flatten(self.dropout(value)))

            def build_model():
                return ComponentCoverage()
            """,
        )
        assert result.returncode == 0, result.stderr
        graph = validate_network(load_json(output))
        exported = {node["op"] for node in graph["nodes"]}
        expected_fx_operations = {
            "depthwise_conv2d",
            "batch_norm2d",
            "sigmoid",
            "tanh",
            "silu",
            "tensor_mul",
            "tensor_max",
            "tensor_min",
            "pad2d",
            "resize_nearest2d",
            "slice",
            "avg_pool2d",
            "reduce_sum",
            "reduce_max",
            "identity",
        }
        assert expected_fx_operations <= exported, expected_fx_operations - exported
        convolution = next(node for node in graph["nodes"] if node["op"] == "depthwise_conv2d")
        assert convolution["attrs"]["dilation"] == [2, 2]
        pooling = next(node for node in graph["nodes"] if node["op"] == "avg_pool2d")
        assert pooling["attrs"] == {
            "kernel": [2, 3],
            "padding": [0, 1],
            "stride": [1, 2],
        }

    print(
        "schema-v2 compiler tests: PASS "
        f"({len(operations)} opcodes, CNN structural/shared mapping, "
        "DAG/lifetime/manifest rejection)"
    )


if __name__ == "__main__":
    main()
