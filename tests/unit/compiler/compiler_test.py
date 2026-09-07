#!/usr/bin/env python3
"""Schema-v2 DAG, structural mapping, and static-arena regression."""

import copy
import hashlib
import importlib.util
import json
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
    parameter_payload_bytes,
    validate_artifacts,
    validate_network,
)
from ir import (  # noqa: E402
    IR_ABI_VERSION,
    OPCODES,
    blocked_matmul_cycles,
    compile_network,
    compiler_report,
    gelu_q4_lut,
    softmax_q7_lut,
    write_ir,
)
from opcodes import OPCODE_ABI_VERSION, OPCODE_NAMES  # noqa: E402
from structure import (  # noqa: E402
    STRUCTURE_ABI_VERSION,
    compile_structure,
    write_structure,
)

MODEL_PATHS = (
    REPOSITORY_ROOT / "tests/cnn/LeNet5/network.json",
    REPOSITORY_ROOT / "tests/cnn/DepthwiseCNN/network.json",
    REPOSITORY_ROOT / "tests/cnn/SqueezeNet/network.json",
    REPOSITORY_ROOT / "tests/cnn/ResidualCNN/network.json",
    REPOSITORY_ROOT / "tests/cnn/MobileNetBlock/network.json",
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
    "rms_norm",
    "rope",
    "embedding",
    "gather",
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
    """Exercise component opcodes that do not require a trained model."""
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
    assert ir["ir_abi_version"] == IR_ABI_VERSION == 10
    assert ir["opcode_abi_version"] == OPCODE_ABI_VERSION == 7
    assert len(ir["nodes"]) == len(config["nodes"])
    assert all(node["opcode"] == OPCODES[node["op"]] for node in ir["nodes"])
    assert ir["activation_arena_words"] <= sum(tensor["elements"] for tensor in ir["tensors"])
    assert all("arena_offset" in tensor for tensor in ir["tensors"])
    tensors = {tensor["id"]: tensor for tensor in ir["tensors"]}
    for node in ir["nodes"]:
        if node["op"] in {"identity", "flatten", "reshape"}:
            assert (
                tensors[node["output"]]["arena_offset"]
                == tensors[node["inputs"][0]]["arena_offset"]
            )
    assert [item["id"] for item in ir["parameter_tensors"]] == list(
        range(len(ir["parameter_tensors"]))
    )


def main():
    subprocess.run(
        [sys.executable, str(REPOSITORY_ROOT / "scripts/generate_opcodes.py"), "--check"],
        check=True,
    )
    schema_root = REPOSITORY_ROOT / "sw/runtime/schema"
    network_schema = json.loads((schema_root / "network-v2.schema.json").read_text())
    opcode_schema = json.loads((schema_root / "opcodes.schema.json").read_text())
    assert network_schema["properties"]["schema_version"]["const"] == 2
    assert opcode_schema["enum"] == list(OPCODE_NAMES)
    assert OPCODE_ABI_VERSION == 7 and IR_ABI_VERSION == 10

    fixture_root = Path(__file__).with_name("fixtures")
    validate_network(load_json(fixture_root / "valid-minimal.json"))
    try:
        validate_network(load_json(fixture_root / "invalid-unknown-op.json"))
    except ConfigError as error:
        assert "bad_node" in str(error) and "must be one of" in str(error)
    else:
        raise AssertionError("invalid opcode fixture unexpectedly accepted")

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
    raw_component_config = load_json(REPOSITORY_ROOT / "tests/unit/component_network/network.json")
    split_node = next(node for node in raw_component_config["nodes"] if node["op"] == "split")
    assert split_node["outputs"] == ["tanh_top", "tanh_rest"]
    component_config = validate_network(raw_component_config)
    check_ir(component_config)
    split_parts = [
        node for node in component_config["nodes"] if node["name"].startswith("split_rows__part")
    ]
    assert [node["output"] for node in split_parts] == ["tanh_top", "tanh_rest"]
    assert all(node["op"] == "slice" for node in split_parts)
    invalid_split = copy.deepcopy(raw_component_config)
    next(node for node in invalid_split["nodes"] if node["op"] == "split")["attrs"][
        "split_sizes"
    ] = [2, 3]
    assert_rejected(invalid_split, "must be positive and sum")
    invalid_split_shape = copy.deepcopy(raw_component_config)
    next(node for node in invalid_split_shape["nodes"] if node["op"] == "split")["output_shapes"][
        0
    ] = [1, 2, 4]
    assert_rejected(invalid_split_shape, "output_shapes[0] expected")
    broadcast_node = next(node for node in component_config["nodes"] if node["name"] == "maximum")
    assert broadcast_node["output_shape"] == [1, 4, 4]
    invalid_broadcast = copy.deepcopy(component_config)
    invalid_broadcast_view = next(
        node for node in invalid_broadcast["nodes"] if node["name"] == "broadcast_view"
    )
    invalid_broadcast_view["attrs"]["shape"] = [2, 2]
    invalid_broadcast_view["output_shape"] = [2, 2]
    assert_rejected(invalid_broadcast, "cannot broadcast")
    embedding_config = validate_network(
        load_json(REPOSITORY_ROOT / "tests/unit/component_network/network_embedding.json")
    )
    check_ir(embedding_config)
    bad_embedding = copy.deepcopy(embedding_config)
    bad_embedding["nodes"][0]["attrs"]["embedding_dim"] = 3
    assert_rejected(bad_embedding, "parameters.weight")
    gather_config = validate_network(
        load_json(REPOSITORY_ROOT / "tests/unit/component_network/network_gather.json")
    )
    check_ir(gather_config)
    bad_gather = copy.deepcopy(gather_config)
    bad_gather["nodes"][4]["attrs"]["axis"] = 1
    assert_rejected(bad_gather, "valid static axis")
    bad_gather_shape = copy.deepcopy(gather_config)
    bad_gather_shape["nodes"][4]["output_shape"] = [3]
    assert_rejected(bad_gather_shape, "output_shape expected")
    text_encoder_config = validate_network(
        load_json(REPOSITORY_ROOT / "tests/unit/component_network/network_text_encoder.json")
    )
    check_ir(text_encoder_config)
    per_channel_config = validate_network(
        load_json(REPOSITORY_ROOT / "tests/unit/component_network/network_per_channel.json")
    )
    check_ir(per_channel_config)
    int4_config = validate_network(
        load_json(REPOSITORY_ROOT / "tests/unit/component_network/network_int4.json")
    )
    int4_ir = compile_network(int4_config)
    int4_weight = int4_ir["parameter_tensors"][0]
    assert int4_weight["dtype"] == "int4"
    assert int4_weight["storage_bits"] == 4
    assert int4_weight["packed_bytes"] == parameter_payload_bytes(int4_weight) == 20
    assert int4_weight["storage_word_offset"] == 0
    assert int4_weight["storage_words"] == 5
    assert int4_ir["parameter_storage_words"] == 15
    assert int4_ir["matrix_weight_width"] == 4
    assert not int4_ir["matrix_sparse_2_of_4"]
    assert parameter_payload_bytes({"dtype": "int4", "count": 3}) == 2
    invalid_int4_bias = copy.deepcopy(int4_config)
    invalid_int4_bias["parameter_tensors"][1]["dtype"] = "int4"
    assert_rejected(invalid_int4_bias, "parameters.bias expects int32-le")

    # Packed int4 is canonical: an odd tensor uses only the final low nibble.
    odd_int4 = copy.deepcopy(int4_config)
    odd_int4["input"]["shape"] = [1, 1, 3]
    odd_int4["nodes"][0]["attrs"]["elements"] = 3
    odd_int4["nodes"][0]["output_shape"] = [3]
    odd_int4["nodes"][1]["attrs"]["out_features"] = 1
    odd_int4["nodes"][1]["output_shape"] = [1]
    odd_int4["output"]["shape"] = [1]
    odd_int4["output"]["classes"] = 1
    odd_int4["parameter_tensors"][0]["shape"] = [1, 3]
    odd_int4["parameter_tensors"][0]["count"] = 3
    odd_int4["parameter_tensors"][1]["shape"] = [1]
    odd_int4["parameter_tensors"][1]["count"] = 1
    odd_int4 = validate_network(odd_int4)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        network_path = root / "network.json"
        params = root / "params"
        params.mkdir()
        network_path.write_text(json.dumps(odd_int4), encoding="utf-8")
        blob = bytes([0x21, 0xF3, 0, 0, 0, 0, 0, 0])
        (params / "parameters.bin").write_bytes(blob)
        manifest = {
            "artifact_schema": 2,
            "network_sha256": network_sha(odd_int4),
            "sha256": {"parameters.bin": hashlib.sha256(blob).hexdigest()},
            "tensors": [
                {**odd_int4["parameter_tensors"][0], "offset_bytes": 0, "byte_size": 2},
                {**odd_int4["parameter_tensors"][1], "offset_bytes": 4, "byte_size": 4},
            ],
        }
        (params / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        try:
            validate_artifacts(network_path, params)
        except ConfigError as error:
            assert "unused high nibble" in str(error)
        else:
            raise AssertionError("non-canonical odd int4 tail unexpectedly accepted")

    sparse_config = validate_network(
        load_json(REPOSITORY_ROOT / "tests/unit/component_network/network_sparse2of4.json")
    )
    sparse_ir = compile_network(sparse_config)
    sparse_weight = sparse_ir["parameter_tensors"][0]
    assert sparse_weight["dtype"] == "sparse2of4-int8"
    assert sparse_weight["storage_bits"] == 6
    assert sparse_weight["packed_bytes"] == parameter_payload_bytes(sparse_weight) == 30
    assert sparse_weight["storage_word_offset"] == 0
    assert sparse_weight["storage_words"] == 10
    assert sparse_ir["parameter_storage_words"] == 20
    assert sparse_ir["matrix_weight_width"] == 8
    assert sparse_ir["matrix_sparse_2_of_4"]

    invalid_sparse_reduction = copy.deepcopy(sparse_config)
    invalid_sparse_reduction["input"]["shape"] = [1, 1, 3]
    invalid_sparse_reduction["nodes"][0]["attrs"]["elements"] = 3
    invalid_sparse_reduction["nodes"][0]["output_shape"] = [3]
    invalid_sparse_reduction["parameter_tensors"][0]["shape"] = [10, 3]
    invalid_sparse_reduction["parameter_tensors"][0]["count"] = 30
    assert_rejected(invalid_sparse_reduction, "reduction dimension must be divisible by four")

    # Every 2:4 group is two non-zero int8 values followed by a canonical
    # position pattern in the range 0..5. Reject malformed packed artifacts
    # before RTL generation or parameter streaming begins.
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        network_path = root / "network.json"
        params = root / "params"
        params.mkdir()
        network_path.write_text(json.dumps(sparse_config), encoding="utf-8")

        def write_sparse_artifact(payload: bytes) -> None:
            padding = bytes(2)
            biases = bytes(40)
            blob = payload + padding + biases
            (params / "parameters.bin").write_bytes(blob)
            manifest = {
                "artifact_schema": 2,
                "network_sha256": network_sha(sparse_config),
                "sha256": {"parameters.bin": hashlib.sha256(blob).hexdigest()},
                "tensors": [
                    {
                        **sparse_config["parameter_tensors"][0],
                        "offset_bytes": 0,
                        "byte_size": 30,
                    },
                    {
                        **sparse_config["parameter_tensors"][1],
                        "offset_bytes": 32,
                        "byte_size": 40,
                    },
                ],
            }
            (params / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        valid_payload = bytearray()
        for group in range(10):
            valid_payload.extend((group + 1, group + 2, group % 6))
        write_sparse_artifact(bytes(valid_payload))
        validate_artifacts(network_path, params)

        invalid_pattern = bytearray(valid_payload)
        invalid_pattern[2] = 6
        write_sparse_artifact(bytes(invalid_pattern))
        try:
            validate_artifacts(network_path, params)
        except ConfigError as error:
            assert "invalid sparse2of4 pattern" in str(error)
        else:
            raise AssertionError("invalid sparse2of4 pattern unexpectedly accepted")

        zero_value = bytearray(valid_payload)
        zero_value[0] = 0
        write_sparse_artifact(bytes(zero_value))
        try:
            validate_artifacts(network_path, params)
        except ConfigError as error:
            assert "stored values must both be non-zero" in str(error)
        else:
            raise AssertionError("zero-valued sparse2of4 entry unexpectedly accepted")

    per_channel_report = compiler_report(compile_network(per_channel_config))
    assert per_channel_report["report_version"] == 2
    assert per_channel_report["summary"]["macs"] == 60
    assert per_channel_report["summary"]["arena_writes"] == 16
    assert all(
        {
            "macs",
            "mac_utilization_ppm",
            "arithmetic_operations",
            "arena_reads",
            "arena_writes",
            "parameter_reads",
            "estimated_cycles",
        }
        == set(node["profile"])
        for node in per_channel_report["nodes"]
    )

    missing_channel_shift = copy.deepcopy(per_channel_config)
    del missing_channel_shift["nodes"][0]["attrs"]["shifts"]
    assert_rejected(missing_channel_shift, "requires multipliers and shifts")

    invalid_channel_axis = copy.deepcopy(per_channel_config)
    invalid_channel_axis["nodes"][0]["attrs"]["axis"] = 3
    assert_rejected(invalid_channel_axis, ".axis is invalid")

    invalid_channel_parameter = copy.deepcopy(per_channel_config)
    invalid_channel_parameter["parameter_tensors"][0]["dtype"] = "int8"
    assert_rejected(invalid_channel_parameter, ".multipliers")

    unsupported_channel_node = copy.deepcopy(per_channel_config)
    unsupported_channel_node["nodes"][0]["op"] = "identity"
    unsupported_channel_node["nodes"][0]["requantize"] = unsupported_channel_node["nodes"][0][
        "attrs"
    ]
    unsupported_channel_node["nodes"][0]["attrs"] = {}
    assert_rejected(unsupported_channel_node, "per-channel requantize is supported")

    rope_config = load_json(fixture_root / "valid-minimal.json")
    rope_config["name"] = "RoPEValidation"
    rope_config["input"]["shape"] = [1, 1, 4]
    rope_config["nodes"][0]["attrs"]["shape"] = [4]
    rope_config["nodes"][0]["output_shape"] = [4]
    rope_config["nodes"][1]["inputs"] = ["rotated"]
    rope_config["parameter_tensors"][0]["shape"] = [2, 4]
    rope_config["parameter_tensors"][0]["count"] = 8
    rope_config["parameter_tensors"].extend(
        [
            {"id": 2, "name": "rope.cosine", "dtype": "int32-le", "shape": [2], "count": 2},
            {"id": 3, "name": "rope.sine", "dtype": "int32-le", "shape": [2], "count": 2},
        ]
    )
    rope_config["nodes"].insert(
        1,
        {
            "name": "rope",
            "op": "rope",
            "inputs": ["flat"],
            "output": "rotated",
            "output_shape": [4],
            "output_dtype": "int8",
            "output_frac_bits": 7,
            "attrs": {"coefficient_fraction_bits": 14},
            "parameters": {"cosine": 2, "sine": 3},
        },
    )
    validate_network(rope_config)
    odd_rope = copy.deepcopy(rope_config)
    odd_rope["input"]["shape"] = [1, 1, 3]
    odd_rope["nodes"][0]["attrs"]["shape"] = [3]
    odd_rope["nodes"][0]["output_shape"] = [3]
    odd_rope["nodes"][1]["output_shape"] = [3]
    odd_rope["parameter_tensors"][0]["shape"] = [2, 3]
    odd_rope["parameter_tensors"][0]["count"] = 6
    odd_rope["parameter_tensors"][2]["shape"] = [1]
    odd_rope["parameter_tensors"][2]["count"] = 1
    odd_rope["parameter_tensors"][3]["shape"] = [1]
    odd_rope["parameter_tensors"][3]["count"] = 1
    assert_rejected(odd_rope, "even last dimension")
    missing_rope_parameter = copy.deepcopy(rope_config)
    del missing_rope_parameter["nodes"][1]["parameters"]["sine"]
    assert_rejected(missing_rope_parameter, "parameters.sine")

    operations = {
        node["op"]
        for config in (
            *configs,
            fixture,
            coverage,
            extended_coverage,
            component_config,
            embedding_config,
            gather_config,
            text_encoder_config,
            per_channel_config,
        )
        for node in config["nodes"]
    }
    assert REQUIRED_OPERATIONS <= operations, REQUIRED_OPERATIONS - operations
    for config in configs:
        check_ir(config)
        first_ir = compile_network(config)
        second_ir = compile_network(copy.deepcopy(config))
        assert first_ir == second_ir
        assert compiler_report(first_ir) == compiler_report(second_ir)
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "first.json"
            second = Path(temporary) / "second.json"
            write_ir(first, first_ir)
            write_ir(second, second_ir)
            assert first.read_bytes() == second.read_bytes()

    cnn_configs = configs[:3]
    for config in cnn_configs:
        ir = compile_network(config)
        structural = compile_structure(ir, "structural")
        shared = compile_structure(ir, "shared")
        assert structural["structure_abi_version"] == STRUCTURE_ABI_VERSION == 9
        assert structural["conv_mac_lanes"] == 1
        assert structural["depthwise_channel_lanes"] == 1
        assert len(structural["nodes"]) == len(ir["nodes"])
        assert not structural["shared_engines"]
        assert len({node["instance"] for node in structural["nodes"]}) == len(ir["nodes"])
        assert all(
            node["instance"].startswith(f"u_n{node['index']:02d}_") for node in structural["nodes"]
        )
        assert all(node["component"].endswith(("Node", "View")) for node in structural["nodes"])
        expected_families = {node["family"] for node in shared["nodes"] if node["family"] != "view"}
        assert {engine["family"] for engine in shared["shared_engines"]} == expected_families
        assert len(shared["shared_engines"]) == len(expected_families)
        assert all(engine["component"].endswith("Node") for engine in shared["shared_engines"])
        for buffer in structural["buffers"]:
            assert buffer["read_ports"] == max(1, len(buffer["readers"]))

        for fusion in structural["fusions"]:
            producer = structural["nodes"][fusion["producer"]]
            activation = structural["nodes"][fusion["activation"]]
            assert producer["fused_child"] == activation["index"]
            assert producer["fused_activation"] > 0
            assert producer["output_base"] == activation["output_base"]
            assert activation["family"] == "view"
            assert activation["execution_opcode"] == OPCODES["identity"]
            assert (
                structural["tensor_storage"][str(producer["output"])]
                == structural["tensor_storage"][str(activation["output"])]
            )
            assert all(buffer["tensor"] != producer["output"] for buffer in structural["buffers"])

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
        dispatcher = (backend_root / "src/main/scala/accel/NetworkDispatcher.scala").read_text()
        coordinate_decoder = (
            backend_root / "src/main/scala/memory/local/TensorCoordinateDecoder.scala"
        ).read_text()
        spatial_address = (
            backend_root / "src/main/scala/memory/local/SpatialWindowAddressGenerator.scala"
        ).read_text()
        reduction_address = (
            backend_root / "src/main/scala/memory/local/ReductionAddressGenerator.scala"
        ).read_text()
        transform_address = (
            backend_root / "src/main/scala/memory/local/TensorTransformAddressGenerator.scala"
        ).read_text()
        matrix_address = (
            backend_root / "src/main/scala/memory/local/MatrixAddressGenerator.scala"
        ).read_text()
        execution_counter = (
            backend_root / "src/main/scala/accel/ExecutionCounter.scala"
        ).read_text()
        matmul_node = (
            backend_root / "src/main/scala/operators/matrix/MatMulNode.scala"
        ).read_text()
        assert "CnnStructure.load" in generator
        assert 'network_structure.json"), ir' in generator
        assert "new CnnMappedNetwork(" in generator
        assert "depthwiseChannelLanes" in generator
        assert "new OpenAccelNetwork(ir, Some(structure))" not in generator
        assert "scala.sys.process" not in generator
        assert "NetworkDescriptor.emit" not in network
        assert "Option[CnnStructure]" not in network
        assert "structuralMapping" not in network
        assert "sharedInstance" not in network
        assert "new NetworkDispatcher" in network
        assert "new TensorCoordinateDecoder" in network
        assert "new SpatialWindowAddressGenerator" in network
        assert "new ReductionAddressGenerator" in network
        assert "new TensorTransformAddressGenerator" in network
        assert "new MatrixAddressGenerator" in network
        assert "new ExecutionCounter" in network
        assert "new MatMulNode" in network
        assert "inlineMacNext" not in network
        assert "Classifies an IR opcode" in dispatcher
        assert "row-major linear tensor index" in coordinate_decoder
        assert "iterative convolution and pooling" in spatial_address
        assert "arbitrary-axis reductions" in reduction_address
        assert "static tensor-layout transformations" in transform_address
        assert "Linear or MatMul output element" in matrix_address
        assert "executor counters" in execution_counter
        assert "generic MatMul scheduler" in matmul_node

    # The generic SystemVerilog controller must use the standalone activation
    # arena.  Keeping this guard prevents the old inline register array from
    # silently returning during later scheduler refactors.
    verilog_root = REPOSITORY_ROOT / "hw/verilog"
    verilog_network = (
        verilog_root / "src/main/systemverilog/accel/OpenAccelNetwork.sv"
    ).read_text()
    verilog_makefile = (verilog_root / "Makefile").read_text()
    assert "TensorArena #(" in verilog_network
    assert "NetworkDispatcher network_dispatcher" in verilog_network
    assert "TensorCoordinateDecoder output_coordinate_decoder" in verilog_network
    assert "SpatialWindowAddressGenerator spatial_window_address_generator" in verilog_network
    assert "ReductionAddressGenerator reduction_address_generator" in verilog_network
    assert "TensorTransformAddressGenerator tensor_transform_address_generator" in verilog_network
    assert "MatrixAddressGenerator matrix_a_address_generator" in verilog_network
    assert "MatrixAddressGenerator matrix_b_address_generator" in verilog_network
    assert "ExecutionCounter execution_counter" in verilog_network
    assert "decode_flat" not in verilog_network
    assert "flat4" not in verilog_network
    assert "arena[" not in verilog_network
    assert "S_FLUSH" in verilog_network
    assert "memory/local/TensorArena.sv" in verilog_makefile
    assert "memory/local/TensorCoordinateDecoder.sv" in verilog_makefile
    assert "memory/local/SpatialWindowAddressGenerator.sv" in verilog_makefile
    assert "memory/local/ReductionAddressGenerator.sv" in verilog_makefile
    assert "memory/local/TensorTransformAddressGenerator.sv" in verilog_makefile
    assert "memory/local/MatrixAddressGenerator.sv" in verilog_makefile
    assert "accel/ExecutionCounter.sv" in verilog_makefile

    runtime_makefile = (REPOSITORY_ROOT / "sw/Makefile").read_text()
    scala_makefile = (REPOSITORY_ROOT / "hw/common/scala-backend.mk").read_text()
    assert "ReductionAddressGenerator.sv" in runtime_makefile
    assert "ReductionAddressGenerator.scala" in runtime_makefile
    assert "ReductionAddressGenerator.scala" in scala_makefile
    assert "TensorTransformAddressGenerator.sv" in runtime_makefile
    assert "TensorTransformAddressGenerator.scala" in runtime_makefile
    assert "MatrixAddressGenerator.sv" in runtime_makefile
    assert "MatrixAddressGenerator.scala" in runtime_makefile
    assert "ExecutionCounter.sv" in runtime_makefile
    assert "ExecutionCounter.scala" in runtime_makefile
    assert "TensorTransformAddressGenerator.scala" in scala_makefile
    assert "MatrixAddressGenerator.scala" in scala_makefile
    assert "ExecutionCounter.scala" in scala_makefile
    assert "accel/NetworkDispatcher.sv" in verilog_makefile

    # The hand-written SystemVerilog backend retains its native structural
    # emitter; it must still preserve stable node/shared-engine hierarchy.
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        int4_ir["network_array"] = {"rows": 4, "cols": 4, "max_k": 32}
        int4_ir_path = directory / "int4_network_ir.json"
        write_ir(int4_ir_path, int4_ir)
        descriptor = directory / "OpenAccelDescriptorPkg.sv"
        subprocess.run(
            [
                sys.executable,
                str(REPOSITORY_ROOT / "hw/verilog/scripts/emit_network.py"),
                "--ir",
                str(int4_ir_path),
                "--output",
                str(descriptor),
            ],
            check=True,
        )
        assert "OA_MATRIX_WEIGHT_WIDTH=4" in descriptor.read_text()

        for mapping in ("structural", "shared"):
            structure = compile_structure(int4_ir, mapping)
            int4_structure_path = directory / f"int4-{mapping}-structure.json"
            write_structure(int4_structure_path, structure)
            output = directory / f"int4-verilog-{mapping}.sv"
            subprocess.run(
                [
                    sys.executable,
                    str(REPOSITORY_ROOT / "hw/verilog/scripts/emit_cnn.py"),
                    "--ir",
                    str(int4_ir_path),
                    "--structure",
                    str(int4_structure_path),
                    "--output",
                    str(output),
                ],
                check=True,
            )
            assert ".WEIGHT_WIDTH(4)" in output.read_text()

        squeeze_ir = compile_network(configs_by_name["SqueezeNet"])
        squeeze_ir["network_array"] = {"rows": 4, "cols": 4, "max_k": 32}
        ir_path = directory / "network_ir.json"
        write_ir(ir_path, squeeze_ir)
        for mapping in ("structural", "shared"):
            structure = compile_structure(squeeze_ir, mapping)
            write_structure(directory / "network_structure.json", structure)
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
                for engine in structure["shared_engines"]:
                    assert engine["instance"] in rtl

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
    assert_rejected(broken, "cannot broadcast")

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

    # The normal compiler/IR regression deliberately has no PyTorch dependency.
    # FX exporter coverage is exercised when a development or training
    # environment provides PyTorch, but must not make lightweight CI fail.
    if importlib.util.find_spec("torch") is None:
        print("PyTorch FX exporter tests: SKIP (torch is not installed)")
        print(
            "schema-v2 compiler tests: PASS "
            f"({len(OPCODE_NAMES)} registered opcodes, CNN structural/shared mapping, "
            "DAG/lifetime/manifest rejection)"
        )
        return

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
        f"({len(OPCODE_NAMES)} registered opcodes, CNN structural/shared mapping, "
        "DAG/lifetime/manifest rejection)"
    )


if __name__ == "__main__":
    main()
