#!/usr/bin/env python3
"""Export one schema-v2 model as an aligned, self-describing parameter blob."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

FRAMEWORK_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = FRAMEWORK_ROOT.parents[1]
sys.path[:0] = [
    str(FRAMEWORK_ROOT),
    str(REPOSITORY_ROOT / "sw/runtime"),
]

from config import (  # noqa: E402
    load_json,
    network_sha,
    validate_artifacts,
    validate_network,
)
from dataset import first_index_per_class, load_split  # noqa: E402
from fixed import infer, load_parameters, quantize_images  # noqa: E402
from model_io import load_npz  # noqa: E402

PARAMETER_DTYPES = {
    "int8": np.int8,
    "uint8": np.uint8,
    "int32-le": np.dtype("<i4"),
}
WEIGHTED_OPERATIONS = {
    "conv2d",
    "depthwise_conv2d",
    "pointwise_conv2d",
    "linear",
}


def fraction_bits(maximum: float, quantized_maximum: int = 127) -> int:
    if maximum <= 0:
        return 7
    return max(0, min(15, int(math.floor(math.log2(quantized_maximum / maximum)))))


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def quantize_symmetric(value, bits, quantized_maximum=127):
    scaled = np.rint(value * (1 << bits))
    return np.clip(scaled, -quantized_maximum, quantized_maximum).astype(np.int8)


def pack_int4(value) -> bytes:
    """Pack signed int4 values low-nibble first with canonical zero tail padding."""
    flattened = np.asarray(value, dtype=np.int8).reshape(-1)
    if np.any(flattened < -8) or np.any(flattened > 7):
        raise ValueError("int4 parameter contains a value outside -8..7")
    packed = np.zeros((flattened.size + 1) // 2, dtype=np.uint8)
    packed |= (flattened[0::2].astype(np.uint8) & 0x0F)
    if flattened.size > 1:
        packed[: flattened[1::2].size] |= (flattened[1::2].astype(np.uint8) & 0x0F) << 4
    return packed.tobytes()


SPARSE_2OF4_PATTERNS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def sparsify_2of4(value) -> np.ndarray:
    """Keep the two largest magnitudes per reduction group, ties by lower index."""
    source = np.asarray(value, dtype=np.int8)
    groups = source.reshape(source.shape[0], -1, 4)
    sparse = np.zeros_like(groups)
    for output in range(groups.shape[0]):
        for group in range(groups.shape[1]):
            selected = np.argsort(-np.abs(groups[output, group].astype(np.int16)), kind="stable")[:2]
            sparse[output, group, selected] = groups[output, group, selected]
            if np.any(sparse[output, group, selected] == 0):
                raise ValueError("sparse2of4 quantization selected a zero stored value")
    return sparse.reshape(source.shape)


def pack_sparse_2of4(value) -> bytes:
    """Encode each dense four-value group as two values plus a canonical pattern."""
    groups = np.asarray(value, dtype=np.int8).reshape(-1, 4)
    payload = bytearray()
    pattern_codes = {positions: code for code, positions in enumerate(SPARSE_2OF4_PATTERNS)}
    for group in groups:
        positions = tuple(int(index) for index in np.flatnonzero(group))
        if positions not in pattern_codes:
            raise ValueError(f"sparse2of4 group must contain exactly two non-zero values: {group}")
        payload.extend((int(group[positions[0]]) & 0xFF, int(group[positions[1]]) & 0xFF))
        payload.append(pattern_codes[positions])
    return bytes(payload)


def round_away(value):
    """Round real values to nearest integers, with ties away from zero."""
    source = np.asarray(value, dtype=np.float64)
    return np.where(source < 0, np.ceil(source - 0.5), np.floor(source + 0.5))


def quantize_batch_norm(node, specifications, state, input_fraction_bits):
    """Fold inference BatchNorm statistics into integer affine parameters."""
    bindings = node["parameters"]
    multiplier_spec = specifications[bindings["multiplier"]]
    suffix = ".integer_multiplier"
    if not multiplier_spec["name"].endswith(suffix):
        raise ValueError(f"invalid BatchNorm parameter name {multiplier_spec['name']}")
    prefix = multiplier_spec["name"][: -len(suffix)]
    mean = np.asarray(state[prefix + ".running_mean"], dtype=np.float64)
    variance = np.asarray(state[prefix + ".running_var"], dtype=np.float64)
    gamma = np.asarray(state.get(prefix + ".weight", np.ones_like(mean)), dtype=np.float64)
    beta = np.asarray(state.get(prefix + ".bias", np.zeros_like(mean)), dtype=np.float64)
    scale = gamma / np.sqrt(variance + float(node["attrs"]["source_epsilon"]))
    offset = beta - scale * mean

    multipliers = np.empty_like(mean, dtype=np.int64)
    biases = np.empty_like(mean, dtype=np.int64)
    shifts = np.empty_like(mean, dtype=np.uint8)
    for channel, (channel_scale, channel_offset) in enumerate(zip(scale, offset)):
        for shift in range(24, -1, -1):
            multiplier = int(round_away(channel_scale * (1 << shift)))
            bias = int(round_away(channel_offset * (1 << (input_fraction_bits + shift))))
            if (
                np.iinfo(np.int32).min <= multiplier <= np.iinfo(np.int32).max
                and np.iinfo(np.int32).min <= bias <= np.iinfo(np.int32).max
            ):
                multipliers[channel] = multiplier
                biases[channel] = bias
                shifts[channel] = shift
                break
        else:
            raise OverflowError(f"BatchNorm channel {channel} cannot be represented as int32")
    return {
        bindings["multiplier"]: multipliers.astype("<i4"),
        bindings["bias"]: biases.astype("<i4"),
        bindings["shift"]: shifts,
    }


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", default="MNIST")
    parser.add_argument("--network", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--float-threshold", type=float, required=True)
    parser.add_argument("--quant-threshold", type=float, required=True)
    return parser.parse_args()


def load_model_definition(model_dir: Path):
    source = model_dir if (model_dir / "model.py").is_file() else model_dir / "src"
    sys.path.insert(0, str(source))
    from model import MODEL_NAME, build_model

    return MODEL_NAME, build_model


def parameter_owners(config):
    owners = {}
    for node in config["nodes"]:
        for role, parameter_id in node.get("parameters", {}).items():
            owners[parameter_id] = (node, role)
        shift_id = node.get("requantize", {}).get("shift")
        if shift_id is not None:
            owners[shift_id] = (node, "shift")
    return owners


def quantize_parameters(config, state):
    specifications = {item["id"]: item for item in config["parameter_tensors"]}
    owners = parameter_owners(config)
    tensor_fraction_bits = {"input": 7}
    for node in config["nodes"]:
        tensor_fraction_bits[node["output"]] = node.get("output_frac_bits")

    values = {}
    weight_fraction_bits = {}

    for node in config["nodes"]:
        if node["op"] == "batch_norm2d":
            input_bits = tensor_fraction_bits[node["inputs"][0]]
            values.update(quantize_batch_norm(node, specifications, state, input_bits))

    # A weight tensor establishes the scale later used by its bias and shift.
    for parameter_id, specification in specifications.items():
        owner = owners.get(parameter_id)
        if owner is None or owner[1] != "weight":
            continue
        raw = state[specification["name"]]
        int4 = specification["dtype"] == "int4"
        maximum = 7 if int4 else 127
        bits = fraction_bits(float(np.abs(raw).max()), maximum)
        values[parameter_id] = quantize_symmetric(raw, bits, maximum)
        if specification["dtype"] == "sparse2of4-int8":
            values[parameter_id] = sparsify_2of4(values[parameter_id])
        weight_fraction_bits[owner[0]["name"]] = bits

    for parameter_id, specification in specifications.items():
        if parameter_id in values:
            continue

        owner = owners.get(parameter_id)
        name = specification["name"]
        if owner is not None and owner[1] == "bias" and owner[0]["op"] in WEIGHTED_OPERATIONS:
            node = owner[0]
            input_bits = tensor_fraction_bits[node["inputs"][0]]
            weight_bits = weight_fraction_bits[node["name"]]
            quantized = np.rint(state[name] * (1 << (input_bits + weight_bits))).astype(np.int64)
            if np.any(quantized < np.iinfo(np.int32).min) or np.any(
                quantized > np.iinfo(np.int32).max
            ):
                raise OverflowError(f"{name} exceeds int32")
            values[parameter_id] = quantized.astype("<i4")
        elif owner is not None and owner[1] == "shift":
            node = owner[0]
            shift = (
                tensor_fraction_bits[node["inputs"][0]]
                + weight_fraction_bits[node["name"]]
                - node["output_frac_bits"]
            )
            if not 0 <= shift <= 63:
                raise ValueError(f"unsupported shift {shift} for {node['name']}")
            values[parameter_id] = np.asarray([shift], dtype=np.uint8)
        elif owner is not None and owner[1] == "gamma":
            values[parameter_id] = quantize_symmetric(state[name], 6)
        elif owner is not None and owner[1] in {"beta", "value"}:
            values[parameter_id] = np.clip(
                np.rint(state[name] * 16),
                -128,
                127,
            ).astype(np.int8)
        elif specification["dtype"] == "uint8":
            raise ValueError(f"unbound uint8 tensor {name}")
        elif specification["dtype"] == "int32-le":
            values[parameter_id] = np.rint(state[name]).astype("<i4")
        else:
            values[parameter_id] = quantize_symmetric(state[name], 4)

        values[parameter_id] = values[parameter_id].reshape(specification["shape"])

    return specifications, values


def build_parameter_blob(specifications, values):
    blob = bytearray()
    records = []
    for parameter_id in range(len(specifications)):
        specification = specifications[parameter_id]
        while len(blob) % 4:
            blob.append(0)

        offset = len(blob)
        if specification["dtype"] == "int4":
            payload = pack_int4(values[parameter_id])
        elif specification["dtype"] == "sparse2of4-int8":
            payload = pack_sparse_2of4(values[parameter_id])
        else:
            dtype = PARAMETER_DTYPES[specification["dtype"]]
            payload = np.asarray(values[parameter_id], dtype=dtype).reshape(-1).tobytes()
        blob.extend(payload)
        records.append(
            {
                **specification,
                "offset_bytes": offset,
                "byte_size": len(payload),
            }
        )
    return blob, records


def floating_accuracy(model, images, labels, torch):
    predictions = []
    with torch.no_grad():
        for start in range(0, len(images), 256):
            batch = torch.from_numpy(images[start : start + 256].copy()).float() / 255
            predictions.append(model(batch).argmax(1).cpu().numpy())
    return float(np.mean(np.concatenate(predictions) == labels))


def main():
    args = parse_arguments()
    model_dir = args.model_dir.resolve()
    network_path = args.network or model_dir / "network.json"
    model_path = args.model or model_dir / "params/float_model.npz"
    output = args.output or model_dir / "params"
    model_name, build_model = load_model_definition(model_dir)

    import torch

    config = validate_network(load_json(network_path))
    if config["schema_version"] != 2:
        raise SystemExit("export requires a schema-v2 network configuration")

    model = load_npz(build_model(), model_path).eval()
    state = {name: value.detach().cpu().numpy() for name, value in model.state_dict().items()}
    specifications, values = quantize_parameters(config, state)
    blob, records = build_parameter_blob(specifications, values)

    output.mkdir(parents=True, exist_ok=True)
    (output / "parameters.bin").write_bytes(blob)

    images, labels = load_split(args.data, args.dataset, False)
    quantized_images = quantize_images(images)
    manifest = {
        "artifact_schema": 2,
        "schema_version": 2,
        "architecture": model_name,
        "network_sha256": network_sha(config),
        "seed": 2026,
        "file": "parameters.bin",
        "byte_size": len(blob),
        "sha256": {
            "parameters.bin": digest_bytes(blob),
            "float_model.npz": digest_bytes(model_path.read_bytes()),
        },
        "tensors": records,
        "test_indices": first_index_per_class(labels),
        "quantization": {
            "input_fraction_bits": 7,
            "activation_fraction_bits": 4,
            "round": "nearest_away",
            "softmax": "q0.7-exp-lut",
            "layer_norm_gamma_fraction_bits": 6,
        },
    }

    # Write a provisional manifest so the common loader can consume the blob.
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    parameters = load_parameters(config, output)
    logits = infer(quantized_images, config, parameters)
    quantized_accuracy = float(np.mean(logits.argmax(1) == labels))
    float_accuracy = floating_accuracy(model, images, labels, torch)

    manifest["float_test_accuracy"] = float_accuracy
    manifest["int8_test_accuracy"] = quantized_accuracy
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    validate_artifacts(network_path, output)

    print(
        f"{model_name}: float={float_accuracy:.4%} "
        f"int8={quantized_accuracy:.4%} blob={len(blob)} bytes"
    )
    if float_accuracy < args.float_threshold:
        raise SystemExit(f"float accuracy below {args.float_threshold:.2%}")
    if quantized_accuracy < args.quant_threshold:
        raise SystemExit(f"PTQ accuracy below {args.quant_threshold:.2%}; QAT is required")


if __name__ == "__main__":
    main()
