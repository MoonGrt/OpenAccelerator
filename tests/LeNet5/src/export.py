#!/usr/bin/env python3
"""Calibrate and export power-of-two int8/int32 LeNet-5 parameters."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from fixed import infer, load_export
from mnist import first_index_per_class, load_split
from model import build_model, load_npz

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sw" / "runtime"))
from config import load_json, network_sha  # noqa: E402


def frac_bits(maximum):
    if maximum <= 0:
        return 7
    return max(0, min(15, int(math.floor(math.log2(127.0 / maximum)))))


def quantize_weight(value, bits):
    return np.clip(np.rint(value * (1 << bits)), -127, 127).astype(np.int8)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/MNIST")
    parser.add_argument("--model", default="params/float_model.npz")
    parser.add_argument("--output", default="params")
    parser.add_argument("--network", default="network.json")
    args = parser.parse_args()

    import torch

    network_digest = network_sha(load_json(Path(args.network)))
    model = load_npz(build_model(), args.model).eval()
    train_images, _ = load_split(args.data, True)
    maxima = np.zeros(4, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(train_images), 256):
            images = torch.from_numpy(train_images[start:start + 256].copy()).float()
            images = images.unsqueeze(1) / 255.0
            _, activations = model(images, return_activations=True)
            for index, activation in enumerate(activations):
                maxima[index] = max(maxima[index], float(activation.max()))

    state = {name: value.detach().cpu().numpy()
             for name, value in model.state_dict().items()}
    weight_names = ("conv1.weight", "conv2.weight", "fc1.weight",
                    "fc2.weight", "fc3.weight")
    bias_names = ("conv1.bias", "conv2.bias", "fc1.bias", "fc2.bias", "fc3.bias")
    weight_fracs = [frac_bits(float(np.abs(state[name]).max())) for name in weight_names]
    activation_fracs = [frac_bits(value) for value in maxima]
    input_fracs = [7] + activation_fracs
    shifts = [input_fracs[i] + weight_fracs[i] - activation_fracs[i]
              for i in range(4)]
    if any(shift < 0 or shift > 63 for shift in shifts):
        raise ValueError(f"unsupported shifts: {shifts}")

    quant_weights = [quantize_weight(state[name], bits)
                     for name, bits in zip(weight_names, weight_fracs)]
    quant_biases = []
    for index, name in enumerate(bias_names):
        scale = 1 << (input_fracs[index] + weight_fracs[index])
        bias = np.rint(state[name] * scale).astype(np.int64)
        if np.any(bias < np.iinfo(np.int32).min) or np.any(bias > np.iinfo(np.int32).max):
            raise OverflowError(f"{name} exceeds int32")
        quant_biases.append(bias.astype("<i4"))

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.concatenate([value.reshape(-1) for value in quant_weights[:2]]).astype(np.int8).tofile(output / "kernels.bin")
    np.concatenate([value.reshape(-1) for value in quant_weights[2:]]).astype(np.int8).tofile(
        output / "weights.bin")
    np.concatenate(quant_biases).astype("<i4").tofile(output / "biases.bin")
    np.asarray(shifts, dtype=np.uint8).tofile(output / "shifts.bin")

    test_images, test_labels = load_split(args.data, False)
    params = load_export(output)
    logits = infer(test_images, params)
    accuracy = float(np.mean(logits.argmax(1) == test_labels))
    float_predictions = []
    with torch.no_grad():
        for start in range(0, len(test_images), 256):
            images = torch.from_numpy(test_images[start:start + 256].copy()).float()
            float_predictions.append(model(images.unsqueeze(1) / 255.0).argmax(1).cpu().numpy())
    float_accuracy = float(np.mean(np.concatenate(float_predictions) == test_labels))
    indices = first_index_per_class(test_labels)
    files = ("float_model.npz", "kernels.bin", "weights.bin", "biases.bin", "shifts.bin")
    manifest = {
        "architecture": "modern-mnist-lenet5-6-16-120-84-10",
        "network_sha256": network_digest,
        "seed": 2026,
        "weight_fraction_bits": weight_fracs,
        "activation_fraction_bits": activation_fracs,
        "shifts": shifts,
        "counts": {"kernels": 2550, "weights": 41640, "biases": 236, "shifts": 4},
        "shapes": {
            "conv1_weight": [6, 1, 5, 5], "conv2_weight": [16, 6, 5, 5],
            "fc1_weight": [120, 256], "fc2_weight": [84, 120],
            "fc3_weight": [10, 84], "biases": [6, 16, 120, 84, 10],
        },
        "storage": {
            "kernels.bin": "signed int8; Conv1 then Conv2; O,I,H,W",
            "weights.bin": "signed int8; FC1,FC2,FC3; output,input",
            "biases.bin": "little-endian signed int32; Conv1,Conv2,FC1,FC2,FC3",
            "shifts.bin": "unsigned 6-bit values stored as bytes; Conv1,Conv2,FC1,FC2",
            "input": "round(pixel*127/255), row-major signed int8 in range 0..127",
        },
        "test_indices": indices,
        "float_test_accuracy": float_accuracy,
        "int8_test_accuracy": accuracy,
        "sha256": {name: digest(output / name) for name in files},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    if accuracy < 0.98:
        raise SystemExit(f"int8 accuracy {accuracy:.4%} is below 98%")
    if float_accuracy < 0.985:
        raise SystemExit(f"float accuracy {float_accuracy:.4%} is below 98.5%")


if __name__ == "__main__":
    main()
