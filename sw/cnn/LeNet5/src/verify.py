#!/usr/bin/env python3
"""Verify float and exported fixed-point LeNet-5 on the full MNIST test set."""

import argparse
import json
from pathlib import Path

import numpy as np

from fixed import infer, load_export
from mnist import load_split
from model import build_model, load_npz


def confusion(labels, predictions):
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/MNIST")
    parser.add_argument("--params", default="params")
    parser.add_argument("--report", default="build/verification.json")
    args = parser.parse_args()

    import torch

    images, labels = load_split(args.data, False)
    model = load_npz(build_model(), Path(args.params) / "float_model.npz").eval()
    float_predictions = []
    with torch.no_grad():
        for start in range(0, len(images), 256):
            value = torch.from_numpy(images[start:start + 256].copy()).float().unsqueeze(1) / 255.0
            float_predictions.append(model(value).argmax(1).cpu().numpy())
    float_predictions = np.concatenate(float_predictions)
    fixed_logits = infer(images, load_export(args.params))
    fixed_predictions = fixed_logits.argmax(1)
    report = {
        "samples": int(len(labels)),
        "float_accuracy": float(np.mean(float_predictions == labels)),
        "int8_accuracy": float(np.mean(fixed_predictions == labels)),
        "float_confusion": confusion(labels, float_predictions),
        "int8_confusion": confusion(labels, fixed_predictions),
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["float_accuracy"] < 0.985 or report["int8_accuracy"] < 0.98:
        raise SystemExit("LeNet-5 accuracy threshold not met")


if __name__ == "__main__":
    main()
