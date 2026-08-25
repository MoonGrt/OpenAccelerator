#!/usr/bin/env python3
"""Verify committed float and integer artifacts on the complete test split."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


FRAMEWORK_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(FRAMEWORK_ROOT))

from fixed import infer, quantize_images  # noqa: E402
from dataset import load_split  # noqa: E402
from model_io import load_npz  # noqa: E402


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", default="MNIST")
    parser.add_argument("--float-threshold", type=float, required=True)
    parser.add_argument("--quant-threshold", type=float, required=True)
    return parser.parse_args()


def main():
    args = parse_arguments()
    model_source = (
        args.model_dir
        if (args.model_dir / "model.py").is_file()
        else args.model_dir / "src"
    )
    sys.path.insert(0, str(model_source.resolve()))
    from model import build_model

    import torch

    images, labels = load_split(args.data, args.dataset, False)
    model = load_npz(
        build_model(),
        args.model_dir / "params/float_model.npz",
    ).eval()

    predictions = []
    with torch.no_grad():
        for start in range(0, len(images), 256):
            batch = (
                torch.from_numpy(images[start : start + 256].copy())
                .float()
                / 255.0
            )
            predictions.append(model(batch).argmax(1).numpy())
    float_accuracy = float(np.mean(np.concatenate(predictions) == labels))

    logits = infer(
        quantize_images(images),
        args.model_dir / "network.json",
        args.model_dir / "params",
    )
    quantized_accuracy = float(np.mean(logits.argmax(1) == labels))
    manifest = json.loads(
        (args.model_dir / "params/manifest.json").read_text()
    )

    stale_float = abs(manifest["float_test_accuracy"] - float_accuracy) > 1e-12
    stale_int8 = (
        abs(manifest["int8_test_accuracy"] - quantized_accuracy) > 1e-12
    )
    if stale_float or stale_int8:
        raise SystemExit("manifest accuracy is stale")
    if (
        float_accuracy < args.float_threshold
        or quantized_accuracy < args.quant_threshold
    ):
        raise SystemExit("accuracy gate failed")

    print(
        f"{args.model_dir.name}: verify PASS "
        f"float={float_accuracy:.4%} int8={quantized_accuracy:.4%}"
    )


if __name__ == "__main__":
    main()
