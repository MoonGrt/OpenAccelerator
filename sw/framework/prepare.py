#!/usr/bin/env python3
"""Create ten deterministic dataset inputs and exact OAO1 golden results."""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np


FRAMEWORK_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(FRAMEWORK_ROOT))

from fixed import infer, quantize_images  # noqa: E402
from dataset import first_index_per_class, load_split  # noqa: E402


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", default="MNIST")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    return parser.parse_args()


def write_expected(path, logits, predictions):
    """Write logits and classes using the stable OAO1 result format."""
    with path.open("wb") as output:
        output.write(b"OAO1")
        output.write(struct.pack("<II", len(logits), logits.shape[1]))
        for values, predicted in zip(logits, predictions):
            output.write(values.astype("<i4").tobytes())
            output.write(struct.pack("<HH", int(predicted), 0))


def main():
    args = parse_arguments()
    images, labels = load_split(args.data, args.dataset, False)
    indices = first_index_per_class(labels)
    selected_images = images[indices]
    quantized_images = quantize_images(selected_images)
    logits = infer(quantized_images, args.network, args.params)
    predictions = logits.argmax(1)

    args.input.parent.mkdir(parents=True, exist_ok=True)
    args.expected.parent.mkdir(parents=True, exist_ok=True)
    quantized_images.reshape(-1).tofile(args.input)
    write_expected(args.expected, logits, predictions)

    correct = int(np.sum(predictions == np.arange(10)))
    print(
        f"{args.network.parent.name}: prepared {len(selected_images)} exact samples "
        f"({correct}/10 classified correctly)"
    )


if __name__ == "__main__":
    main()
