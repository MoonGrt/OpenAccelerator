#!/usr/bin/env python3
"""Create deterministic raw int8 inputs and OAO1 expected results."""

import argparse
import struct
from pathlib import Path

import numpy as np

from fixed import infer, load_export, quantize_images
from mnist import first_index_per_class, load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/MNIST")
    parser.add_argument("--params", default="params")
    parser.add_argument("--input", default="build/inputs.i8")
    parser.add_argument("--expected", default="build/expected.bin")
    args = parser.parse_args()
    images, labels = load_split(args.data, False)
    indices = first_index_per_class(labels)
    selected = images[indices]
    logits = infer(selected, load_export(args.params))
    predictions = logits.argmax(axis=1)
    expected_labels = np.arange(10)
    if not np.array_equal(predictions, expected_labels):
        raise SystemExit(f"fixed model did not recognize the selected samples: {predictions.tolist()}")
    input_path = Path(args.input)
    expected_path = Path(args.expected)
    input_path.parent.mkdir(parents=True, exist_ok=True)
    expected_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_images(selected).reshape(-1).tofile(input_path)
    with expected_path.open("wb") as output:
        output.write(b"OAO1")
        output.write(struct.pack("<II", len(selected), logits.shape[1]))
        for values, predicted in zip(logits, predictions):
            output.write(values.astype("<i4", copy=False).tobytes())
            output.write(struct.pack("<HH", int(predicted), 0))
    print(f"LeNet5 vectors: {len(selected)} samples -> {input_path}, {expected_path}")


if __name__ == "__main__":
    main()
