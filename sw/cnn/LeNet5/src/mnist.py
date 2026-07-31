#!/usr/bin/env python3
"""Minimal, dependency-free MNIST IDX reader."""

import struct
from pathlib import Path

import numpy as np


def load_images(path):
    raw = Path(path).read_bytes()
    magic, count, rows, cols = struct.unpack_from(">IIII", raw)
    if magic != 2051 or len(raw) != 16 + count * rows * cols:
        raise ValueError(f"invalid MNIST image file: {path}")
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows, cols)


def load_labels(path):
    raw = Path(path).read_bytes()
    magic, count = struct.unpack_from(">II", raw)
    if magic != 2049 or len(raw) != 8 + count:
        raise ValueError(f"invalid MNIST label file: {path}")
    return np.frombuffer(raw, dtype=np.uint8, offset=8).copy()


def load_split(root, train):
    root = Path(root)
    prefix = "train" if train else "t10k"
    images = load_images(root / f"{prefix}-images.idx3-ubyte")
    labels = load_labels(root / f"{prefix}-labels.idx1-ubyte")
    if len(images) != len(labels):
        raise ValueError("MNIST image/label count mismatch")
    return images, labels


def first_index_per_class(labels):
    indices = []
    for label in range(10):
        found = np.flatnonzero(labels == label)
        if not len(found):
            raise ValueError(f"MNIST has no sample for label {label}")
        indices.append(int(found[0]))
    return indices
