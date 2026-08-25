#!/usr/bin/env python3
"""Common dataset metadata and safe loaders for network tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import cifar10
import mnist


DATASETS = {
    "MNIST": {
        "input_shape": (1, 28, 28),
        "train_files": (
            "train-images.idx3-ubyte",
            "train-labels.idx1-ubyte",
        ),
        "test_files": (
            "t10k-images.idx3-ubyte",
            "t10k-labels.idx1-ubyte",
        ),
    },
    "CIFAR10": {
        "input_shape": (3, 32, 32),
        "train_files": cifar10.TRAIN_BATCHES,
        "test_files": cifar10.TEST_BATCHES,
    },
}


def normalize_name(name: str) -> str:
    normalized = name.upper().replace("-", "")
    if normalized not in DATASETS:
        choices = ", ".join(DATASETS)
        raise ValueError(f"unsupported dataset {name!r}; use {choices}")
    return normalized


def input_shape(name: str) -> tuple[int, int, int]:
    return DATASETS[normalize_name(name)]["input_shape"]


def required_files(name: str, train: bool = False) -> tuple[str, ...]:
    metadata = DATASETS[normalize_name(name)]
    return metadata["train_files" if train else "test_files"]


def load_split(root: Path, name: str, train: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return one dataset split as NCHW uint8 images and uint8 labels."""
    normalized = normalize_name(name)
    if normalized == "MNIST":
        images, labels = mnist.load_split(root, train)
        return images[:, None, :, :], labels
    return cifar10.load_split(root, train)


def first_index_per_class(labels: np.ndarray) -> list[int]:
    indices = []
    for label in range(10):
        found = np.flatnonzero(labels == label)
        if not len(found):
            raise ValueError(f"dataset has no sample for class {label}")
        indices.append(int(found[0]))
    return indices
