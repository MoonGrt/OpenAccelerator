#!/usr/bin/env python3
"""Dependency-free reader for the CIFAR-10 binary record format."""

from pathlib import Path

import numpy as np

IMAGE_CHANNELS = 3
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 32
IMAGE_BYTES = IMAGE_CHANNELS * IMAGE_HEIGHT * IMAGE_WIDTH
RECORD_BYTES = IMAGE_BYTES + 1
TRAIN_BATCHES = tuple(f"data_batch_{index}.bin" for index in range(1, 6))
TEST_BATCHES = ("test_batch.bin",)


def _load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read label-byte + channel-major image records from one batch."""
    raw = path.read_bytes()
    if not raw or len(raw) % RECORD_BYTES:
        raise ValueError(f"invalid CIFAR-10 binary batch: {path}")

    records = np.frombuffer(raw, dtype=np.uint8).reshape(-1, RECORD_BYTES)
    labels = records[:, 0].copy()
    if np.any(labels >= 10):
        raise ValueError(f"CIFAR-10 batch contains an invalid class: {path}")
    images = (
        records[:, 1:]
        .copy()
        .reshape(
            -1,
            IMAGE_CHANNELS,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
        )
    )
    return images, labels


def load_split(root, train: bool) -> tuple[np.ndarray, np.ndarray]:
    """Load all training batches or the test batch as NCHW uint8 images."""
    root = Path(root)
    names = TRAIN_BATCHES if train else TEST_BATCHES
    parts = [_load_batch(root / name) for name in names]
    images = np.concatenate([part[0] for part in parts])
    labels = np.concatenate([part[1] for part in parts])

    expected_count = 50_000 if train else 10_000
    if len(images) != expected_count:
        raise ValueError(f"CIFAR-10 split has {len(images)} samples, expected {expected_count}")
    return images, labels
