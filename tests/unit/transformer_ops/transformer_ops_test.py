#!/usr/bin/env python3
"""Bit-exact Transformer arithmetic boundary regression."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "sw/framework"))

from fixed import _layer_norm, _softmax, div_nearest_away  # noqa: E402


def main():
    equal = _softmax(np.asarray([[0, 0]], dtype=np.int8))
    assert equal.tolist() == [[64, 64]]

    peak = _softmax(np.asarray([[127, -128, -128]], dtype=np.int8))
    assert peak.tolist() == [[127, 0, 0]]
    negative_gap = _softmax(np.asarray([[-16, -32, -48, -64]], dtype=np.int8))
    assert negative_gap.dtype == np.int8
    assert all(0 <= int(value) <= 127 for value in negative_gap.flat)

    constant = np.asarray([[7, 7, 7, 7]], dtype=np.int8)
    gamma = np.asarray([64, -64, 127, -127], dtype=np.int8)
    beta = np.asarray([-128, -3, 5, 127], dtype=np.int8)
    normalized = _layer_norm(constant, 16, gamma, beta)
    assert normalized.tolist() == [[-128, -3, 5, 127]]

    saturated = _layer_norm(
        np.asarray([[-128, 127]], dtype=np.int8),
        16,
        np.asarray([127, 127], dtype=np.int8),
        np.asarray([-128, 127], dtype=np.int8),
    )
    assert saturated.min() >= -128 and saturated.max() <= 127

    rounded = div_nearest_away(np.asarray([-3, -2, -1, 1, 2, 3]), 2)
    assert rounded.tolist() == [-2, -1, -1, 1, 1, 2]

    left = np.asarray(
        [[-128, 7, 9, -3, 127], [1, -2, 3, -4, 5], [11, 0, -9, 8, -7]],
        dtype=np.int8,
    )
    right = np.asarray(
        [[127, -3], [-5, 9], [7, -11], [13, 17], [-19, -128]],
        dtype=np.int8,
    )
    expected = np.zeros((3, 2), dtype=np.int64)
    for row in range(3):
        for col in range(2):
            for depth in range(5):
                lhs = int(left[row, depth])
                rhs = int(right[depth, col])
                expected[row, col] += lhs * rhs
    assert np.array_equal(left.astype(np.int64) @ right.astype(np.int64), expected)

    print("Transformer arithmetic tests: PASS")


if __name__ == "__main__":
    main()
