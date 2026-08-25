#!/usr/bin/env python3
"""Small fully connected MNIST model covering LayerNorm and Q4 GELU."""

MODEL_NAME = "TinyMLP"


def build_model():
    from torch import nn

    class TinyMLP(nn.Sequential):
        """28x28 input -> normalized hidden layer -> ten class logits.
        The numeric Sequential layer names are intentionally retained because
        they are part of the committed network configuration and NPZ keys.
        """

        def __init__(self):
            super().__init__(
                nn.Flatten(),
                nn.Linear(28 * 28, 128),
                nn.LayerNorm(128, elementwise_affine=False),
                nn.GELU(approximate="tanh"),
                nn.Linear(128, 10),
            )

        def forward(self, value):
            features = self[0](value)
            hidden = self[1](features)
            normalized = self[2](hidden)
            activated = self[3](normalized)
            logits = self[4](activated)
            return logits

    return TinyMLP()
