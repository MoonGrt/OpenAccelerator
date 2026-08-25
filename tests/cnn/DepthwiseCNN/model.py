#!/usr/bin/env python3
"""MNIST model covering depthwise/pointwise convolution and HardSwish."""

MODEL_NAME = "DepthwiseCNN"


def build_model():
    from torch import nn

    class DepthwiseCNN(nn.Module):
        """28x28 input -> separable convolution stages -> ten class logits."""

        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 8, kernel_size=3)
            self.relu6 = nn.ReLU6()

            # groups == channels makes this a multiplier-one depthwise layer.
            self.depthwise = nn.Conv2d(
                8,
                8,
                kernel_size=3,
                groups=8,
            )
            self.hardswish = nn.Hardswish()
            self.pool = nn.MaxPool2d(kernel_size=2)

            # A 1x1 convolution mixes the eight depthwise channels.
            self.pointwise = nn.Conv2d(8, 16, kernel_size=1)
            self.identity = nn.Identity()

            self.flatten = nn.Flatten()
            self.fc = nn.Linear(16 * 12 * 12, 10)

        def forward(self, value):
            features = self.conv(value)
            features = self.relu6(features)
            features = self.depthwise(features)
            features = self.hardswish(features)
            features = self.pool(features)
            features = self.pointwise(features)
            features = self.identity(features)
            flattened = self.flatten(features)
            logits = self.fc(flattened)
            return logits

    return DepthwiseCNN()
