#!/usr/bin/env python3
"""Compact MNIST network covering MobileNet-style separable convolution blocks."""

MODEL_NAME = "MobileNetBlock"


def build_model():
    """Build a classifier from depthwise/pointwise, BatchNorm, and ReLU6 stages."""
    from torch import nn

    class SeparableBlock(nn.Module):
        """A depthwise convolution followed by channel-mixing pointwise convolution."""

        def __init__(self, input_channels: int, output_channels: int):
            super().__init__()
            self.depthwise = nn.Conv2d(
                input_channels,
                input_channels,
                kernel_size=3,
                padding=1,
                groups=input_channels,
            )
            self.depthwise_norm = nn.BatchNorm2d(input_channels)
            self.depthwise_relu = nn.ReLU6()
            self.pointwise = nn.Conv2d(input_channels, output_channels, kernel_size=1)
            self.pointwise_norm = nn.BatchNorm2d(output_channels)
            self.pointwise_relu = nn.ReLU6()

        def forward(self, value):
            features = self.depthwise(value)
            features = self.depthwise_relu(self.depthwise_norm(features))
            features = self.pointwise(features)
            return self.pointwise_relu(self.pointwise_norm(features))

    class MobileNetBlock(nn.Module):
        """28x28 image -> two separable blocks -> ten class logits."""

        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(1, 8, kernel_size=3, padding=1)
            self.stem_norm = nn.BatchNorm2d(8)
            self.stem_relu = nn.ReLU6()
            self.block1 = SeparableBlock(8, 16)
            self.pool1 = nn.MaxPool2d(kernel_size=2)
            self.block2 = SeparableBlock(16, 24)
            self.pool2 = nn.MaxPool2d(kernel_size=2)
            self.flatten = nn.Flatten()
            self.classifier = nn.Linear(24 * 7 * 7, 10)

        def forward(self, image):
            features = self.stem(image)
            features = self.stem_relu(self.stem_norm(features))
            features = self.block1(features)
            features = self.pool1(features)
            features = self.block2(features)
            features = self.pool2(features)
            return self.classifier(self.flatten(features))

    return MobileNetBlock()
