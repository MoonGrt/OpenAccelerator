#!/usr/bin/env python3
"""Compact MNIST residual network used to exercise graph branches and tensor Add."""

MODEL_NAME = "ResidualCNN"


def build_model():
    """Build a small residual classifier with a single shape-preserving block."""
    from torch import nn

    class ResidualBlock(nn.Module):
        """Two convolutions with a saturated residual connection."""

        def __init__(self, channels: int):
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
            self.relu1 = nn.ReLU()
            self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
            self.relu2 = nn.ReLU()

        def forward(self, value):
            residual = value
            features = self.relu1(self.conv1(value))
            features = self.conv2(features)
            return self.relu2(features + residual)

    class ResidualCNN(nn.Module):
        """28x28 image -> residual feature extractor -> ten class logits."""

        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(1, 8, kernel_size=3, padding=1)
            self.stem_relu = nn.ReLU()
            self.residual = ResidualBlock(8)
            self.pool = nn.MaxPool2d(kernel_size=2)
            self.expand = nn.Conv2d(8, 16, kernel_size=3, padding=1)
            self.expand_relu = nn.ReLU()
            self.flatten = nn.Flatten()
            self.classifier = nn.Linear(16 * 14 * 14, 10)

        def forward(self, image):
            features = self.stem_relu(self.stem(image))
            features = self.residual(features)
            features = self.pool(features)
            features = self.expand_relu(self.expand(features))
            return self.classifier(self.flatten(features))

    return ResidualCNN()
