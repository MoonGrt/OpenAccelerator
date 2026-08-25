#!/usr/bin/env python3
"""Small SqueezeNet-style CIFAR-10 classifier with two Fire modules."""

MODEL_NAME = "SqueezeNet"
DATASET = "CIFAR10"
INPUT_SHAPE = (3, 32, 32)


def build_model():
    import torch
    from torch import nn

    class Fire(nn.Module):
        """Squeeze channels, expand through 1x1/3x3 branches, then concatenate."""

        def __init__(self, input_channels, squeeze_channels, expand_channels):
            super().__init__()
            self.squeeze = nn.Conv2d(input_channels, squeeze_channels, kernel_size=1)
            self.squeeze_relu = nn.ReLU()
            self.expand1 = nn.Conv2d(squeeze_channels, expand_channels, kernel_size=1)
            self.expand1_relu = nn.ReLU()
            self.expand3 = nn.Conv2d(
                squeeze_channels,
                expand_channels,
                kernel_size=3,
                padding=1,
            )
            self.expand3_relu = nn.ReLU()

        def forward(self, value):
            squeezed = self.squeeze_relu(self.squeeze(value))
            pointwise = self.expand1_relu(self.expand1(squeezed))
            spatial = self.expand3_relu(self.expand3(squeezed))
            return torch.cat((pointwise, spatial), dim=1)

    class SqueezeNet(nn.Module):
        """CIFAR-sized stem, two Fire modules, GAP, and a ten-class head."""

        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(3, 24, kernel_size=3, padding=1)
            self.stem_relu = nn.ReLU()
            self.pool1 = nn.MaxPool2d(kernel_size=2)

            self.fire1 = Fire(24, squeeze_channels=12, expand_channels=24)
            self.pool2 = nn.MaxPool2d(kernel_size=2)
            self.fire2 = Fire(48, squeeze_channels=16, expand_channels=32)

            self.global_pool = nn.AdaptiveAvgPool2d(1)
            self.flatten = nn.Flatten()
            self.classifier = nn.Linear(64, 10)

        def forward(self, image):
            features = self.pool1(self.stem_relu(self.stem(image)))
            features = self.pool2(self.fire1(features))
            features = self.fire2(features)
            features = self.global_pool(features)
            return self.classifier(self.flatten(features))

    return SqueezeNet()
