#!/usr/bin/env python3
"""Compact four-convolution CIFAR-10 classifier."""

MODEL_NAME = "CNN4"
DATASET = "CIFAR10"
INPUT_SHAPE = (3, 32, 32)


def build_model():
    from torch import nn

    class CNN4(nn.Module):
        """Four padded convolution stages followed by global pooling."""

        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(kernel_size=2)

            self.conv2 = nn.Conv2d(16, 24, kernel_size=3, padding=1)
            self.relu2 = nn.ReLU()
            self.pool2 = nn.MaxPool2d(kernel_size=2)

            self.conv3 = nn.Conv2d(24, 32, kernel_size=3, padding=1)
            self.relu3 = nn.ReLU()
            self.pool3 = nn.MaxPool2d(kernel_size=2)

            self.conv4 = nn.Conv2d(32, 48, kernel_size=3, padding=1)
            self.relu4 = nn.ReLU()
            self.global_pool = nn.AdaptiveAvgPool2d(1)
            self.flatten = nn.Flatten()
            self.classifier = nn.Linear(48, 10)

        def forward(self, image):
            features = self.pool1(self.relu1(self.conv1(image)))
            features = self.pool2(self.relu2(self.conv2(features)))
            features = self.pool3(self.relu3(self.conv3(features)))
            features = self.relu4(self.conv4(features))
            features = self.global_pool(features)
            return self.classifier(self.flatten(features))

    return CNN4()
