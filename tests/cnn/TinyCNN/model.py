#!/usr/bin/env python3
"""Small convolutional MNIST model covering mixed activations and pooling."""

MODEL_NAME = "TinyCNN"


def build_model():
    from torch import nn

    class TinyCNN(nn.Module):
        """28x28 input -> two convolution stages -> ten class logits."""

        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
            self.act1 = nn.LeakyReLU(negative_slope=13 / 128)
            self.pool1 = nn.AvgPool2d(kernel_size=2)
            self.conv2 = nn.Conv2d(6, 12, kernel_size=3)
            self.act2 = nn.ReLU()
            self.pool2 = nn.MaxPool2d(kernel_size=2)
            self.flatten = nn.Flatten()
            self.fc = nn.Linear(12 * 5 * 5, 10)

        def forward(self, value):
            conv1 = self.conv1(value)
            activated1 = self.act1(conv1)
            pooled1 = self.pool1(activated1)
            conv2 = self.conv2(pooled1)
            activated2 = self.act2(conv2)
            pooled2 = self.pool2(activated2)
            features = self.flatten(pooled2)
            logits = self.fc(features)
            return logits

    return TinyCNN()
