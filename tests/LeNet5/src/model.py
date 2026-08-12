#!/usr/bin/env python3
"""Modern 28x28 MNIST LeNet-5 model definition."""

MODEL_NAME = "LeNet5"


def build_model():
    import torch
    from torch import nn

    class LeNet5(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 6, 5)
            self.conv2 = nn.Conv2d(6, 16, 5)
            self.fc1 = nn.Linear(16 * 4 * 4, 120)
            self.fc2 = nn.Linear(120, 84)
            self.fc3 = nn.Linear(84, 10)

        def forward(self, value, return_activations=False):
            import torch.nn.functional as functional

            conv1 = functional.relu(self.conv1(value))
            pool1 = functional.max_pool2d(conv1, 2)
            conv2 = functional.relu(self.conv2(pool1))
            pool2 = functional.max_pool2d(conv2, 2)
            fc1 = functional.relu(self.fc1(pool2.flatten(1)))
            fc2 = functional.relu(self.fc2(fc1))
            logits = self.fc3(fc2)
            if return_activations:
                return logits, (conv1, conv2, fc1, fc2)
            return logits

    return LeNet5()
