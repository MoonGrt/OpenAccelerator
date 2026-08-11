#!/usr/bin/env python3
"""Deterministically train the modern MNIST LeNet-5 and save a safe NPZ."""

import argparse
import random
from pathlib import Path

import numpy as np

from mnist import load_split
from model import build_model, save_npz


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/MNIST")
    parser.add_argument("--output", default="params/float_model.npz")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    train_images, train_labels = load_split(args.data, True)
    test_images, test_labels = load_split(args.data, False)

    class MnistDataset(Dataset):
        def __init__(self, images, labels):
            self.images, self.labels = images, labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            image = torch.from_numpy(self.images[index].copy()).float().unsqueeze(0) / 255.0
            return image, int(self.labels[index])

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(MnistDataset(train_images, train_labels), batch_size=128,
                              shuffle=True, generator=generator, num_workers=0)
    test_loader = DataLoader(MnistDataset(test_images, test_labels), batch_size=256,
                             shuffle=False, num_workers=0)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in test_loader:
                correct += int((model(images).argmax(1) == labels).sum())
        accuracy = correct / len(test_labels)
        print(f"epoch={epoch + 1} loss={loss_sum / len(train_labels):.6f} "
              f"test_accuracy={accuracy:.4%}")
        if accuracy >= 0.99 and epoch + 1 >= 5:
            break

    if accuracy < 0.985:
        raise SystemExit(f"float accuracy {accuracy:.4%} is below 98.5%")
    save_npz(model, args.output)
    print(f"saved {Path(args.output)}")


if __name__ == "__main__":
    main()
