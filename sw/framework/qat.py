#!/usr/bin/env python3
"""Deterministic fake-quant fine tuning for quantization-sensitive models."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np


FRAMEWORK_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(FRAMEWORK_ROOT))

from dataset import load_split  # noqa: E402
from model_io import load_npz, save_npz  # noqa: E402


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", default="MNIST")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_arguments()
    model_source = (
        args.model_dir
        if (args.model_dir / "model.py").is_file()
        else args.model_dir / "src"
    )
    sys.path.insert(0, str(model_source.resolve()))
    from model import build_model

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    images, labels = load_split(args.data, args.dataset, True)
    inputs = torch.from_numpy(images.copy()).float() / 255
    targets = torch.from_numpy(labels.astype(np.int64))
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(inputs, targets),
        batch_size=128,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    model_path = args.model_dir / "params/float_model.npz"
    model = load_npz(build_model(), model_path)
    if not hasattr(model, "enable_fake_quant"):
        raise SystemExit("model has no fake-quant training path")

    model.enable_fake_quant()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_function = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch, target in loader:
            optimizer.zero_grad(set_to_none=True)

            model.enable_fake_quant(True)
            quantized_loss = loss_function(model(batch), target)
            model.enable_fake_quant(False)
            floating_loss = loss_function(model(batch), target)

            loss = quantized_loss * 0.7 + floating_loss * 0.3
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(target)

        model.enable_fake_quant(True)
        print(
            f"qat_epoch={epoch + 1} loss={total_loss / len(targets):.6f}",
            flush=True,
        )

    model.enable_fake_quant(False)
    save_npz(model, model_path)
    print(f"saved QAT parameters to {model_path}")


if __name__ == "__main__":
    main()
