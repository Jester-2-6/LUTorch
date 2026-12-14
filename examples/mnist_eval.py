"""Evaluate a saved LeNetMem checkpoint on MNIST.

The repository does not contain ``weights/lenet_mnist.pth`` (``*.pth`` is
gitignored), so this script cannot reproduce a classification number by
itself. Pass a checkpoint you trained.

``torchvision`` is not a package dependency. Install it before running.

    python examples/mnist_eval.py --weights path/to/lenet_mnist.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lenet_mem import LeNetMem
from LUTorch import load_lut


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/lenet_mnist.pth"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if not args.weights.is_file():
        raise SystemExit(
            f"No checkpoint at {args.weights}. The git repository does not include "
            "weights/lenet_mnist.pth, so there is no saved accuracy to report. "
            "Train a model and pass --weights, or run benchmarks/agreement.py, "
            "which trains a reference LeNet and compares it to the lookup-table network."
        )
    try:
        from torchvision import datasets, transforms
    except ImportError as exc:
        raise SystemExit("mnist_eval.py needs torchvision, which is not installed.") from exc

    lut = torch.tensor(load_lut(), dtype=torch.float32)
    model = LeNetMem(lut)
    saved = torch.load(args.weights, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict):
        raise SystemExit("Expected a state_dict. The file did not contain a dict of tensors.")
    current = model.state_dict()
    matched = {
        key: value
        for key, value in saved.items()
        if key in current and current[key].shape == value.shape
    }
    missing = [key for key in current if key not in matched and "lookup_table" not in key]
    if missing:
        raise SystemExit(f"Checkpoint is missing parameters: {missing}")
    current.update(matched)
    model.load_state_dict(current)
    model.eval()

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    test_dataset = datasets.MNIST(args.data, train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False
    )

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"correct {correct} / {total} ({100 * correct / total:.2f}%)")


if __name__ == "__main__":
    main()
