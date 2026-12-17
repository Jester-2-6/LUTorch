"""LeNet-style network built from the lookup-table layers.

The forward returns logits. Apply softmax yourself if you need probabilities.
An earlier version applied softmax inside ``forward``, which double-counts
when the loss is ``CrossEntropyLoss``.
"""

from __future__ import annotations

import torch

from LUTorch import MemConv2d, MemLinear, MemReLU


class LeNetMem(torch.nn.Module):
    def __init__(self, lut: torch.Tensor):
        super().__init__()
        self.conv1 = MemConv2d(1, 6, 5, lut)
        self.relu = MemReLU()
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.conv2 = MemConv2d(6, 16, 5, lut)
        self.fc1 = MemLinear(16 * 4 * 4, 120, lut)
        self.fc2 = MemLinear(120, 84, lut)
        self.fc3 = MemLinear(84, 10, lut)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.reshape(x.shape[0], 16 * 4 * 4)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


if __name__ == "__main__":
    import torch as _torch

    from LUTorch import load_lut

    _torch.manual_seed(0)
    table = _torch.tensor(load_lut(), dtype=_torch.float32)
    model = LeNetMem(table)
    images = _torch.rand(2, 1, 28, 28) * 2 - 1
    print(model(images).shape)
