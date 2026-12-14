"""Minimal example: one lookup-table linear layer and MemReLU.

Run from an environment where LUTorch is installed:

    python examples/quickstart.py
"""

from __future__ import annotations

import torch

from LUTorch import MemLinear, MemReLU, __version__, load_lut

torch.manual_seed(0)
lookup_table = torch.tensor(load_lut(), dtype=torch.float32)
layer = MemLinear(4, 2, lookup_table)
activation = MemReLU()
inputs = torch.tensor([[0.2, -0.4, 0.0, 0.8]], dtype=torch.float32)
print("LUTorch", __version__)
print(activation(layer(inputs)))
