"""Activation that stays inside the lookup table's non-negative input range."""

from __future__ import annotations

import torch
import torch.nn as nn


class MemReLU(nn.ReLU):
    """Clamp to ``[0, 1]``.

    ``torch.nn.ReLU`` only removes negatives, so a later lookup can still see
    values above 1 and saturate at the last voltage bin. This clamp keeps
    activations inside the interval the table indexes. The backward is the
    standard clamp gradient: 1 on ``(0, 1)`` and 0 outside.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, 0, 1)
