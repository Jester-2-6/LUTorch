"""Map real values on ``[-1, 1]`` to lookup-table indices."""

from __future__ import annotations

import torch

from LUTorch.lookup import quantize_index
from LUTorch.ref.memristor import G_STEPS, V_STEPS


def map_table_index(x: torch.Tensor, table_size: int = V_STEPS) -> torch.Tensor:
    """Map activations to voltage-axis indices. Defaults to ``V_STEPS``."""
    return quantize_index(x, table_size)


def map_weight_index(w: torch.Tensor, steps: int = G_STEPS) -> torch.Tensor:
    """Map weights to conductance-axis indices. Defaults to ``G_STEPS``."""
    return quantize_index(w, steps)
