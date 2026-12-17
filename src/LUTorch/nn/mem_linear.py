"""Lookup-table linear layer."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd import Function

from LUTorch.lookup import aligned_table, gather_table, prepare_lookup_table, quantize_index
from LUTorch.ref.memristor import G_STEPS, V_STEPS


class MemLinearFunction(Function):
    """Straight-through lookup for one matrix multiply.

    Forward replaces each product ``weight[o, i] * x[..., i]`` with
    ``lookup_table[q(weight), q(x)]`` and sums over ``i``. Backward ignores
    the quantization and returns the gradients of an ordinary linear layer.
    ``torch.autograd.gradcheck`` does not apply to the forward: inside a
    quantization bin the lookup is constant, so finite differences are zero.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, lookup_table, steps, table_size):
        if x.shape[-1] != weight.shape[1]:
            raise ValueError(
                f"MemLinear expected the last dimension to be {weight.shape[1]}, got {x.shape[-1]}"
            )
        ctx.has_bias = bias is not None
        ctx.steps = int(steps)
        ctx.table_size = int(table_size)
        if bias is None:
            ctx.save_for_backward(x, weight, lookup_table)
        else:
            ctx.save_for_backward(x, weight, bias, lookup_table)

        # The lookup is piecewise constant. Compute it without recording a
        # second graph; the straight-through backward below is the one that runs.
        with torch.no_grad():
            leading = x.shape[:-1]
            flat = x.reshape(-1, weight.shape[1])
            table = aligned_table(lookup_table, flat)
            weight_index = quantize_index(weight, ctx.steps)
            input_index = quantize_index(flat, ctx.table_size)
            rows = weight_index.unsqueeze(0).expand(flat.shape[0], -1, -1)
            cols = input_index.unsqueeze(1).expand(-1, weight.shape[0], -1)
            output = gather_table(table, rows, cols).sum(dim=-1)
            if bias is not None:
                output = output + bias.to(dtype=output.dtype)
            return output.reshape(*leading, weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.has_bias:
            x, weight, bias, _lookup = ctx.saved_tensors
        else:
            x, weight, _lookup = ctx.saved_tensors
            bias = None
        grad_x = grad_weight = grad_bias = None
        out_features = weight.shape[0]
        in_features = weight.shape[1]
        go = grad_output.reshape(-1, out_features)
        flat = x.reshape(-1, in_features)
        if go.dtype != weight.dtype:
            go = go.to(dtype=weight.dtype)
        if flat.dtype != weight.dtype:
            flat = flat.to(dtype=weight.dtype)
        if ctx.needs_input_grad[0]:
            grad_x = (go @ weight).reshape(x.shape).to(dtype=x.dtype)
        if ctx.needs_input_grad[1]:
            grad_weight = go.transpose(0, 1) @ flat
        if ctx.has_bias and bias is not None and ctx.needs_input_grad[2]:
            grad_bias = go.sum(dim=0).to(dtype=bias.dtype)
        return grad_x, grad_weight, grad_bias, None, None, None


class MemLinear(nn.Linear):
    """Linear layer whose forward pass reads a memristor lookup table.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        lookup_table: Array of shape ``(steps, table_size)``. Stored as a
            buffer, so ``module.to(device)`` moves it with the parameters.
            A float64 table is stored as float32.
        steps: Conductance bins. Defaults to ``G_STEPS`` (256).
        table_size: Voltage bins. Defaults to ``V_STEPS`` (1000).
        bias: If false, the layer has no bias parameter.

    Inputs may have any leading batch shape, as with ``nn.Linear``. Weights
    and inputs are quantized over ``[-1, 1]``; anything outside that interval
    uses the edge of the table.

    The backward pass is a straight-through estimator: it is the backward of
    ``nn.Linear``, not the derivative of the lookup.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        lookup_table: torch.Tensor,
        steps: int = G_STEPS,
        table_size: int = V_STEPS,
        bias: bool = True,
    ):
        super().__init__(in_features, out_features, bias=bias)
        with torch.no_grad():
            self.weight.normal_()
            if self.bias is not None:
                self.bias.zero_()
        self.steps = int(steps)
        self.table_size = int(table_size)
        table = prepare_lookup_table(lookup_table).to(device=self.weight.device)
        self._check_table(table)
        self.register_buffer("lookup_table", table)

    def _check_table(self, table: torch.Tensor) -> None:
        if self.steps < 2 or self.table_size < 2:
            raise ValueError("steps and table_size must be >= 2")
        if self.steps > table.shape[0] or self.table_size > table.shape[1]:
            raise ValueError(
                f"steps={self.steps} and table_size={self.table_size} do not fit "
                f"lookup_table of shape {tuple(table.shape)}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return MemLinearFunction.apply(
            x, self.weight, self.bias, self.lookup_table, self.steps, self.table_size
        )
