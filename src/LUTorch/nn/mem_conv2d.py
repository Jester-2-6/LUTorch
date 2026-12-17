"""Lookup-table convolution layer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from LUTorch.lookup import (
    aligned_table,
    gather_table,
    mps_unimplemented,
    prepare_lookup_table,
    quantize_index,
)
from LUTorch.ref.memristor import G_STEPS, V_STEPS


def _conv_out_length(length: int, kernel: int, stride: int, padding: int, dilation: int = 1) -> int:
    return (length + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def _conv_grad(device: torch.device, fn, *args):
    try:
        return fn(*args)
    except (NotImplementedError, RuntimeError) as exc:
        if device.type != "mps" or not mps_unimplemented(exc):
            raise
        cpu_args = [arg.detach().cpu() if isinstance(arg, torch.Tensor) else arg for arg in args]
        return fn(*cpu_args).to(device=device)


def _forward_lookup(ctx, x, weight, bias, lookup_table):
    k_h, k_w = int(weight.shape[2]), int(weight.shape[3])
    try:
        patches = F.unfold(
            x.contiguous(),
            kernel_size=(k_h, k_w),
            dilation=1,
            padding=ctx.padding,
            stride=ctx.stride,
        )
    except (NotImplementedError, RuntimeError) as exc:
        if x.device.type != "mps" or not mps_unimplemented(exc):
            raise
        patches = F.unfold(
            x.detach().cpu().contiguous(),
            kernel_size=(k_h, k_w),
            dilation=1,
            padding=ctx.padding,
            stride=ctx.stride,
        ).to(device=x.device)

    batch, features, n_patches = patches.shape
    patch = k_h * k_w
    if features % patch != 0:
        raise RuntimeError(f"unfolded features {features} are not divisible by kernel size {patch}")
    in_channels = features // patch
    patches = patches.view(batch, in_channels, patch, n_patches)
    table = aligned_table(lookup_table, patches)
    weight_index = quantize_index(weight, ctx.steps).reshape(1, weight.shape[0], in_channels, patch)
    input_index = quantize_index(patches, ctx.table_size)
    rows = weight_index.unsqueeze(-1).expand(batch, weight.shape[0], in_channels, patch, n_patches)
    cols = input_index.unsqueeze(1).expand(batch, weight.shape[0], in_channels, patch, n_patches)
    reduced = gather_table(table, rows, cols).sum(dim=(2, 3))

    height = _conv_out_length(x.shape[2], k_h, ctx.stride[0], ctx.padding[0])
    width = _conv_out_length(x.shape[3], k_w, ctx.stride[1], ctx.padding[1])
    if reduced.shape[-1] != height * width:
        raise RuntimeError(
            f"lookup produced {reduced.shape[-1]} spatial positions, expected {height}*{width}"
        )
    output = reduced.view(batch, weight.shape[0], height, width)
    if bias is not None:
        output = output + bias.to(dtype=output.dtype).view(1, -1, 1, 1)
    return output


class MemConv2dFunction(Function):
    """Straight-through lookup for one convolution.

    Each multiply-accumulate inside the window is replaced by a table read.
    Padding positions are quantized inputs (a padded 0 is a table index, not
    a skipped multiply). Backward uses ``conv2d_input`` / ``conv2d_weight``,
    the same gradients as ``nn.Conv2d``.
    """

    @staticmethod
    def forward(
        ctx,
        x,
        weight,
        bias,
        lookup_table,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        steps,
        table_size,
    ):
        if x.ndim != 4:
            raise ValueError(f"MemConv2d expects NCHW input, got shape {tuple(x.shape)}")
        ctx.has_bias = bias is not None
        ctx.stride = (int(stride_h), int(stride_w))
        ctx.padding = (int(pad_h), int(pad_w))
        ctx.steps = int(steps)
        ctx.table_size = int(table_size)
        if bias is None:
            ctx.save_for_backward(x, weight, lookup_table)
        else:
            ctx.save_for_backward(x, weight, bias, lookup_table)

        # The lookup is piecewise constant. Do not record a second graph.
        with torch.no_grad():
            return _forward_lookup(ctx, x, weight, bias, lookup_table)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.has_bias:
            x, weight, bias, _lookup = ctx.saved_tensors
        else:
            x, weight, _lookup = ctx.saved_tensors
            bias = None
        grad_x = grad_weight = grad_bias = None
        if grad_output.dtype != weight.dtype:
            grad_output = grad_output.to(dtype=weight.dtype)
        if ctx.needs_input_grad[0]:
            grad_x = _conv_grad(
                grad_output.device,
                torch.nn.grad.conv2d_input,
                x.shape,
                weight,
                grad_output,
                ctx.stride,
                ctx.padding,
            ).to(dtype=x.dtype)
        if ctx.needs_input_grad[1]:
            grad_weight = _conv_grad(
                grad_output.device,
                torch.nn.grad.conv2d_weight,
                x if x.dtype == weight.dtype else x.to(dtype=weight.dtype),
                weight.shape,
                grad_output,
                ctx.stride,
                ctx.padding,
            )
        if ctx.has_bias and bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(dim=(0, 2, 3)).to(dtype=bias.dtype)
        return (
            grad_x,
            grad_weight,
            grad_bias,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class MemConv2d(nn.Conv2d):
    """2-D convolution whose products are read from a memristor lookup table.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        kernel_size: Int or ``(height, width)`` pair.
        lookup_table: Array of shape ``(steps, table_size)``, copied into a
            buffer that follows ``module.to(device)``.
        stride: Int or pair. Defaults to 1.
        padding: Int or pair. Defaults to 0.
        steps: Conductance bins. Defaults to ``G_STEPS``.
        table_size: Voltage bins. Defaults to ``V_STEPS``.
        bias: If false, the layer has no bias parameter.

    ``groups`` other than 1, ``dilation`` other than 1, and non-zero
    ``padding_mode`` are not implemented. Height and width are independent:
    a non-square input, kernel, stride, or padding keeps a non-square output.

    As with :class:`MemLinear`, the backward pass is the ordinary convolution
    backward, not the derivative of the quantized lookup.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        lookup_table: torch.Tensor,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        steps: int = G_STEPS,
        table_size: int = V_STEPS,
        bias: bool = True,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )
        if self.groups != 1 or self.dilation != (1, 1) or self.padding_mode != "zeros":
            raise NotImplementedError(
                "MemConv2d supports groups=1, dilation=1, and zero padding only"
            )
        with torch.no_grad():
            self.weight.normal_()
            if self.bias is not None:
                self.bias.zero_()
        self.steps = int(steps)
        self.table_size = int(table_size)
        table = prepare_lookup_table(lookup_table).to(device=self.weight.device)
        if self.steps < 2 or self.table_size < 2:
            raise ValueError("steps and table_size must be >= 2")
        if self.steps > table.shape[0] or self.table_size > table.shape[1]:
            raise ValueError(
                f"steps={self.steps} and table_size={self.table_size} do not fit "
                f"lookup_table of shape {tuple(table.shape)}"
            )
        self.register_buffer("lookup_table", table)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.groups != 1 or self.dilation != (1, 1) or self.padding_mode != "zeros":
            raise NotImplementedError(
                "MemConv2d supports groups=1, dilation=1, and zero padding only"
            )
        return MemConv2dFunction.apply(
            x,
            self.weight,
            self.bias,
            self.lookup_table,
            self.stride[0],
            self.stride[1],
            self.padding[0],
            self.padding[1],
            self.steps,
            self.table_size,
        )
