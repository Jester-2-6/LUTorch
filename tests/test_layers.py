"""Layer tests.

Gradient policy:
- ``MemReLU`` is an ordinary clamp, so ``torch.autograd.gradcheck`` applies
  away from the kink at 0 and 1.
- ``MemLinear`` / ``MemConv2d`` forwards are piecewise constant lookups.
  Finite differences inside a bin are zero, while the backward is the
  straight-through gradient of ``nn.Linear`` / ``nn.Conv2d``. ``gradcheck``
  on those forwards is not applicable; the tests compare the backward to
  the dense layer instead.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd import gradcheck

from LUTorch import __version__, load_lut
from LUTorch.nn import MemConv2d, MemLinear, MemLinearFunction, MemReLU
from LUTorch.ref.config import TOLERANCE
from LUTorch.ref.memristor import G_STEPS, V_STEPS
from LUTorch.utils.lis_to_lut import process_line
from LUTorch.utils.map import map_table_index, map_weight_index


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def _copy_linear(src: nn.Linear, dst: MemLinear) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight)
        if src.bias is not None:
            dst.bias.copy_(src.bias)


def _copy_conv(src: nn.Conv2d, dst: MemConv2d) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight)
        if src.bias is not None:
            dst.bias.copy_(src.bias)


def test_version() -> None:
    assert __version__ == "0.2.0"


def test_bundled_lut_shape_and_forward() -> None:
    raw = load_lut()
    assert getattr(raw, "shape", None) == (G_STEPS, V_STEPS)
    table = torch.tensor(raw, dtype=torch.float64)
    layer = MemLinear(4, 2, table)
    assert layer.lookup_table.dtype == torch.float32
    assert layer.lookup_table.shape == (G_STEPS, V_STEPS)
    y = layer(torch.zeros(3, 4))
    assert y.shape == (3, 2)
    assert torch.isfinite(y).all()


def test_table_is_copied() -> None:
    table = torch.ones(8, 8)
    layer = MemLinear(2, 2, table, steps=8, table_size=8)
    table.fill_(0)
    assert layer.lookup_table[0, 0].item() == 1


def test_map_defaults_match_device_constants() -> None:
    assert int(map_table_index(torch.tensor(-1.0)).item()) == 0
    assert int(map_table_index(torch.tensor(1.0)).item()) == V_STEPS - 1
    assert int(map_weight_index(torch.tensor(-1.0)).item()) == 0
    assert int(map_weight_index(torch.tensor(1.0)).item()) == G_STEPS - 1


def test_process_line_suffixes() -> None:
    assert process_line("  1.5m") == 1.5e-3
    assert process_line("  2u") == 2e-6
    assert process_line("  3.0") == 3.0


def test_ones_table_linear_is_exact(device: torch.device) -> None:
    table = torch.ones(8, 8)
    layer = MemLinear(3, 2, table, steps=8, table_size=8, bias=False).to(device)
    with torch.no_grad():
        layer.weight.uniform_(-1, 1)
    x = torch.zeros(4, 3, device=device)
    y = layer(x)
    assert torch.equal(y, torch.full_like(y, 3))


def test_ones_table_conv_is_exact(device: torch.device) -> None:
    table = torch.ones(8, 8)
    layer = MemConv2d(1, 3, 1, table, steps=8, table_size=8, bias=False).to(device)
    with torch.no_grad():
        layer.weight.uniform_(-1, 1)
    x = torch.zeros(2, 1, 5, 5, device=device)
    y = layer(x)
    assert y.shape == (2, 3, 5, 5)
    assert torch.equal(y, torch.ones_like(y))


def test_linear_accepts_leading_dimensions(device: torch.device) -> None:
    table = torch.ones(8, 8)
    layer = MemLinear(4, 3, table, steps=8, table_size=8, bias=True).to(device)
    with torch.no_grad():
        layer.bias.fill_(0.25)
    y = layer(torch.zeros(2, 5, 4, device=device))
    assert y.shape == (2, 5, 3)
    assert torch.allclose(y, torch.full_like(y, 4.25))


def test_linear_without_bias(device: torch.device) -> None:
    table = torch.ones(8, 8)
    layer = MemLinear(2, 2, table, steps=8, table_size=8, bias=False).to(device)
    assert layer.bias is None
    y = layer(torch.zeros(2, 2, device=device))
    y.sum().backward()
    assert layer.weight.grad is not None
    assert layer.weight.grad.shape == layer.weight.shape


def test_linear_backward_matches_dense_layer(device: torch.device) -> None:
    torch.manual_seed(0)
    table = torch.randn(16, 16)
    ref = nn.Linear(5, 3).to(device)
    mem = MemLinear(5, 3, table, steps=16, table_size=16).to(device)
    with torch.no_grad():
        ref.weight.uniform_(-1, 1)
        ref.bias.uniform_(-0.2, 0.2)
    _copy_linear(ref, mem)
    x_ref = torch.rand(6, 5, device=device) * 2 - 1
    x_mem = x_ref.detach().clone()
    x_ref.requires_grad_(True)
    x_mem.requires_grad_(True)
    ref(x_ref).sum().backward()
    mem(x_mem).sum().backward()
    assert torch.allclose(x_ref.grad, x_mem.grad, rtol=1e-4, atol=1e-4)
    assert torch.allclose(ref.weight.grad, mem.weight.grad, rtol=1e-4, atol=1e-4)
    assert torch.allclose(ref.bias.grad, mem.bias.grad, rtol=1e-4, atol=1e-4)


def test_conv_backward_matches_dense_layer(device: torch.device) -> None:
    torch.manual_seed(0)
    table = torch.randn(16, 16)
    ref = nn.Conv2d(2, 3, kernel_size=(2, 3), stride=(2, 1), padding=(1, 0)).to(device)
    mem = MemConv2d(
        2,
        3,
        kernel_size=(2, 3),
        lookup_table=table,
        stride=(2, 1),
        padding=(1, 0),
        steps=16,
        table_size=16,
    ).to(device)
    with torch.no_grad():
        ref.weight.uniform_(-1, 1)
        ref.bias.uniform_(-0.2, 0.2)
    _copy_conv(ref, mem)
    x_ref = torch.rand(2, 2, 7, 6, device=device) * 2 - 1
    x_mem = x_ref.detach().clone()
    x_ref.requires_grad_(True)
    x_mem.requires_grad_(True)
    y_ref = ref(x_ref)
    y_mem = mem(x_mem)
    assert y_mem.shape == y_ref.shape
    assert y_mem.shape[-2:] == (4, 4)
    y_ref.sum().backward()
    y_mem.sum().backward()
    assert torch.allclose(x_ref.grad, x_mem.grad, rtol=1e-4, atol=1e-4)
    assert torch.allclose(ref.weight.grad, mem.weight.grad, rtol=1e-4, atol=1e-4)
    assert torch.allclose(ref.bias.grad, mem.bias.grad, rtol=1e-4, atol=1e-4)


def test_lookup_buffer_follows_device(device: torch.device) -> None:
    layer = MemLinear(4, 2, torch.ones(8, 8), steps=8, table_size=8).to(device)
    assert layer.lookup_table.device.type == device.type
    assert layer.weight.device.type == device.type
    y = layer(torch.zeros(2, 4, device=device))
    assert y.device.type == device.type
    y.sum().backward()
    assert layer.weight.grad is not None
    assert layer.weight.grad.device.type == device.type


def test_state_dict_restores_table(device: torch.device) -> None:
    table = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    layer = MemLinear(3, 2, table, steps=8, table_size=8)
    layer = layer.to(device)
    copy = MemLinear(3, 2, torch.zeros(8, 8), steps=8, table_size=8).to(device)
    copy.load_state_dict(layer.state_dict())
    assert torch.equal(copy.lookup_table, layer.lookup_table)
    x = torch.zeros(2, 3, device=device)
    assert torch.equal(copy(x), layer(x))


def test_out_of_range_values_do_not_crash(device: torch.device) -> None:
    layer = MemLinear(2, 2, torch.ones(8, 8), steps=8, table_size=8).to(device)
    with torch.no_grad():
        layer.weight.fill_(4)
    y = layer(torch.full((2, 2), -5.0, device=device))
    assert torch.isfinite(y).all()


def test_forward_is_constant_inside_a_bin() -> None:
    table = torch.arange(25, dtype=torch.float32).reshape(5, 5)
    weight = torch.tensor([[0.0, 0.1]], dtype=torch.float32)
    x0 = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    x1 = torch.tensor([[0.05, 0.05]], dtype=torch.float32)
    y0 = MemLinearFunction.apply(x0, weight, None, table, 5, 5)
    y1 = MemLinearFunction.apply(x1, weight, None, table, 5, 5)
    assert torch.equal(y0, y1)
    x = x0.detach().clone().requires_grad_(True)
    MemLinearFunction.apply(x, weight, None, table, 5, 5).sum().backward()
    assert x.grad is not None
    assert float(x.grad.abs().sum()) > 0


def test_memrelu_range_and_gradient(device: torch.device) -> None:
    activation = MemReLU()
    x = torch.tensor([-0.5, 0.25, 1.5], device=device, requires_grad=True)
    y = activation(x)
    assert torch.allclose(y, torch.tensor([0.0, 0.25, 1.0], device=device))
    y.sum().backward()
    assert torch.allclose(x.grad, torch.tensor([0.0, 1.0, 0.0], device=device))


def test_memrelu_gradcheck() -> None:
    # Away from the non-differentiable points 0 and 1.
    x = torch.tensor([-0.4, 0.2, 0.8, 1.5], dtype=torch.float64, requires_grad=True)
    assert gradcheck(MemReLU(), (x,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_memrelu_gradcheck_cuda_when_present() -> None:
    if not torch.cuda.is_available():
        import pytest

        pytest.skip("CUDA not available")
    x = torch.tensor([-0.4, 0.2, 0.8, 1.5], dtype=torch.float64, device="cuda", requires_grad=True)
    assert gradcheck(MemReLU(), (x,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_gradcheck_not_used_on_mps() -> None:
    if not _mps_available():
        import pytest

        pytest.skip("MPS not available")
    import pytest

    pytest.skip("gradcheck needs float64, which MPS does not support")


def test_historical_small_linear_within_old_tolerance() -> None:
    """Original unit-test fixture. atol=0.75 was the project's comparison bar."""
    table = torch.tensor(load_lut(), dtype=torch.float32)
    weight = torch.tensor([[0.2, -0.2], [0.4, -0.4]], dtype=torch.float32)
    bias = torch.tensor([0.1, -0.1], dtype=torch.float32)
    x = torch.tensor([[0.5, -0.5], [0.3, -0.3]], dtype=torch.float32)
    ref = nn.Linear(2, 2)
    mem = MemLinear(2, 2, table)
    with torch.no_grad():
        ref.weight.copy_(weight)
        ref.bias.copy_(bias)
        mem.weight.copy_(weight)
        mem.bias.copy_(bias)
    assert torch.allclose(mem(x), ref(x), atol=TOLERANCE)


def test_table_too_small_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        MemLinear(2, 2, torch.ones(4, 4), steps=8, table_size=4)
