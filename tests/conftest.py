"""Shared device list: CPU always, CUDA and MPS skipped when missing."""

from __future__ import annotations

import pytest
import torch


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


DEVICE_PARAMS = [
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    ),
    pytest.param(
        "mps",
        id="mps",
        marks=pytest.mark.skipif(not mps_available(), reason="MPS not available"),
    ),
]


@pytest.fixture(params=DEVICE_PARAMS)
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)
