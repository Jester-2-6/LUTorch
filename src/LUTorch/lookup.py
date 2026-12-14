"""Quantized lookup shared by the memristor layers.

The forward pass is a pure-Python gather into a table. There is no custom
C++ or CUDA kernel. Indexing uses ordinary PyTorch ops and, if MPS rejects
one of them, the same op on CPU.
"""

from __future__ import annotations

import torch

_FLOAT_OK = (torch.float16, torch.bfloat16, torch.float32)


def mps_unimplemented(exc: BaseException) -> bool:
    """True when an MPS runtime error means the op is missing, not a bad shape."""
    if not isinstance(exc, (NotImplementedError, RuntimeError)):
        return False
    message = str(exc).lower()
    return "not implemented" in message or "not currently supported" in message


def prepare_lookup_table(lookup_table: torch.Tensor | object) -> torch.Tensor:
    """Copy a 2-D table onto a dtype that CPU, CUDA, and MPS can all store.

    float64 is converted to float32 because MPS has no float64. Other
    floating types (float16, bfloat16, float32) are kept. The returned
    tensor does not share storage with the input.
    """
    if isinstance(lookup_table, torch.Tensor):
        table = lookup_table.detach()
    else:
        table = torch.as_tensor(lookup_table)
    if table.ndim != 2 or table.shape[0] < 2 or table.shape[1] < 2:
        raise ValueError(
            "lookup_table must be a 2-D array with shape (conductance steps, voltage steps) "
            f"and at least 2 levels on each axis, got shape {tuple(table.shape)}"
        )
    if table.dtype not in _FLOAT_OK:
        table = table.to(dtype=torch.float32)
    return table.clone()


def quantize_index(values: torch.Tensor, levels: int) -> torch.Tensor:
    """Map values onto ``[0, levels - 1]``.

    The bins span ``[-1, 1]``. Values outside that interval clamp to the
    end bins. This is the same expression the layers have always used:

    ``round((x + 1) * (levels - 1) / 2)``.

    On MPS, float64 arithmetic is not available, so that case is computed
    in float32. The result is an integer index tensor.
    """
    if levels < 2:
        raise ValueError(f"levels must be >= 2, got {levels}")
    work = values
    if work.dtype == torch.float64 and work.device.type == "mps":
        work = work.to(dtype=torch.float32)
    scaled = (work + 1) * (levels - 1) / 2
    index = torch.round(scaled).to(dtype=torch.long)
    return index.clamp(0, levels - 1)


def aligned_table(table: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Return the table on ``reference``'s device, without float64 on MPS."""
    dtype = table.dtype
    if reference.device.type == "mps" and dtype == torch.float64:
        dtype = torch.float32
    if table.device == reference.device and table.dtype == dtype:
        return table
    return table.to(device=reference.device, dtype=dtype)


def gather_table(table: torch.Tensor, row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
    """Return ``table[row, col]``.

    Indices are clamped to the table. If MPS cannot run the gather, it is
    evaluated on CPU and copied back.
    """
    if table.ndim != 2:
        raise ValueError(f"lookup table must be 2-D, got shape {tuple(table.shape)}")
    row = row.clamp(0, table.shape[0] - 1)
    col = col.clamp(0, table.shape[1] - 1)
    flat_index = row * table.shape[1] + col
    flat_table = table.reshape(-1)
    try:
        return flat_table[flat_index]
    except (NotImplementedError, RuntimeError) as exc:
        if flat_index.device.type != "mps" or not mps_unimplemented(exc):
            raise
        gathered = flat_table.detach().cpu()[flat_index.detach().cpu()]
        return gathered.to(device=table.device, dtype=table.dtype)
