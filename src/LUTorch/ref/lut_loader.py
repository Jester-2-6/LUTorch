"""Load a pickled conductance/voltage lookup table."""

from __future__ import annotations

import pickle
from importlib.resources import files
from pathlib import Path
from typing import Any


def load_lut(filename: str | Path | None = None) -> Any:
    """Load a lookup table.

    With no argument, load the table shipped inside the package
    (``LUTorch/data/mapped_lut.pkl``). That file is included in the wheel,
    so a normal install does not need the git checkout.

    ``filename`` must point at a pickle you trust. ``pickle`` executes
    arbitrary code on load.

    The bundled object is a NumPy array. Callers typically wrap it with
    ``torch.tensor``. ``MemLinear`` and ``MemConv2d`` also accept the array
    directly and store a float32 copy.
    """
    if filename is None:
        raw = files("LUTorch").joinpath("data/mapped_lut.pkl").read_bytes()
        return pickle.loads(raw)
    path = Path(filename)
    with path.open("rb") as handle:
        return pickle.load(handle)
