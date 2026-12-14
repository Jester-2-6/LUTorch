"""LUTorch: memristor crossbar layers for PyTorch.

The layers are ordinary Python modules. The package does not build a C++ or
CUDA extension. A forward pass quantizes weights and inputs and gathers a
precomputed table; the backward pass uses the gradients of the matching
dense or convolution layer.
"""

from LUTorch._version import __version__
from LUTorch.nn import MemConv2d, MemLinear, MemReLU
from LUTorch.ref.lut_loader import load_lut

__all__ = [
    "MemConv2d",
    "MemLinear",
    "MemReLU",
    "__version__",
    "load_lut",
]
