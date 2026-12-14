"""Neural-network layers that simulate a memristor crossbar with a lookup table."""

from LUTorch.nn.mem_conv2d import MemConv2d, MemConv2dFunction
from LUTorch.nn.mem_linear import MemLinear, MemLinearFunction
from LUTorch.nn.mem_relu import MemReLU

# Names kept from before the classes were renamed.
memLinear = MemLinear
memConv2d = MemConv2d
memReLu = MemReLU
memConv2dFunc = MemConv2dFunction

__all__ = [
    "MemConv2d",
    "MemConv2dFunction",
    "MemLinear",
    "MemLinearFunction",
    "MemReLU",
    "memConv2d",
    "memConv2dFunc",
    "memLinear",
    "memReLu",
]
