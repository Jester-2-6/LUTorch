"""Run the device tests and the agreement benchmark on this machine.

GitHub-hosted Ubuntu runners, and the environment used to write this
package, have no CUDA GPU and no Apple Metal. CUDA and MPS tests skip
there. On a Mac or an NVIDIA machine this script runs the paths that
were skipped.

    python examples/check_devices.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

from LUTorch import MemConv2d, MemLinear, __version__, load_lut

ROOT = Path(__file__).resolve().parents[1]


def available_devices() -> list[torch.device]:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    backend = getattr(torch.backends, "mps", None)
    if backend is not None and backend.is_available():
        devices.append(torch.device("mps"))
    return devices


def smoke(device: torch.device) -> None:
    table = torch.tensor(load_lut(), dtype=torch.float32)
    linear = MemLinear(4, 2, table).to(device)
    conv = MemConv2d(1, 2, 3, table).to(device)
    x = torch.rand(2, 4, device=device) * 2 - 1
    y = linear(x)
    y.sum().backward()
    images = torch.rand(2, 1, 8, 8, device=device) * 2 - 1
    z = conv(images)
    z.sum().backward()
    print(
        f"  {device.type}: linear {tuple(y.shape)} on {y.device}, "
        f"conv {tuple(z.shape)} on {z.device}, "
        f"lookup {linear.lookup_table.device}"
    )


def main() -> int:
    print(f"LUTorch {__version__}")
    print(f"torch {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda device: {torch.cuda.get_device_name(0)}")
    mps = getattr(torch.backends, "mps", None)
    print(f"mps available: {bool(mps is not None and mps.is_available())}")
    print("smoke forward/backward:")
    for device in available_devices():
        smoke(device)
    print("pytest:")
    pytest_rc = subprocess.call(
        [sys.executable, "-m", "pytest", "-q", "tests"],
        cwd=ROOT,
    )
    print("agreement benchmark:")
    bench_rc = subprocess.call(
        [sys.executable, "benchmarks/agreement.py"],
        cwd=ROOT,
    )
    return pytest_rc or bench_rc


if __name__ == "__main__":
    raise SystemExit(main())
