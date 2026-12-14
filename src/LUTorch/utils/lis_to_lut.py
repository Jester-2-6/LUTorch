"""Convert SPICE ``.lis`` listings into a mapped lookup table.

The ``res_r_<step>.cir.lis`` files this script reads are not in the
repository. Pass the directory that contains them.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from torch import tensor

from LUTorch.ref.memristor import G_STEPS, V_STEPS

SPICE_WINDOW = 4
SUFFIXES = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
}


def lis_path(r_step: int, directory: str | Path) -> Path:
    """Path of the listing for one conductance step."""
    return Path(directory) / f"res_r_{r_step}.cir.lis"


def process_line(line: str) -> float:
    """Parse the last token of a SPICE listing line, including a metric suffix."""
    val = line.strip().split(" ")[-1]
    last_char = val[-1]
    if last_char in SUFFIXES:
        return float(val[:-1]) * SUFFIXES[last_char]
    return float(val)


def process_file(input_file: str | Path) -> list[float]:
    """Read one ``.lis`` file and return the sampled column."""
    with open(input_file) as file:
        lines = file.readlines()

    index = None
    result = []
    for line in lines:
        if index is None:
            if line.strip() == "x":
                index = -1
        elif line.strip() == "y":
            break
        elif index == SPICE_WINDOW:
            result.append(process_line(line))
            index = 0
        else:
            index += 1
    return result


def build_lut(directory: str | Path) -> np.ndarray:
    """Stack per-resistance listings and normalize them onto ``[0, 1]``."""
    lut = np.zeros((G_STEPS, V_STEPS))
    for r_step in range(G_STEPS):
        data = process_file(lis_path(r_step, directory))
        lut[r_step] = data
    lut = (lut - np.min(lut)) / (np.max(lut) - np.min(lut))
    return lut


def map_lut(spice_lut: np.ndarray) -> np.ndarray:
    """Fold a non-negative SPICE table onto the signed ``[-1, 1]`` grid."""
    lut = np.zeros((G_STEPS, V_STEPS))
    for c_i in range(V_STEPS):
        for r_i in range(G_STEPS):
            c_step, r_step = get_step_index_lut(c_i, r_i)
            negative = (c_step < 0 and r_step > 0) or (c_step > 0 and r_step < 0)
            c_index, r_index = get_index_spice_lut(abs(c_step), abs(r_step))
            value = spice_lut[r_index][c_index]
            lut[r_i][c_i] = -value if negative else value
    return lut


def get_index_spice_lut(c_step: float, r_step: float) -> tuple[int, int]:
    c_index = get_index_from_value(c_step, V_STEPS)
    r_index = 256 - get_index_from_value(r_step, G_STEPS) - 1
    return c_index, r_index


def get_step_index_lut(c_index: int, r_index: int) -> tuple[float, float]:
    c_step = get_value_from_range(c_index, V_STEPS)
    r_step = get_value_from_range(r_index, G_STEPS)
    return c_step, r_step


def get_index_from_value(value: float, total_numbers: int) -> int:
    step_size = 1 / (total_numbers - 1)
    return int(round(value / step_size))


def get_value_from_range(i: int, total_numbers: int) -> float:
    step_size = 2 / (total_numbers - 1)
    return -1 + i * step_size


def get_mapped_lut(directory: str | Path):
    """Build the signed table as a torch tensor."""
    return tensor(map_lut(build_lut(directory)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lis_dir",
        type=Path,
        help="Directory containing res_r_<step>.cir.lis (one file per conductance step)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("mapped_lut.pkl"),
        help="Where to write the mapped table (default: ./mapped_lut.pkl)",
    )
    args = parser.parse_args()
    mapped = map_lut(build_lut(args.lis_dir))
    with args.output.open("wb") as handle:
        pickle.dump(mapped, handle)
    print(f"wrote {args.output} with shape {mapped.shape}")


if __name__ == "__main__":
    main()
