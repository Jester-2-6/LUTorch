"""Agreement between lookup-table layers and ordinary PyTorch layers.

The repository does not contain a ``~95%`` figure, a notebook, or the
``weights/lenet_mnist.pth`` checkpoint that ``examples/mnist_eval.py``
expects (``*.pth`` is gitignored). The comparison this script measures is
the one the code itself implements: a lookup-table layer versus
``nn.Linear`` / ``nn.Conv2d`` with the same weights.

Protocol (fixed; the script prints every value it used):

- Seed 0.
- Bundled lookup table from ``load_lut()``, stored as float32.
- Layer and untrained-network inputs and weights drawn uniformly from
  ``[-1, 1]``, which is the interval the table quantizes. Biases are
  uniform on ``[-0.1, 0.1]``.
- The network uses ``MemReLU`` on both sides, so the activation is not part
  of the difference. The reference convolutions and linear layers are the
  stock PyTorch modules.
- MNIST, when not skipped: one epoch of SGD (lr 0.1, momentum 0.9, batch
  128) on the reference network. Pixels are scaled from ``[0, 1]`` to
  ``[-1, 1]``. Labels are the MNIST digits. The seed is set again
  immediately before this model is constructed. After training, weights
  are copied onto the lookup-table network and both are evaluated on the
  full test set. A second evaluation clamps those trained weights to
  ``[-1, 1]`` on both models, so the remaining difference is the table
  rather than out-of-range saturation.

Nothing here rescales the lookup table to match the dense layer. A
least-squares fit of the table against the product of bin centers is
printed only as a diagnostic.

    python benchmarks/agreement.py
    python benchmarks/agreement.py --skip-mnist
"""

from __future__ import annotations

import argparse
import gzip
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn

from LUTorch import MemConv2d, MemLinear, MemReLU, load_lut

SEED = 0
MNIST_EPOCHS = 1
MNIST_BATCH = 128
MNIST_LR = 0.1
MNIST_MOMENTUM = 0.9
CACHE = Path(__file__).resolve().parent / ".cache" / "mnist"
MNIST_BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)


class LeNetExact(nn.Module):
    """Same layout as examples/lenet_mem.py, with nn.Conv2d and nn.Linear."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.relu = MemReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.reshape(x.shape[0], -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


class LeNetMem(nn.Module):
    def __init__(self, lut: torch.Tensor) -> None:
        super().__init__()
        self.conv1 = MemConv2d(1, 6, 5, lut)
        self.relu = MemReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = MemConv2d(6, 16, 5, lut)
        self.fc1 = MemLinear(16 * 4 * 4, 120, lut)
        self.fc2 = MemLinear(120, 84, lut)
        self.fc3 = MemLinear(84, 10, lut)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.reshape(x.shape[0], -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


def _flat(value: torch.Tensor) -> torch.Tensor:
    return value.detach().float().reshape(-1)


def pearson(left: torch.Tensor, right: torch.Tensor) -> float:
    a = _flat(left)
    b = _flat(right)
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12))


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    a = _flat(left)
    b = _flat(right)
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12))


def report(name: str, approx: torch.Tensor, exact: torch.Tensor, predictions: bool = False) -> None:
    diff = (approx - exact).detach().float()
    exact_f = exact.detach().float()
    rel = diff.abs() / exact_f.abs().clamp_min(1e-6)
    print(f"  {name}")
    print(f"    max_abs {float(diff.abs().max()):.6g}")
    print(f"    mean_abs {float(diff.abs().mean()):.6g}")
    print(f"    relative_l2 {float(diff.norm() / exact_f.norm().clamp_min(1e-12)):.6g}")
    print(f"    cosine {cosine(approx, exact):.6g}")
    print(f"    pearson {pearson(approx, exact):.6g}")
    print(f"    frac_within_5pct_rel {float((rel <= 0.05).float().mean()):.6g}")
    print(f"    frac_within_atol_0.75 {float((diff.abs() <= 0.75).float().mean()):.6g}")
    if predictions:
        agree = approx.argmax(dim=-1).eq(exact.argmax(dim=-1)).float().mean()
        print(f"    prediction_agreement {float(agree):.6g}")


def copy_parameters(src: nn.Module, dst: nn.Module) -> None:
    src_params = dict(src.named_parameters())
    with torch.no_grad():
        for name, param in dst.named_parameters():
            param.copy_(src_params[name])


def load_parameters(model: nn.Module, values: dict[str, torch.Tensor], clamp: bool) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            data = values[name]
            if clamp:
                data = data.clamp(-1, 1)
            param.copy_(data)


def fraction_outside_unit_interval(model: nn.Module) -> float:
    total = 0
    outside = 0
    for param in model.parameters():
        total += param.numel()
        outside += int((param.detach().abs() > 1).sum().item())
    return outside / total if total else 0.0


def table_diagnostic(table: torch.Tensor) -> None:
    steps, voltages = table.shape
    weight = torch.linspace(-1, 1, steps)
    voltage = torch.linspace(-1, 1, voltages)
    product = weight[:, None] * voltage[None, :]
    flat_product = product.reshape(-1)
    flat_table = table.reshape(-1).float()
    design = torch.stack([flat_product, torch.ones_like(flat_product)], dim=1)
    solution = torch.linalg.lstsq(design, flat_table.unsqueeze(1)).solution.squeeze(1)
    scale, shift = float(solution[0]), float(solution[1])
    fitted = (scale * product + shift).reshape(-1)
    scale_only = float((flat_table @ flat_product) / flat_product.square().sum().clamp_min(1e-12))
    print("table versus product of bin centers (diagnostic only; layers do not apply this fit)")
    print(f"  shape {tuple(table.shape)} dtype {table.dtype}")
    print(f"  table min {float(table.min()):.6g} max {float(table.max()):.6g}")
    print(f"  pearson(table, weight*voltage) {pearson(table, product):.6g}")
    print(f"  cosine(table, weight*voltage) {cosine(table, product):.6g}")
    print(f"  least_squares scale {scale:.6g} shift {shift:.6g}")
    residual = flat_table - fitted
    print(
        "  relative_l2 after affine fit "
        f"{float(residual.norm() / flat_table.norm().clamp_min(1e-12)):.6g}"
    )
    print(f"  through-origin scale {scale_only:.6g}")


def layer_agreement(table: torch.Tensor, device: torch.device) -> None:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    inputs = torch.empty(128, 64).uniform_(-1, 1, generator=generator).to(device)
    weight = torch.empty(32, 64).uniform_(-1, 1, generator=generator).to(device)
    bias = torch.empty(32).uniform_(-0.1, 0.1, generator=generator).to(device)
    exact = nn.Linear(64, 32).to(device)
    approx = MemLinear(64, 32, table).to(device)
    with torch.no_grad():
        exact.weight.copy_(weight)
        exact.bias.copy_(bias)
        approx.weight.copy_(weight)
        approx.bias.copy_(bias)
    with torch.no_grad():
        report("MemLinear 128x64 -> 32, uniform [-1, 1]", approx(inputs), exact(inputs))

    images = torch.empty(16, 3, 16, 16).uniform_(-1, 1, generator=generator).to(device)
    conv_w = torch.empty(8, 3, 3, 3).uniform_(-1, 1, generator=generator).to(device)
    conv_b = torch.empty(8).uniform_(-0.1, 0.1, generator=generator).to(device)
    for padding, label in ((0, "padding 0"), (1, "padding 1")):
        exact_conv = nn.Conv2d(3, 8, 3, padding=padding).to(device)
        approx_conv = MemConv2d(3, 8, 3, table, padding=padding).to(device)
        with torch.no_grad():
            exact_conv.weight.copy_(conv_w)
            exact_conv.bias.copy_(conv_b)
            approx_conv.weight.copy_(conv_w)
            approx_conv.bias.copy_(conv_b)
            report(
                f"MemConv2d 16x3x16x16, k=3, {label}",
                approx_conv(images),
                exact_conv(images),
            )


def network_agreement(table: torch.Tensor, device: torch.device) -> None:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    exact = LeNetExact()
    with torch.no_grad():
        for param in exact.parameters():
            if param.ndim == 1:
                param.uniform_(-0.1, 0.1, generator=generator)
            else:
                param.uniform_(-1, 1, generator=generator)
    exact = exact.to(device)
    approx = LeNetMem(table).to(device)
    copy_parameters(exact, approx)
    images = torch.empty(32, 1, 28, 28).uniform_(-1, 1, generator=generator).to(device)
    with torch.no_grad():
        report(
            "LeNet logits, untrained, weights in [-1, 1], 32 images",
            approx(images),
            exact(images),
            predictions=True,
        )


def _read_idx_images(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    magic = int.from_bytes(raw[0:4], "big")
    if magic != 2051:
        raise ValueError(f"{path} is not an IDX image file (magic {magic})")
    count = int.from_bytes(raw[4:8], "big")
    rows = int.from_bytes(raw[8:12], "big")
    cols = int.from_bytes(raw[12:16], "big")
    pixels = torch.frombuffer(bytearray(raw[16:]), dtype=torch.uint8).reshape(count, 1, rows, cols)
    return pixels.float().div_(255).mul_(2).sub_(1)


def _read_idx_labels(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    magic = int.from_bytes(raw[0:4], "big")
    if magic != 2049:
        raise ValueError(f"{path} is not an IDX label file (magic {magic})")
    count = int.from_bytes(raw[4:8], "big")
    labels = torch.frombuffer(bytearray(raw[8:]), dtype=torch.uint8).long()
    if labels.numel() != count:
        raise ValueError(f"{path} label count {labels.numel()} != header {count}")
    return labels


def download_mnist() -> dict[str, torch.Tensor]:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in MNIST_FILES:
        destination = CACHE / name
        if destination.is_file() and destination.stat().st_size > 0:
            continue
        url = MNIST_BASE + name
        print(f"  downloading {url}")
        urllib.request.urlretrieve(url, destination)
    return {
        "train_x": _read_idx_images(CACHE / MNIST_FILES[0]),
        "train_y": _read_idx_labels(CACHE / MNIST_FILES[1]),
        "test_x": _read_idx_images(CACHE / MNIST_FILES[2]),
        "test_y": _read_idx_labels(CACHE / MNIST_FILES[3]),
    }


def _batches(images: torch.Tensor, labels: torch.Tensor, batch: int, order: torch.Tensor):
    for start in range(0, order.numel(), batch):
        index = order[start : start + batch]
        yield images[index], labels[index]


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float(logits.argmax(dim=-1).eq(labels).float().mean())


def mnist_agreement(table: torch.Tensor, device: torch.device, epochs: int) -> None:
    data = download_mnist()
    torch.manual_seed(SEED)
    exact = LeNetExact().to(device)
    approx = LeNetMem(table).to(device)
    optimizer = torch.optim.SGD(exact.parameters(), lr=MNIST_LR, momentum=MNIST_MOMENTUM)
    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(SEED)
    n_train = data["train_x"].shape[0]
    started = time.perf_counter()
    exact.train()
    for epoch in range(epochs):
        order = torch.randperm(n_train, generator=generator)
        total_loss = 0.0
        seen = 0
        for images, labels in _batches(data["train_x"], data["train_y"], MNIST_BATCH, order):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(exact(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * labels.shape[0]
            seen += labels.shape[0]
        print(
            f"  epoch {epoch + 1}/{epochs} mean_loss {total_loss / seen:.6g} "
            f"elapsed_s {time.perf_counter() - started:.1f}"
        )
    outside = fraction_outside_unit_interval(exact)
    print(f"  fraction of trained parameter elements with abs(value) > 1: {outside:.6g}")
    trained = {name: param.detach().cpu().clone() for name, param in exact.named_parameters()}

    def evaluate(tag: str, clamp: bool) -> None:
        load_parameters(exact, trained, clamp=clamp)
        load_parameters(approx, trained, clamp=clamp)
        exact.eval()
        approx.eval()
        exact_logits = []
        approx_logits = []
        labels_all = []
        order = torch.arange(data["test_x"].shape[0])
        with torch.no_grad():
            for images, labels in _batches(data["test_x"], data["test_y"], 256, order):
                images = images.to(device)
                exact_logits.append(exact(images).cpu())
                approx_logits.append(approx(images).cpu())
                labels_all.append(labels)
        exact_out = torch.cat(exact_logits)
        approx_out = torch.cat(approx_logits)
        labels = torch.cat(labels_all)
        print(f"  {tag}")
        print(f"    exact_accuracy {accuracy(exact_out, labels):.6g}")
        print(f"    lut_accuracy {accuracy(approx_out, labels):.6g}")
        report("test logits", approx_out, exact_out, predictions=True)

    evaluate("MNIST test, weights copied as trained", clamp=False)
    evaluate("MNIST test, both models' weights clamped to [-1, 1]", clamp=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-mnist", action="store_true")
    parser.add_argument("--epochs", type=int, default=MNIST_EPOCHS)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is false")
    mps = getattr(torch.backends, "mps", None)
    if device.type == "mps" and not (mps is not None and mps.is_available()):
        raise SystemExit("MPS was requested but it is not available")

    print(f"torch {torch.__version__}")
    print(f"device {device.type}")
    print(f"seed {SEED}")
    print(f"mnist_epochs {args.epochs} batch {MNIST_BATCH} lr {MNIST_LR} momentum {MNIST_MOMENTUM}")
    table = torch.tensor(load_lut(), dtype=torch.float32)
    print("bundled lookup")
    table_diagnostic(table.to(device) if device.type == "cpu" else table)
    print("layer agreement")
    layer_agreement(table, device)
    print("untrained network agreement")
    network_agreement(table, device)
    if args.skip_mnist:
        print("mnist skipped")
        return
    print("mnist")
    mnist_agreement(table, device, args.epochs)


if __name__ == "__main__":
    main()
