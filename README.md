# LUTorch

[![CI](https://github.com/chinthana-w/LUTorch/actions/workflows/ci.yml/badge.svg)](https://github.com/chinthana-w/LUTorch/actions/workflows/ci.yml)

LUTorch is a pure-Python PyTorch package that simulates a memristor crossbar with a lookup table. `MemLinear` and `MemConv2d` quantize weights and inputs onto that table and sum the entries, in place of the products inside `torch.nn.Linear` and `torch.nn.Conv2d`. The backward pass is the ordinary dense or convolution backward (a straight-through estimator), not the derivative of the quantized lookup.

There is no C++ or CUDA extension in this repository. The gather is a normal PyTorch indexing op.

The bundled table is the pickled array checked in at `src/LUTorch/data/mapped_lut.pkl` (shape 256 by 1000). `LUTorch/utils/lis_to_lut.py` can rebuild a table from SPICE `.lis` files. Those listings are not in the repository, and this package does not re-run SPICE. The constants in `LUTorch.ref.memristor` (`RON`, `ROFF`, `G_STEPS`, `V_STEPS`, and a comment marking `LEVEL` as a VTEAM model) are the values stored with the code.

## Install

Python 3.10 or newer. The package depends on `torch>=2.2` and `numpy>=1.26`. NumPy is required because the bundled table is a NumPy pickle.

From a checkout, in a virtual environment that can install PyTorch:

```bash
python -m pip install .
```

Editable install:

```bash
python -m pip install -e .
```

To install a CPU build of PyTorch and then the package without letting pip replace it:

```bash
python -m pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

`requirements.txt` lists numpy, pytest, and ruff. It does not pin torch. `torch==2.15.0+cpu` has no Python 3.10 wheel (the CPU index stops at `2.14.1+cpu` for that interpreter), which is why a pin failed the 3.10 CI job. CI installs `"torch>=2.2"` from `https://download.pytorch.org/whl/cpu` with `--index-url`, so each job gets the newest CPU build its Python can install. That is not what `pip install .` selects: the package dependency is any `torch>=2.2`. On this Linux machine a clean `pip install .` resolved PyTorch to `2.15.0+cu132` (the default CUDA wheel). No GPU was visible (`torch.cuda.device_count()` was 0), and the import check ran on CPU. Install a CPU wheel yourself, then `pip install . --no-deps`, if you do not want the CUDA build.

PyPI already has project `lutorch` version **0.1.0** (author Chinthana Wimalasuriya, homepage this repository). That wheel is about 9 KB and does not contain the lookup table. It was uploaded by the `Release Python Wheel` workflow when pull request #5 merged to `main` (commit `6b4091d`, 2026-12-14 15:22 UTC). The run is [49320747323](https://github.com/chinthana-w/LUTorch/actions/runs/49320747323). Its `Publish to PyPI` step ran and logged `Uploading lutorch-0.1.0-py3-none-any.whl`; that step is skipped unless `PYPI_API_TOKEN` is set, so the secret was present. This branch is version **0.2.0** and was not uploaded. Until 0.2.0 is published, `pip install lutorch` installs 0.1.0, not this code. Install from the checkout. This pull request deletes that main-branch workflow, so a later push to `main` does not upload again.

The import name stays `LUTorch`. The distribution name on PyPI is `lutorch` (PEP 503 normalizes the case).

## Usage

This is `examples/quickstart.py`. It was run with seed 0, torch 2.15.0+cpu, on CPU:

```bash
python examples/quickstart.py
```

```python
import torch
from LUTorch import MemLinear, MemReLU, __version__, load_lut

torch.manual_seed(0)
lookup_table = torch.tensor(load_lut(), dtype=torch.float32)
layer = MemLinear(4, 2, lookup_table)
activation = MemReLU()
inputs = torch.tensor([[0.2, -0.4, 0.0, 0.8]], dtype=torch.float32)
print("LUTorch", __version__)
print(activation(layer(inputs)))
```

Output from that run:

```text
LUTorch 0.2.0
tensor([[1.0000, 0.2220]], grad_fn=<ClampBackward1>)
```

`load_lut()` reads the table shipped inside the installed package. `MemLinear` copies it into a buffer and stores it as float32, including when you pass the NumPy array directly. `module.to(device)` moves the table with the parameters.

A LeNet-style stack is in `examples/lenet_mem.py`. Run from the repository:

```bash
python examples/lenet_mem.py
```

With seed 0 that prints `torch.Size([2, 10])`. The module returns logits. Apply softmax yourself if you want probabilities. An earlier `LeNetMem` applied softmax inside `forward`, which double-counts under `CrossEntropyLoss`.

```python
from LUTorch.nn import MemConv2d, MemLinear, MemReLU
```

Weights and inputs are quantized over **[-1, 1]**. Values outside that interval use the edge bins. `MemReLU` clamps to **[0, 1]**. `MemConv2d` supports `groups=1`, `dilation=1`, and zero padding. Height and width may differ.

`examples/mnist_eval.py` loads a checkpoint and runs MNIST. The repository does not contain `weights/lenet_mnist.pth` (`*.pth` is gitignored), so the script stops with an error until you pass a real checkpoint. It needs `torchvision`, which is not a package dependency. The normalization in that script is the one the old `main.py` used, `Normalize((0.1307,), (0.3081,))`, which produces values outside [-1, 1].

## Devices

The layers are device-agnostic. The lookup table is a registered buffer, so `.to()`, `.cuda()`, and `.mps()` move it. float64 tables are stored as float32 because MPS has no float64. If an indexing, `unfold`, or convolution-backward op is not implemented on MPS, that op runs on CPU and the result is copied back.

Tests are parametrized over `cpu`, `cuda`, and `mps`. CUDA and MPS are skipped when `torch.cuda.is_available()` or `torch.backends.mps.is_available()` is false. `torch.autograd.gradcheck` runs on `MemReLU` (CPU, and CUDA when present). It is not applied to `MemLinear` or `MemConv2d`: inside a quantization bin the forward is constant, so finite differences are zero, while the backward returns the straight-through dense gradient. Those gradients are checked against `nn.Linear` and `nn.Conv2d`.

CI (`.github/workflows/ci.yml`) is GitHub-hosted `ubuntu-latest`, Python 3.10 and 3.12, CPU PyTorch only. It has no CUDA GPU and no Apple Metal.

**Apple Metal was verified on a Mac** (macOS 27.2.1, arm64, torch 2.16.0, Python 3.12.16). `torch.backends.mps.is_available()` was true. pytest: **29 passed, 12 skipped** (the skips are CUDA, plus `MemReLU` gradcheck on MPS because MPS has no float64). Lookup buffers moved with `.to("mps")`. `MemLinear` and `MemConv2d` forward and backward completed on `mps:0`. Layer agreement numbers from `python benchmarks/agreement.py --device mps --skip-mnist` matched the CPU table below to the printed precision. The full MNIST protocol on MPS (`python benchmarks/agreement.py --device mps`) also completed: dense accuracy **0.9703**, lookup accuracy **0.9687**, prediction agreement **0.9851**, logit cosine **0.991724** (torch 2.16.0; not bit-identical to the CPU 2.15.0+cpu run below). CUDA was still unavailable on that Mac and was not executed. The earlier Linux packaging environment had no GPU; CUDA paths remain unexecuted.

On a Mac or an NVIDIA machine:

```bash
python examples/check_devices.py
```

That prints which devices exist, runs a linear and a convolution forward and backward on each, then runs pytest and `benchmarks/agreement.py`.

## Agreement with ordinary PyTorch

No file in the git history states a "~95% agreement" (or any other accuracy percentage). The only evaluation script that was here, `main.py`, prints an MNIST accuracy from `weights/lenet_mnist.pth`, and that checkpoint is not in the repository. A search of the public web did not turn up a page that states the figure for this code. The comparison the tests and the model actually implement is the lookup-table layer versus `nn.Linear` / `nn.Conv2d` with the same weights.

Reproduce the numbers below with:

```bash
python benchmarks/agreement.py
```

The run that produced them was torch 2.15.0+cpu, Python 3.12, device `cpu`, seed 0. The protocol is fixed in the script and printed when it starts: inputs and the untrained weights are uniform on [-1, 1], biases uniform on [-0.1, 0.1], and both networks use `MemReLU`. MNIST pixels are scaled from [0, 1] to [-1, 1] (not the `main.py` normalization). The reference network is trained for 1 epoch, SGD, learning rate 0.1, momentum 0.9, batch 128. The seed is set again immediately before that model is constructed. Weights are then copied onto the lookup-table network. Nothing rescales the table to match the dense layer.

On this CPU the training epoch took 1.4 seconds. That is what the script printed (`elapsed_s 1.4`); it is not a general timing claim.

**Table versus the product of bin centers** (diagnostic only). Pearson and cosine correlation of the bundled table with `weight * voltage` at the bin centers were both **0.999119**. A least-squares fit `scale * product + shift` gave scale **1.02479** and shift about **0**. Relative L2 of the residual after that fit was **0.0420542**. The layers do not apply this fit, so a few percent of systematic scale error remains in the comparisons below.

**Single layers**, weights and inputs in [-1, 1]:

| Comparison | relative L2 | cosine | mean abs | max abs | fraction with abs error ≤ 0.75 |
| --- | --- | --- | --- | --- | --- |
| MemLinear, 128×64 → 32 | 0.0502805 | 0.999086 | 0.107037 | 0.542492 | 1 |
| MemConv2d, 16×3×16×16, kernel 3, padding 0 | 0.0479944 | 0.999171 | 0.067876 | 0.359175 | 1 |
| MemConv2d, same, padding 1 | 0.0483136 | 0.999159 | 0.0651938 | 0.359175 | 1 |

`1 - relative_L2` is about **0.950** for that linear layer and about **0.952** for the convolutions. That is arithmetic on the printed `relative_l2`, not a separate metric, and it was not a target. The fraction of outputs within 5% relative error was about **0.50** on these layers, because many outputs are near zero and a small absolute error is a large relative error. The old unit test's absolute tolerance of 0.75 (`LUTorch.ref.config.TOLERANCE`) covers every output in these three layer comparisons. It does not mean 95% of anything.

**Untrained LeNet**, 32 images, weights in [-1, 1]: logit cosine **0.952623**, Pearson **0.944553**, relative L2 **0.308585**, prediction agreement **0.5**. Thirty-two images is a small sample for a 10-way argmax.

**MNIST test set** (10,000 images) after the one epoch above. **0.000112547** of the trained parameter elements had absolute value greater than 1.

| Evaluation | Dense accuracy | Lookup accuracy | Prediction agreement | Logit cosine | Logit relative L2 |
| --- | --- | --- | --- | --- | --- |
| Weights copied as trained | 0.9724 | 0.9707 | 0.9828 | 0.988915 | 0.198131 |
| Both models' weights clamped to [-1, 1] | 0.9692 | 0.9705 | 0.9827 | 0.98877 | 0.200584 |

Prediction agreement is the fraction of test images where `argmax` of the two logit vectors matches. Accuracy is the fraction of labels each model gets right. These are not a reproduction of a documented 95% result. The lookup-table network's classification accuracy on this run was 97.07%, and it matched the dense network's class on 98.28% of the test images.

## Limitations

- The forward is a quantized lookup. `gradcheck` does not apply to it. Training uses straight-through gradients from `nn.Linear` / `nn.Conv2d`.
- Inputs or weights outside [-1, 1] saturate at the edge bins. `MemReLU` clamps to [0, 1], which is not the same as `nn.ReLU` once values exceed 1.
- `MemConv2d` does not implement groups, dilation, or non-zero padding modes.
- The SPICE listings used to build the table are not shipped. `load_lut` unpickles a file. Only unpickle tables you trust.
- `examples/mnist_eval.py` cannot report an accuracy until you supply a checkpoint. Do not treat the benchmark numbers above as that missing run: the benchmark trains its own reference network for one epoch, with a different input scaling.
- CUDA paths are implemented and covered by skipped tests. They were not executed in CI or on the Mac used for the Metal check. MPS was executed on that Mac (see Devices).

## Development

```bash
python -m pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
ruff check src tests benchmarks examples
pytest
```

CI lints and runs pytest on Python 3.10 and 3.12. Each job installs the newest CPU torch wheel that interpreter can use.

## Publishing

Do not expect a push to `main` to upload anything. `.github/workflows/publish.yml` runs only on a tag named `v*`. It builds an sdist and a wheel, runs `twine check`, checks that the tag matches `pyproject.toml` and `src/LUTorch/_version.py`, checks that the wheel contains `mapped_lut.pkl`, and publishes with PyPI trusted publishing (OpenID Connect). It does not use a PyPI API token.

The maintainer still has to do this once. Nobody else can finish it from the workflow file:

1. This repository is already public (`chinthana-w/LUTorch`). No visibility change is required.
2. On PyPI, open the existing project `lutorch` (the 0.1.0 release). You need to be an owner of that project. Do not create a second project under another name.
3. Add a trusted publisher: owner `chinthana-w`, repository `LUTorch`, workflow filename `publish.yml`, environment name `pypi`.
4. On GitHub, create an environment named `pypi` (Settings → Environments). The name has to match the workflow. Optional: require a reviewer so a tag does not publish by itself.
5. Keep `version` in `pyproject.toml` identical to `__version__` in `src/LUTorch/_version.py`. Tag `v0.2.0` (or the version you actually set) and push the tag. The workflow uploads that version. Pushing the branch does not.

The previous `release.yml` uploaded on every push to `main` when `PYPI_API_TOKEN` was set. Pull request #5 made that workflow start again: GitHub had been rejecting the file because `secrets` is not allowed in an `if` condition. The first successful run after that fix is the 0.1.0 upload linked above. This pull request removes `release.yml`. Do not add the token back for the new workflow.

## License

`LICENSE` is the MIT license, copyright 2024 Chinthana Wimalasuriya.

There was no `LICENSE` file in the tree this change started from. The README at commit `c45c822` said the project was MIT, and `setup.py` carried the MIT classifier, but the license text was not in the repository. The MIT text was added so the package can be installed and redistributed. Replace `LICENSE` if you want a different license, and say so before publishing.
