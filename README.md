# smart-spi-napari

[![License: MIT](https://img.shields.io/github/license/obandomarcos/smart-spi-napari?color=green)](https://github.com/obandomarcos/smart-spi-napari/blob/main/LICENSE)
[![TestPyPI](https://img.shields.io/pypi/v/smart-spi-napari?pypiBaseUrl=https%3A%2F%2Ftest.pypi.org&label=TestPyPI&color=green)](https://test.pypi.org/project/smart-spi-napari/)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fobandomarcos%2Fsmart-spi-napari%2Fmain%2Fpyproject.toml&color=green)](https://github.com/obandomarcos/smart-spi-napari/blob/main/pyproject.toml)
[![tests](https://github.com/obandomarcos/smart-spi-napari/actions/workflows/test_and_deploy.yml/badge.svg)](https://github.com/obandomarcos/smart-spi-napari/actions/workflows/test_and_deploy.yml)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/smart-spi-napari)](https://napari-hub.org/plugins/smart-spi-napari)

**Single-pixel imaging in napari.** Project patterns with a DMD, record one
detector channel, reconstruct the image — classically or with learned priors.
Runs fully simulated without a microscope, and reconstructs measurements
recorded elsewhere.

<!-- Images use absolute raw.githubusercontent.com URLs so they also render on
PyPI and the napari hub, which cannot resolve paths relative to the repo.
Figures are generated with python docs/make_figures.py -->

## Install

In a fresh environment:

```bash
conda create -n spi python=3.11 -y
conda activate spi
pip install "smart-spi-napari[all]"         # plugin + napari with a Qt backend
```

`[all]` installs napari; drop it if napari is already installed. Other extras:

```bash
pip install "smart-spi-napari[learned]"     # + PyTorch for DPIR, DPS, DDS (weights: see Methods)
pip install "smart-spi-napari[hardware]"    # + NI-DAQ drivers (Windows only; Vialux ALP-4.3 API separately)
```

From source (editable, for development):

```bash
git clone https://github.com/obandomarcos/smart-spi-napari.git
cd smart-spi-napari
pip install -e ".[all,testing]"
```

Check the install:

```bash
smart-spi --self-test    # simulated acquire -> reconstruct, no GUI
smart-spi --simulate     # opens napari with the plugin, no hardware needed
```

You can also start plain `napari` and open the plugin from the **Plugins** menu.

**WSL:** the napari window needs a display. WSLg (Windows 11) provides one out
of the box. On older setups, run an X server on Windows. `--self-test` works
without a display.

## Simulated reconstruction in five steps

```bash
smart-spi --simulate                  # add --noise 0.004 for detector noise,
                                      # --phantom NAME|PATH to choose the object
```

The plugin docks as four tabs, used left to right:

![The four tabs of the SMART-SPI widget: Acquisition, Patterns, Measure and Reconstruct](https://raw.githubusercontent.com/obandomarcos/smart-spi-napari/main/docs/images/interface.png)

| Tab | Do | Notes |
| --- | --- | --- |
| **Acquisition** | **Initialize DMD** | Needed before building patterns, also simulated. |
| **Patterns** | Order **32**, type **Hadamard** → **Build and load patterns** | Order = image side; order² patterns. **Sampling ratio s/N** < 1 projects only s of the N = order² patterns (Hadamard: lowest sequency first; others: first s); reconstruct with ridge, TV, DPIR, DPS or DDS. *Random* for a non-orthogonal set. |
| **Measure** | **Measure with parameters**, then **Show simulated target** | Adds `stack` (one value per pattern) and `target (simulated)`. |
| **Reconstruct** | Pick a method → **Reconstruct image** | Each run adds a numbered layer (`reconstruction (tv)`, `… #2`, …); `stack` stays selected, so just press again. |
| **Measure** | **Save measurement** | Writes `<layer>.mat`, which **Load measurement…** reads back. |

Compare results with **View → Grid**: all methods share one intensity scale.
A good first comparison on noisy data: Backprojection vs TV vs DPIR.

## Your own measurements

**Measure** tab → **Your own data**:

| Button | File holds | Shape |
| --- | --- | --- |
| **Load pattern matrix…** | the projected patterns (skip if they are a set the Patterns tab builds — build it instead) | `(n_patterns, side²)` or `(n_patterns, side, side)` |
| **Load measurement…** | one detector value per pattern | `n_patterns` values, any shape |
| **Load ground truth…** | a reference image (colour → grayscale, resampled to `side × side`); **in simulation it becomes the measured object** | any 2-D image |

Formats: `.mat` (v5/v7), `.npy`, `.npz`, `.csv`, `.txt`; images also `.png`,
`.tif`, `.jpg`, …. Multi-variable files are searched for `a`/`y`/`measurement`
(measurement), `M`/`Mmatrix`/`H`/`A` (matrix) or `x`/`truth`/`gt`/`image`
(ground truth); a single numeric variable is read whatever its name.

**Get the ordering right** — a mismatch gives a scrambled image, not an error:

- `y[k]` is the reading for pattern `M[k]`.
- Each row of `M` is a pattern flattened **row-major**: `p.reshape(-1)` in
  numpy, `reshape(p.', 1, [])` in MATLAB. Or save the `(n, side, side)` stack.
- Values as projected: `0/1`, or `±1` for differential (pos − neg) signals.
- Detector units don't matter. Fewer patterns than `side²` is fine; then use
  ridge, TV, DPIR, DPS or DDS rather than backprojection.

From Python:

```python
from smart_spi_napari.processors.user_data import load_measurement, load_pattern_matrix
from smart_spi_napari.processors.reconstruction import reconstruct

M, y = load_pattern_matrix("patterns.mat"), load_measurement("signal.csv")
side = int(M.shape[1] ** 0.5)
image = reconstruct(M, y, (side, side), method="tv", weight=0.02)
```

(`CSpattern("hadamard", order).Mmatrix` from
`smart_spi_napari.processors.patternGeneration` gives the plugin's own sets.)

## Methods

| Method | Use when | Parameters (default) |
| --- | --- | --- |
| **Backprojection** | Full, low-noise data. Pseudo-inverse `M⁺y` (= `Mᵀy` for Hadamard). | — |
| **Ridge** | Random or undersampled patterns. | alpha (0.01): 1e-3 … 1e-1 |
| **TV** | Noisy, piecewise-smooth objects. | weight (0.02) ≈ noise / image range; iterations (60) |
| **DPIR** | Noisy data, natural-looking images. DRUNet plug-and-play. | noise level (0.02), relative to image range |
| **DPS** | Diffusion posterior sampling. | prior; guidance (10): raise if it ignores the data, lower if it overshoots; samples (4) |
| **DDS** | Diffusion sampling exactly consistent with the data. | prior; samples (4) |

![Reconstruction methods compared, with and without detector noise](https://raw.githubusercontent.com/obandomarcos/smart-spi-napari/main/docs/images/methods.png)

**Learned priors.** DPIR/DPS/DDS need PyTorch (`[learned]`) and pretrained
weights. The weights are **not included in the pip package** (over 1 GB):
download them from Zenodo ([doi:10.5281/zenodo.25186176](https://zenodo.org/records/25186176)). Then place
them in the installed package's `smart_spi_napari/weights/` folder, or point the
environment variables at the files:

| Prior | File | Override |
| --- | --- | --- |
| DRUNet (DPIR) | [`drunet_gray.pth`](https://zenodo.org/records/25186176/files/drunet_gray.pth?download=1) (131 MB) | `SMARTSPI_DRUNET_PATH` |
| MNIST, 32×32 (DPS/DDS) | [`mnist_diffusion_size32_steps200.pt`](https://zenodo.org/records/25186176/files/mnist_diffusion_size32_steps200.pt?download=1) (6 MB) | `SMARTSPI_DIFFUSION_PATH` |
| PCam, 128×128 (DPS/DDS) | [`pcam_diffusion_128.pt`](https://zenodo.org/records/25186176/files/pcam_diffusion_128.pt?download=1) (1.1 GB) | `SMARTSPI_DIFFUSION_PATH` |

For example, into the installed package:

```bash
W=$(python -c "import smart_spi_napari, pathlib; p = pathlib.Path(smart_spi_napari.__file__).parent / 'weights'; p.mkdir(exist_ok=True); print(p)")
wget "https://zenodo.org/records/25186176/files/drunet_gray.pth?download=1" -O "$W/drunet_gray.pth"
wget "https://zenodo.org/records/25186176/files/mnist_diffusion_size32_steps200.pt?download=1" -O "$W/mnist_diffusion_size32_steps200.pt"
```

DRUNet is the denoiser of [DPIR](https://github.com/cszn/DPIR). The Zenodo
record also holds experimental SPI measurements (`.mat`) and an example notebook.

The prior need not match the image size — the diffusion estimate is resampled to
the reconstruction grid (*Auto* picks the nearest resolution). A prior only helps
as far as the object resembles its training data: on heavily undersampled data a
mismatched prior (MNIST for a natural image) can lose to ridge or TV. Cost scales
with *Posterior samples*; use a GPU above order 64.

## Command line

```text
smart-spi [--simulate | --hardware]   real devices if available, else simulated
          --noise SIGMA               simulated detector noise
          --phantom NAME|PATH         simulated object (--list-phantoms)
          --self-test | --check       headless pipeline test / off-screen widget build
          --build-matrices [ORDERS]   precompute pattern matrices (e.g. 8,16,32,64)
          --clear-matrix-cache
          --safe-gl | --no-safe-gl    OpenGL workaround (see below)
```

`SMARTSPI_SIMULATE=1` forces simulation also from napari's Plugins menu;
`SMARTSPI_CACHE_DIR` moves the matrix cache (default
`~/.cache/smart-spi-napari/matrices`). Build matrices before an experiment:
order 64 is 16 MB, order 128 is 256 MB, and the padded DMD stack at order 128
needs ~12 GB of RAM.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Measurement has N points but the pattern matrix has M rows` | Select the measurement layer; build or load its matching pattern set. |
| Scrambled image from your own data | Check the [ordering rules](#your-own-measurements). |
| `… requires … weights` | Download them from [Zenodo](https://zenodo.org/records/25186176) into `smart_spi_napari/weights/`, or set the env variable. |
| `PytorchStreamReader failed … central directory` | Truncated checkpoint (interrupted copy); copy it again. |
| `.mat` won't load (v7.3) | Re-save in MATLAB with `save(..., '-v7')`. |
| napari aborts at start on Linux/WSL (`'NoneType' object has no attribute 'decode'`) | Launch with `smart-spi` (auto-applies `--safe-gl`), not from the Plugins menu. |

## Development

```bash
pip install -e ".[learned,testing]"
pytest                               # simulated backends; learned tests skip without torch/weights
python docs/make_figures.py          # regenerate README figures after UI changes
```

Code: `widget/` (one module per tab), `processors/reconstruction.py` (all methods
behind `reconstruct()`), `processors/user_data.py` (file loaders), `hardware.py`
(simulator). `tests/` holds research scripts; the test suite is `_tests/`.

MIT licensed. [File an issue](https://github.com/obandomarcos/smart-spi-napari/issues)
with a description of the problem.
