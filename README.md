# smart-spi-napari

[![License MIT](https://img.shields.io/pypi/l/smart-spi-napari.svg?color=green)](https://github.com/obandomarcos/smart-spi-napari/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/smart-spi-napari.svg?color=green)](https://pypi.org/project/smart-spi-napari)
[![Python Version](https://img.shields.io/pypi/pyversions/smart-spi-napari.svg?color=green)](https://python.org)
[![tests](https://github.com/obandomarcos/smart-spi-napari/workflows/tests/badge.svg)](https://github.com/obandomarcos/smart-spi-napari/actions)
[![codecov](https://codecov.io/gh/obandomarcos/smart-spi-napari/branch/main/graph/badge.svg)](https://codecov.io/gh/obandomarcos/smart-spi-napari)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/smart-spi-napari)](https://napari-hub.org/plugins/smart-spi-napari)

**Single-pixel imaging in napari: project structured patterns with a DMD, read one
detector channel, and reconstruct the image — with a full simulator so you can try
it without a microscope.**

![The SMART-SPI widget docked in napari, showing a reconstruction](docs/images/overview.png)

<<<<<<< HEAD
<!-- napari hub note: the hub shows the first image in this file on the plugin's
preview card, but it does not resolve relative paths. Before publishing, swap the
src above for an absolute URL:
https://raw.githubusercontent.com/<user>/<repo>/main/docs/images/overview.png -->

## What it does

=======
<!-- Images use relative paths and markdown syntax on purpose. Raw <img> tags with
relative src are not rewritten to the authenticated asset URL in a private repo,
so they render as broken there; ![](...) works. If this repo is ever made public
and listed on the napari hub, the hub does not resolve relative paths at all --
switch them to absolute raw.githubusercontent.com URLs at that point (they only
work once the repo is public). -->

<!-- The figures are generated: python docs/make_figures.py -->

## What it does

>>>>>>> ece74f833eaaaffb14fe362319c5e1dc17c45b5d
A single-pixel (compressive-sensing) microscope has no camera. A digital
micromirror device (DMD) projects a sequence of binary patterns onto the sample,
and a single detector records one number per pattern — the inner product of that
pattern with the object. The image is then recovered computationally from the
measurement vector `y = M x`, where each row of `M` is a projected pattern.

![From object to reconstruction: the five stages of a single-pixel acquisition](docs/images/workflow.png)

*The whole loop, as the plugin runs it. The object is never imaged directly —
only the trigger and detector traces in step 3 are ever measured, one value per
projected pattern, and the picture in step 5 is computed from them.*

`smart-spi-napari` puts that whole loop inside napari:

- **Build patterns** — Hadamard, scrambled Hadamard or random (Bernoulli) sets at
  orders from 4×4 up to 256×256, placed on the DMD with a configurable square
  size, centre, rotation, projection time and optional inversion.
- **Measure** — projects the sequence, samples the detector with an NI-DAQ card
  (trigger on one channel, signal on the other), and chops the raw waveform into
  one value per pattern. Acquisition runs in a worker thread, so napari stays
  responsive.
- **Reconstruct** — recovers the image and adds it as a napari layer, next to a
  1D plot of the raw measurement for the selected layer.
- **Save** — writes the measurement to MATLAB `.mat`; the plugin also reads and
  writes `.npy` layers through napari's normal open/save dialogs.

It was written for a two-photon single-pixel setup (Vialux ALP-4.3 DMD + NI-DAQ),
but the acquisition, pattern and reconstruction code is generic single-pixel
imaging.

### Reconstruction methods

Selectable in the **Measure** tab, all on the same intensity scale (the operator
is normalised by the largest eigenvalue of `Mᵀ M`), so switching method changes
the image, not its brightness:

| Method | What it does |
| --- | --- |
| **Backprojection** | Adjoint `Mᵀ y`. Exact for a full Hadamard set without noise; no regularisation. |
| **Ridge** | Tikhonov least squares (conjugate gradient). Helps on non-orthogonal or undersampled pattern sets; on full Hadamard it only rescales. |
| **Total variation** | TV via FISTA. Edge preserving, best on noisy data, slower. |

![Reconstruction methods compared, with and without detector noise](docs/images/methods.png)

*Hadamard sensing is exact, so without noise backprojection recovers the object
to numerical precision and the regularisers only cost a little bias. Add
detector noise and TV pulls ahead. Ridge is uniform shrinkage on an orthogonal
set like this one — it earns its place on non-orthogonal or undersampled
patterns, where it took RMSE from 0.41 to 0.28 in the same test.*

The menu also lists **DPIR**, **DPS** and **DDS** (learned and diffusion-based
priors). These are planned and currently raise `NotImplementedError`.

Only the parameters the selected method uses stay enabled — `Ridge alpha` for
ridge, `TV weight` and `TV iterations` for TV. Each method writes to its own
layer (`reconstruction (tv)`, …), so results can be compared side by side
instead of overwriting each other.

### Layout of the code

The widget is one module per stage of the experiment, each an independent
`QWidget` driving the shared `AcquisitionProcessor`, so a panel can be used on
its own or rearranged:

| Module | Widget | Tab |
| --- | --- | --- |
| `widget/acquisition.py` | `AcquisitionWidget` | **Acquisition** — DMD connection, NI-DAQ channels and sampling, projection timing |
| `widget/pattern.py` | `PatternWidget` | **Patterns** — basis and order, placement on the DMD, loaded sequences |
| `widget/measurement.py` | `MeasurementWidget` | **Measure** — run the acquisition, inspect the trace, save |
| `widget/reconstruction.py` | `ReconstructionWidget` | **Reconstruct** — method, parameters, run |
| `widget/main.py` | `MainWidget` | the dockable container |

Supporting modules: `widget/style.py` (shared look and feel), `widget/plot.py`
(the 1D trace), `widget/widget_settings.py` (spin box and combo helpers),
`widget/base.py` + `widget/util.py` (matplotlib canvas themed to match napari).
`widget/_acquisition_widget.py` still re-exports every old name, so existing
scripts keep working.

Styling is derived from the *current napari theme* rather than hard-coded:
colours come from `napari.utils.theme` and font sizes are relative to the
theme's own `font_size`, so the plugin follows napari between light and dark
and respects its font scaling instead of pinning pixel sizes.

## Quick start — no hardware needed

```bash
pip install smart-spi-napari
smart-spi --simulate
```

This opens napari with the widget docked and simulated devices in place. The
four tabs follow the experiment in order — work left to right.

### 1. Acquisition — connect the devices

<<<<<<< HEAD
<img src="docs/images/panel-acquisition.png" width="380" alt="The Acquisition tab: device, detector and timing settings">
=======
![The Acquisition tab: device, detector and timing settings](docs/images/panel-acquisition.png)
>>>>>>> ece74f833eaaaffb14fe362319c5e1dc17c45b5d

Press **Initialize DMD** first; building a pattern sequence needs a connected
device. The banner at the top always says which backends are driving the
plugin, so a simulated run can never be mistaken for a real one. In simulation
the detector channels are named `SimDev1/…` and are already selected, so
nothing else has to be set here.

### 2. Patterns — choose what gets projected

<<<<<<< HEAD
<img src="docs/images/panel-patterns.png" width="380" alt="The Patterns tab: pattern set, placement on the DMD, loaded sequences">
=======
![The Patterns tab: pattern set, placement on the DMD, loaded sequences](docs/images/panel-patterns.png)
>>>>>>> ece74f833eaaaffb14fe362319c5e1dc17c45b5d

Pick an order and a pattern type — the line underneath tells you how many
patterns that implies, which is what the acquisition time scales with. Order 4
is the default and reconstructs to 4×4 pixels; pick 32 or 64 to see a real
image. **Build and load patterns** generates the set and uploads it, and the
sequence appears in the list at the bottom. *Load sequence from folder…* takes
a directory of pattern images instead.

### 3. Measure — run the acquisition

<<<<<<< HEAD
<img src="docs/images/panel-measure.png" width="380" alt="The Measure tab: acquire, save and the trace of the selected layer">
=======
![The Measure tab: acquire, save and the trace of the selected layer](docs/images/panel-measure.png)
>>>>>>> ece74f833eaaaffb14fe362319c5e1dc17c45b5d

**Measure with parameters** projects the sequence, samples the detector and
chops the trace into one value per pattern, adding it as the `stack` layer.
The plot at the bottom shows whichever layer is selected in napari. *Show
simulated target* adds the ground truth for comparison — simulation only.

### 4. Reconstruct — recover the image

<<<<<<< HEAD
<img src="docs/images/panel-reconstruct.png" width="380" alt="The Reconstruct tab: method, parameters and run">
=======
![The Reconstruct tab: method, parameters and run](docs/images/panel-reconstruct.png)
>>>>>>> ece74f833eaaaffb14fe362319c5e1dc17c45b5d

Choose a method and press **Reconstruct image**. Only the parameters that
method uses stay enabled, and each method writes to its own layer, so you can
switch between `reconstruction (backprojection)` and `reconstruction (tv)` in
the layer list to compare them on the same data.

To check an install without any GUI at all:

```bash
smart-spi --self-test
# Running simulated acquisition, Hadamard order 8...
# OK: acquire -> chop -> reconstruct recovers the phantom.
```

## Installation

Install via [pip]:

    pip install smart-spi-napari

or from within napari via **Plugins → Install/Uninstall Plugins**.

Everything above works on Windows, macOS and Linux against the simulated
backends. To drive the real microscope you additionally need the Windows-only
device stack, plus the Vialux ALP-4.3 API installed separately (it is not on
PyPI):

    pip install "smart-spi-napari[hardware]"

## Usage

The widget appears in napari under **Plugins → SMART-SPI → SMART-SPI
Acquisition**, or you can launch napari with it already docked:

    smart-spi                 # napari + the acquisition widget docked
    smart-spi --simulate      # force the simulated DMD / NI-DAQ
    smart-spi --hardware      # force the real devices
    smart-spi --check         # build the widget off-screen and exit (CI-safe)
    smart-spi --self-test     # full simulated acquisition, no napari, no Qt
    smart-spi --safe-gl       # force the OpenGL workaround described below
    smart-spi --build-matrices  # precompute measurement matrices, then exit

`python -m smart_spi_napari` does the same thing.

With no flags the launcher auto-detects: it uses the real DMD and NI-DAQ when
this machine can drive them, and the simulated backends otherwise. Setting
`SMARTSPI_SIMULATE=1` forces simulation, including when the widget is opened from
napari's Plugins menu.

### Precomputing the measurement matrices

A measurement matrix has `order²` rows of `order²` entries, so it grows as
`order⁴`: order 64 is 16 MB, order 128 is 256 MB. They are cached on disk as
`.npy` and memory-mapped back, so each one is built at most once ever — the
first sequence build pays for it, every later one loads it in about a
millisecond.

Build them ahead of an experiment so nothing is generated while the microscope
is waiting:

    smart-spi --build-matrices              # orders 4,8,16,32,64, all types
    smart-spi --build-matrices 8,16,32,64,128
    smart-spi --build-matrices 64 --matrix-kinds hadamard,scrambledh
    smart-spi --clear-matrix-cache

The cache lives in `$SMARTSPI_CACHE_DIR`, else `$XDG_CACHE_HOME/smart-spi-napari/matrices`,
else `~/.cache/smart-spi-napari/matrices`. Every matrix is a deterministic
function of (type, order, seed), so the cache is always reproducible and safe to
delete — it is rebuilt on demand. A read-only or full disk is not fatal either;
the matrix is simply built in memory as before.

Scrambled Hadamard sets used to be built as `Pr @ H @ Pc` with dense
permutation matrices, which is two `order⁶` matrix products — over ten minutes
at order 64. Multiplying by a permutation matrix only moves rows and columns,
so this is now done by indexing: bit-identical output, under a second to build
and ~1 ms from cache.

### Build and load patterns

Building the matrix is only the first step; the stack then has to be resampled
to the DMD square, rotated, padded to the full 1024×768 panel and inverted.
That part dominates, and two steps were doing far more work than needed:

- `resample` called PIL once per pattern. Enlarging with a BOX filter samples
  one source pixel per output pixel — plain nearest neighbour — so the whole
  stack is now resampled with a single indexing operation. Shrinking really
  does average, and still goes through PIL.
- `RotateStack` also called PIL once per pattern, *including at 0°*, the
  default. A zero rotation is now a no-op.

The final `2*stack-1` is applied in place, since at order 64 the stack is
3.2 GB and the old expression held two copies at once. Measured on
`build_sequence` + `load_current_sequence`, DMD square 350, rotation 0:

| order | patterns | before | after | peak RSS |
| --- | --- | --- | --- | --- |
| 16 | 256 | 3.2 s | 0.26 s | 0.54 → 0.29 GB |
| 32 | 1024 | 12.3 s | 0.87 s | 1.86 → 0.85 GB |
| 64 | 4096 | — | 3.8 s | 3.11 GB |

The stack that reaches the DMD is byte-identical before and after, across every
pattern type, order, DMD size and rotation angle — `_tests/test_pattern_pipeline.py`
pins the fast paths against the original PIL loops.

Memory is now the binding constraint, not time: the padded stack is
`1024 × 768 × order²` bytes, so order 128 would need 12 GB.

### Simulation mode

The simulated backends replace the Vialux DMD and the NI-DAQ card with pure numpy
(`smart_spi_napari/hardware.py`). The fake DAQ synthesises the waveform a real
single-pixel measurement would produce: one trigger pulse per projected pattern on
channel 0, and on channel 1 the inner product of that pattern with the target
image. So the whole GUI path — build patterns, measure, chop, reconstruct — runs
end to end and gives back a recognisable image, on any machine, with no hardware
and no drivers.

#### Choosing the target

The simulation images a real photograph by default (`camera`), so reconstruction
quality is obvious at a glance:

    smart-spi --simulate --phantom astronaut
    smart-spi --simulate --phantom shepp-logan
    smart-spi --simulate --phantom /path/to/my_sample.tif
    smart-spi --list-phantoms

![Some of the built-in simulation targets](docs/images/phantoms.png)

The named targets all ship inside scikit-image, so nothing is ever downloaded;
`blobs` is an analytic fallback that needs no data files at all. Any image file
works too — it is converted to grayscale and resampled to the current pattern
order, so changing the order in the GUI re-samples the same object.

Hadamard sensing is exact, so with no noise the reconstruction and the target
match to ~1e-10; add `--noise 0.004` to see a realistically grainy result.
Reconstruction noise grows like `order × sigma`, since every pixel accumulates all
`order²` measurements.

### If the napari window never appears

On some Linux/WSL OpenGL stacks (seen with PyOpenGL 3.1.10 + numpy 2.x under
WSLg) napari aborts with `SIGABRT` before any window is drawn:

    AttributeError: 'NoneType' object has no attribute 'decode'
      ... vispy/gloo/gl/_pyopengl2.py, in glGetParameter
      ... self.capabilities['gl_version'] = gl.glGetParameter(gl.GL_VERSION)

This is not specific to this plugin — plain `napari` crashes the same way.
PyOpenGL's *string* queries return `None` there (`glGetIntegerv` and direct
`ctypes` calls work fine), and napari's Points layer uses vispy's `gl+` backend,
which relies on them. Because `vispy.use(gl='gl+')` itself succeeds, napari's own
fallback never triggers.

`smart-spi` detects this at startup with an off-screen probe and, only when the
fault is present, makes `gl+` unavailable so napari takes its documented fallback
to plain GL point rendering:

    GL: PyOpenGL cannot read GL strings in this environment; disabling vispy's
    gl+ backend so napari can start (point rendering falls back to plain GL).

Use `--safe-gl` to force it on and `--no-safe-gl` to force it off. Opening the
widget from napari's Plugins menu skips this, since napari has already picked its
backend by then — launch with `smart-spi` on affected machines.

## Contributing

Contributions are very welcome. Tests can be run with [tox]; please ensure the
coverage at least stays the same before you submit a pull request.

    pip install -e ".[testing]"
    pytest

The suite runs entirely against the simulated backends, so it needs no
microscope. `_tests/test_simulation.py` covers the acquisition maths without Qt;
`_tests/test_acquisition_widget.py` builds the real widget in an off-screen viewer
and runs a measurement through it.

The figures in this README are generated from the running plugin, driving the
same code paths a user does, so they cannot drift away from what it actually
looks like. Regenerate them after a UI change:

    python docs/make_figures.py            # everything
    python docs/make_figures.py panels     # just the screenshots
    python docs/make_figures.py diagrams   # just the matplotlib figures

## License

Distributed under the terms of the [MIT] license, "smart-spi-napari" is free and
open source software.

## Issues

If you encounter any problems, please [file an issue] along with a detailed
description.

[napari]: https://github.com/napari/napari
[MIT]: http://opensource.org/licenses/MIT
[tox]: https://tox.readthedocs.io/en/latest/
[pip]: https://pypi.org/project/pip/
[file an issue]: https://github.com/obandomarcos/smart-spi-napari/issues
