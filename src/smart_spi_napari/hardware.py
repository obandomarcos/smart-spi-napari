#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   hardware.py
@Author  :   Marcos Obando
@Desc    :   Device backends for the SMART-SPI acquisition plugin.

The plugin drives two devices: a Vialux DMD (through the ALP-4.3 API) and an
NI-DAQ card. Both are Windows only and only exist on the microscope PC, which
makes the GUI impossible to open -- let alone test -- anywhere else.

This module puts a seam in front of both of them:

    real backends       the original DMDVialux / nidaqmx code, imported lazily
                        so that merely importing the plugin does not need
                        winreg, the ALP DLL or an NI driver.
    simulated backends  pure numpy, no drivers, run anywhere. The simulated DAQ
                        synthesises the trigger/signal waveform that a real
                        single-pixel measurement of a phantom would produce, so
                        acquire -> chop -> reconstruct returns a real image.

Pick one with ``AcquisitionProcessor(simulate=True)``, by running
``smart-spi --simulate``, or by setting ``SMARTSPI_SIMULATE=1``.
'''

import importlib.util
import os
import platform
import time

import numpy as np

__all__ = [
    "missing_hardware_requirements",
    "hardware_available",
    "simulation_requested",
    "resolve_simulate",
    "default_phantom",
    "load_phantom",
    "available_phantoms",
    "DEFAULT_PHANTOM",
    "SimulatedDMD",
    "SimulatedDAQ",
    "NIDAQ",
    "make_dmd",
    "make_daq",
]

# Requirements of the real acquisition path that can be checked without
# touching a device.
_HARDWARE_MODULES = ("nidaqmx", "h5py", "six")


def missing_hardware_requirements():
    """
    List the reasons the real hardware path cannot be used on this machine.

    Returns an empty list when the real DMD/DAQ stack looks usable. This only
    checks importability and platform -- it never talks to a device.
    """
    missing = []
    if platform.system() != "Windows":
        missing.append(
            f"the ALP-4.3 DMD API is Windows only (running on {platform.system()})"
        )
    for module in _HARDWARE_MODULES:
        if importlib.util.find_spec(module) is None:
            missing.append(f"missing Python package '{module}'")
    return missing


def hardware_available():
    """True when the real DMD/DAQ backends can at least be imported."""
    return not missing_hardware_requirements()


def simulation_requested():
    """True when SMARTSPI_SIMULATE asks for the simulated backends."""
    return os.environ.get("SMARTSPI_SIMULATE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def resolve_simulate(simulate=None):
    """
    Decide whether to use the simulated backends.

    ``simulate=True``/``False`` is respected as given. ``None`` means auto:
    simulate if SMARTSPI_SIMULATE is set, or if the real stack is unusable on
    this machine.
    """
    if simulate is not None:
        return bool(simulate)
    if simulation_requested():
        return True
    return not hardware_available()


def default_phantom(n):
    """
    Deterministic ``n x n`` test object in [0, 1], defined analytically so it
    exists at any pattern order and needs no data files: two gaussian blobs and
    a bar. Used as the "blobs" phantom and as the fallback when scikit-image is
    unavailable.
    """
    n = int(n)
    axis = np.arange(n) / max(n - 1, 1)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    image = np.exp(-(((x - 0.35) ** 2 + (y - 0.35) ** 2) / (2 * 0.12**2)))
    image += 0.6 * np.exp(
        -(((x - 0.68) ** 2 + (y - 0.62) ** 2) / (2 * 0.07**2))
    )
    image += 0.4 * (
        (np.abs(x - 0.5) < 0.30) & (np.abs(y - 0.80) < 0.05)
    ).astype(float)
    return image / image.max()


#: Real sample images the simulated detector can "look at". All of these ship
#: inside scikit-image, so nothing is ever downloaded.
_SKIMAGE_PHANTOMS = {
    "camera": "camera",
    "astronaut": "astronaut",
    "coins": "coins",
    "cell": "cell",
    "moon": "moon",
    "text": "text",
    "brick": "brick",
    "horse": "horse",
    "checkerboard": "checkerboard",
    "shepp-logan": "shepp_logan_phantom",
    "binary-blobs": "binary_blobs",
}

#: What the simulation measures unless told otherwise. A real photograph makes
#: reconstruction quality obvious at a glance, which the analytic blobs do not.
DEFAULT_PHANTOM = "camera"

_phantom_cache = {}


def available_phantoms():
    """Names accepted by ``load_phantom``, besides a path or an array."""
    return ["blobs", *sorted(_SKIMAGE_PHANTOMS)]


#: ITU-R BT.709 luminance weights, as skimage.color.rgb2gray uses.
_LUMINANCE = np.array([0.2125, 0.7154, 0.0721])


def _to_grayscale(image):
    """
    Colour -> single channel, by luminance.

    Handles gray (H, W), gray+alpha (H, W, 2), RGB (H, W, 3) and RGBA
    (H, W, 4), plus the channels-first layouts (C, H, W) numpy/torch arrays
    often use. Alpha is dropped. A stack of images (e.g. a multi-page TIFF)
    is refused rather than misread as colour.
    """
    image = np.squeeze(np.asarray(image))
    if image.ndim == 2:
        return image
    if image.ndim != 3:
        raise ValueError(f"Expected a 2-D image, got shape {image.shape}.")
    if image.shape[-1] not in (2, 3, 4) and image.shape[0] in (2, 3, 4):
        image = np.moveaxis(image, 0, -1)  # channels-first -> channels-last
    channels = image.shape[-1]
    if channels == 2:  # gray + alpha
        return image[..., 0]
    if channels in (3, 4):  # RGB(A): drop alpha, luminance
        return image[..., :3].astype(float) @ _LUMINANCE
    raise ValueError(
        f"Cannot read an image of shape {image.shape}: it looks like a stack "
        "of images, not a colour image. Save a single 2-D image."
    )


def _to_grayscale_float(image):
    """Any image (gray or colour) -> 2-D float array scaled to [0, 1]."""
    image = _to_grayscale(image).astype(float)
    span = image.max() - image.min()
    if span == 0:
        return np.zeros_like(image)
    return (image - image.min()) / span


def _resize_square(image, n):
    """Resample a 2-D image to ``n x n``, anti-aliased when possible."""
    if image.shape == (n, n):
        return image
    try:
        from skimage.transform import resize

        return resize(image, (n, n), anti_aliasing=True, preserve_range=True)
    except ImportError:
        # Nearest-neighbour fallback; keeps the simulator usable without
        # scikit-image, just blockier.
        rows = (np.arange(n) * image.shape[0] // n).clip(0, image.shape[0] - 1)
        cols = (np.arange(n) * image.shape[1] // n).clip(0, image.shape[1] - 1)
        return image[np.ix_(rows, cols)]


def load_phantom(source, n):
    """
    Build the ``n x n`` object the simulated detector measures.

    Parameters
    ----------
    source : None, str, path or ndarray
        None            -- the default sample image (:data:`DEFAULT_PHANTOM`)
        "blobs"         -- the analytic phantom, no data files needed
        a sample name   -- see :func:`available_phantoms`, all bundled with
                           scikit-image so nothing is downloaded
        a file path     -- any image readable by scikit-image or Pillow
        an ndarray      -- used directly
    n : int
        Side length, i.e. the pattern order.

    Returns a float array in [0, 1]. Results are cached per (source, n).
    """
    n = int(n)
    if n < 1:
        raise ValueError("Phantom size must be >= 1")

    if source is None:
        source = DEFAULT_PHANTOM

    if isinstance(source, np.ndarray):
        return _resize_square(_to_grayscale_float(source), n)

    key = (str(source), n)
    if key in _phantom_cache:
        return _phantom_cache[key]

    name = str(source)
    if name == "blobs":
        image = default_phantom(n)
    elif name in _SKIMAGE_PHANTOMS:
        image = _resize_square(
            _to_grayscale_float(_load_sample(_SKIMAGE_PHANTOMS[name])), n
        )
    else:
        image = _resize_square(_to_grayscale_float(_load_file(name)), n)

    _phantom_cache[key] = image
    return image


def _load_sample(attribute):
    """Fetch a bundled scikit-image sample, falling back to the blobs."""
    try:
        from skimage import data
    except ImportError as exc:
        raise RuntimeError(
            f"Phantom '{attribute}' needs scikit-image. Install it, or use "
            "--phantom blobs / a path to your own image."
        ) from exc
    return getattr(data, attribute)()


def _load_file(path):
    """Read a phantom from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Phantom '{path}' is not a known sample name or an existing file. "
            f"Known names: {', '.join(available_phantoms())}"
        )
    try:
        from skimage.io import imread

        return imread(path)
    except ImportError:
        from PIL import Image

        with Image.open(path) as img:
            # Palette / 1-bit / CMYK images: expand to plain RGB(A) first,
            # so the luminance conversion sees real colours, not indices.
            if img.mode not in ("L", "LA", "RGB", "RGBA", "I", "I;16", "F"):
                img = img.convert("RGBA" if "transparency" in img.info else "RGB")
            return np.asarray(img)


# --------------------------------------------------------------------------
# Simulated DMD
# --------------------------------------------------------------------------


class _SimulatedALP:
    """
    Stand-in for the ``ALP4`` device object that DMDVialux exposes as ``.DMD``.

    Only the handful of members the acquisition code reaches for are provided:
    the panel size, the projection-inversion control and ``Wait``.
    """

    def __init__(self, n_size_x=1024, n_size_y=768):
        self.nSizeX = n_size_x
        self.nSizeY = n_size_y
        self.inversion = 0

    def ProjControl(self, control, value):  # noqa: N802 - mirrors ALP4 API
        self.inversion = value

    def Wait(self):  # noqa: N802 - mirrors ALP4 API
        return None


class SimulatedDMD:
    """
    Duck-compatible replacement for :class:`DMDVialux`.

    Implements the subset of the API that :class:`AcquisitionProcessor` uses
    and keeps enough state (loaded sequences, timing, frame range) that the
    widget's button order is still validated -- e.g. building a sequence before
    initialising still raises, exactly as on the real device.
    """

    name = "Simulated DMD"

    def __init__(self, n_size_x=1024, n_size_y=768, projection_time=0.0):
        self.DMD = _SimulatedALP(n_size_x, n_size_y)
        self.DMDconnected = False
        self.projection_time = projection_time
        self.sequences = []
        self.seqNumberIndex = 0
        self.numSeqLoaded = 0
        self.exposureTime = 1000.0
        self.firstFrame = []
        self.lastFrame = []
        self.projections = 0

    # -- connection ---------------------------------------------------------

    def initDMD(self, ALPver="4.3", ALPlibPath=""):  # noqa: N802, N803
        self.DMDconnected = True

    def closeDMD(self):  # noqa: N802
        if not self.DMDconnected:
            raise ValueError("Close DMD: No device is allocated!")
        self.DMDconnected = False

    def waitDMD(self):  # noqa: N802
        return None

    # -- sequences ----------------------------------------------------------

    def loadSequence(self, patternsFile, bitDepthLoad=8):  # noqa: N802, N803
        if not self.DMDconnected:
            raise RuntimeError("Initialize the DMD before loading a sequence.")
        stack = np.asarray(patternsFile)
        if stack.ndim != 3:
            raise ValueError(
                f"Pattern stack must be [frames, y, x], got shape {stack.shape}"
            )
        self.sequences.append(stack.astype(np.uint8, copy=False))
        self.numSeqLoaded = len(self.sequences)
        self.seqNumberIndex = self.numSeqLoaded - 1
        self.firstFrame.append(0)
        self.lastFrame.append(stack.shape[0] - 1)

    def releaseSequence(self, seqNumIndex):  # noqa: N802, N803
        if not self.sequences:
            raise ValueError("Error: FreeSeq: No sequence allocated!")
        index = min(seqNumIndex, len(self.sequences) - 1)
        del self.sequences[index]
        del self.firstFrame[index]
        del self.lastFrame[index]
        self.numSeqLoaded = len(self.sequences)
        self.seqNumberIndex = max(0, self.numSeqLoaded - 1)

    def setSequence(  # noqa: N802
        self,
        seqNumIndex,
        firstFrame,  # noqa: N803
        lastFrame,  # noqa: N803
        numReps=1,  # noqa: N803
        bitDepth=8,  # noqa: N803
        inversion=False,
        uninterrupted=False,
    ):
        if not self.sequences:
            raise ValueError("No sequence loaded: build or load patterns first.")
        if firstFrame > lastFrame:
            raise ValueError("Must be: FirstFrame <= LastFrame!")
        if uninterrupted and bitDepth != 1:
            raise ValueError("Uninterrupted mode requires bitdepth = 1")
        self.seqNumberIndex = min(seqNumIndex, len(self.sequences) - 1)
        self.firstFrame[self.seqNumberIndex] = firstFrame
        self.lastFrame[self.seqNumberIndex] = lastFrame
        self.DMD.inversion = int(bool(inversion))
        return 0

    def setInversion(self, inversion):  # noqa: N802
        self.DMD.inversion = int(bool(inversion))

    def setTrigger(  # noqa: N802
        self, projMode="MASTER", syncOut="HIGH", triggerInEdge="RISING"  # noqa: N803
    ):
        self.projMode = projMode
        self.syncOut = syncOut
        self.triggerInEdge = triggerInEdge

    def setSynchOut1(self, period, polarity, gate):  # noqa: N802
        self.synchOut1_ON = gate == [1]

    def setTiming(self, expTime, *args, **kwargs):  # noqa: N802, N803
        if not self.sequences:
            raise ValueError("No sequence loaded: set timing after loading patterns.")
        self.exposureTime = expTime * 1e3

    # -- projection ---------------------------------------------------------

    def startSequence(self, projContinuous=False, numLoopSinglePattern=1):  # noqa: N802, N803
        if not self.sequences:
            raise ValueError("No sequence loaded: nothing to project.")
        self.projections += 1
        if self.projection_time:
            time.sleep(self.projection_time)

    def interruptProjection(self):  # noqa: N802
        return None

    @property
    def n_patterns(self):
        """Number of frames in the currently selected sequence."""
        if not self.sequences:
            return 0
        return int(self.sequences[self.seqNumberIndex].shape[0])


# --------------------------------------------------------------------------
# DAQ backends
# --------------------------------------------------------------------------


class SimulatedDAQ:
    """
    Synthesises what the NI-DAQ would digitise during one pattern sequence.

    Channel 0 carries the DMD sync-out trigger: one pulse per projected
    pattern. Channel 1 carries the single-pixel detector signal, held constant
    within each pulse at the inner product of that pattern with the phantom.
    Feeding this through ``AcquisitionProcessor.chopper`` and ``.reconstruct``
    recovers the phantom, so the whole GUI path is exercised end to end.
    """

    name = "Simulated DAQ"

    #: samples the trigger is high / low for each pattern. Enough that
    #: ``chopper``'s ``drop_samples`` still leaves usable samples per pulse.
    samples_high = 10
    samples_low = 4

    def __init__(self, phantom=None, noise=0.0, seed=0):
        #: What the detector is looking at: a sample name, a path or an array.
        #: Resolved to the current pattern order on every acquisition, so
        #: changing the order in the GUI re-samples the same object.
        self.phantom = phantom if phantom is not None else DEFAULT_PHANTOM
        self.noise = float(noise)
        self.rng = np.random.default_rng(seed)

    def target(self, order):
        """The ground-truth object at the given pattern order."""
        return load_phantom(self.phantom, order)

    def list_channels(self):
        return ["SimDev1/ai0", "SimDev1/ai1"]

    def read(
        self,
        trigger_channel="",
        signal_channel="",
        sample_rate=20000,
        n_patterns=256,
        sequence_time=1.0,
        settle_time=0.0,
        patterns=None,
    ):
        """
        Return the acquired waveform as ``[2, n_samples]``: row 0 trigger,
        row 1 signal -- the same layout ``nidaqmx`` produces for two channels.
        """
        n_patterns = int(n_patterns)
        if n_patterns < 1:
            raise ValueError("Number of patterns must be >= 1")

        values = self._pattern_signal(patterns, n_patterns)

        high, low = self.samples_high, self.samples_low
        period = high + low
        # Leading low samples so the first rising edge is captured, and the
        # waveform both starts and ends low -> rising and falling edge counts
        # match, which is what chopper() zips over.
        lead = low
        total = lead + n_patterns * period

        trigger = np.zeros(total)
        signal = np.zeros(total)
        for k in range(n_patterns):
            start = lead + k * period
            trigger[start : start + high] = 1.0
            signal[start : start + high] = values[k]

        if self.noise:
            signal = signal + self.rng.normal(0.0, self.noise, size=total)

        return np.stack([trigger, signal])

    def _pattern_signal(self, patterns, n_patterns):
        """
        One detector value per pattern: ``M @ phantom``, i.e. what a
        single-pixel detector integrates while pattern k is displayed.
        """
        # What is projected, frame by frame. For a folder of +/- pairs this
        # differs from Mmatrix, which holds the combined reconstruction rows.
        matrix = getattr(patterns, "projected_matrix", None)
        if matrix is None:
            matrix = getattr(patterns, "Mmatrix", None)
        if matrix is None:
            # No sequence built yet -- fall back to a smooth dummy trace so the
            # GUI still shows something instead of raising.
            return np.cos(np.arange(n_patterns) / 7.0)

        matrix = np.asarray(matrix, dtype=float)
        n_pixels = matrix.shape[1]
        order = int(round(np.sqrt(n_pixels)))
        flat = self.target(order).reshape(-1)
        if flat.size != n_pixels:
            # Patterns loaded from a folder need not be square; pad or trim so
            # the detector still returns one value per pattern.
            flat = np.resize(flat, n_pixels)

        values = matrix @ flat
        values = values / n_pixels

        if len(values) >= n_patterns:
            return values[:n_patterns]
        # More patterns requested than the matrix holds: repeat, so the
        # measurement count still matches what the DMD was told to project.
        return np.resize(values, n_patterns)


class NIDAQ:
    """The real NI-DAQ acquisition, unchanged in behaviour but isolated here."""

    name = "NI-DAQ"

    def list_channels(self):
        """Analog-input channel names of every local NI-DAQ device."""
        try:
            import nidaqmx.system
        except ImportError:
            return []
        try:
            local_system = nidaqmx.system.System.local()
            return [
                channel.name
                for device in local_system.devices
                for channel in device.ai_physical_chans
            ]
        except Exception:  # noqa: BLE001 - no driver / no device
            return []

    def read(
        self,
        trigger_channel="",
        signal_channel="",
        sample_rate=20000,
        n_patterns=256,
        sequence_time=1.0,
        settle_time=6.0,
        patterns=None,
    ):
        import nidaqmx

        if not trigger_channel or not signal_channel:
            raise ValueError(
                "Trigger and signal channels must be set before acquiring."
            )

        with nidaqmx.Task() as task:
            task.ai_channels.add_ai_voltage_chan(
                trigger_channel, min_val=-1.0, max_val=1.0
            )
            task.ai_channels.add_ai_voltage_chan(
                signal_channel, min_val=-1.0, max_val=1.0
            )

            sr = int(sample_rate)
            samples = int(
                n_patterns * 1e-3 * sample_rate * sequence_time
                + sample_rate * settle_time
            )
            timeout = 4 * samples / sr

            task.timing.cfg_samp_clk_timing(
                sr,
                sample_mode=nidaqmx.constants.AcquisitionType.CONTINUOUS,
                samps_per_chan=sr,
            )
            chunks = [
                task.read(number_of_samples_per_channel=sr)
                for _ in range(int(timeout))
            ]

        return np.concatenate(chunks, axis=1)


# --------------------------------------------------------------------------
# Factories
# --------------------------------------------------------------------------


def make_dmd(simulate):
    """Build the DMD backend. The real class is imported only when needed."""
    if simulate:
        return SimulatedDMD()
    try:
        from .processors.DMD_class import DMDVialux
    except ImportError as exc:
        raise RuntimeError(
            "Cannot load the Vialux DMD driver on this machine: "
            f"{exc}. Reasons: "
            + ("; ".join(missing_hardware_requirements()) or "unknown")
            + ". Run with --simulate (or SMARTSPI_SIMULATE=1) to use the "
            "simulated devices instead."
        ) from exc

    return DMDVialux()


def make_daq(simulate, phantom=None, noise=0.0):
    """Build the DAQ backend."""
    if simulate:
        return SimulatedDAQ(phantom=phantom, noise=noise)
    return NIDAQ()
