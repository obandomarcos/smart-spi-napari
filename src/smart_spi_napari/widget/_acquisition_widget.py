"""
Backwards-compatible re-exports.

This module used to hold every widget. It is now split by responsibility --
acquisition.py, pattern.py, measurement.py, reconstruction.py and main.py --
and only forwards the old names so existing scripts and notebooks keep working.
Import from the new modules in new code.
"""

from .acquisition import AcquisitionWidget
from .main import MainWidget
from .measurement import MeasurementWidget
from .pattern import (
    PATTERN_LABELS,
    PATTERN_TYPE_NAMES,
    Order_modes,
    Pattern_modes,
    PatternWidget,
)
from .plot import BarThread, SliceWidget
from .reconstruction import (
    RECONSTRUCTION_HINTS,
    Reconstruction_modes,
    ReconstructionWidget,
)

#: Old names for the two hardware panels, before they were reorganised around
#: the experiment's stages rather than the two devices.
DAQWidget = AcquisitionWidget
DMDWidget = PatternWidget

__all__ = [
    "MainWidget",
    "AcquisitionWidget",
    "PatternWidget",
    "MeasurementWidget",
    "ReconstructionWidget",
    "SliceWidget",
    "BarThread",
    "DAQWidget",
    "DMDWidget",
    "Order_modes",
    "Pattern_modes",
    "PATTERN_TYPE_NAMES",
    "PATTERN_LABELS",
    "Reconstruction_modes",
    "RECONSTRUCTION_HINTS",
]
