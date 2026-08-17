"""
Widgets for the SMART-SPI plugin, one module per stage of the experiment.

    acquisition.py   AcquisitionWidget    devices and detector sampling
    pattern.py       PatternWidget        what gets projected
    measurement.py   MeasurementWidget    run it, inspect it, save it
    reconstruction.py ReconstructionWidget recover the image
    main.py          MainWidget           the dockable container

Supporting modules: style.py (shared look and feel), plot.py (1D trace),
widget_settings.py (spin box / combo helpers), base.py and util.py (matplotlib
canvas themed to match napari).
"""

from .acquisition import AcquisitionWidget
from .main import MainWidget
from .measurement import MeasurementWidget
from .pattern import PatternWidget
from .plot import SliceWidget
from .reconstruction import ReconstructionWidget

__all__ = [
    "MainWidget",
    "AcquisitionWidget",
    "PatternWidget",
    "MeasurementWidget",
    "ReconstructionWidget",
    "SliceWidget",
]
