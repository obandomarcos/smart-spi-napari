"""
Kept for backwards compatibility: this used to be the manual launch script.

Use the ``smart-spi`` command (or ``python -m smart_spi_napari``) instead --
it adds --simulate / --hardware / --check / --self-test. ``python -m
smart_spi_napari.plugin_test`` still works and does the same thing.
"""

import sys

from smart_spi_napari.launch import main

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
