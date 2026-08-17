"""Allow ``python -m smart_spi_napari`` as an alias for the ``smart-spi`` command."""

import sys

from .launch import main

if __name__ == "__main__":
    sys.exit(main())
