__version__ = "0.0.4"

# The reader/writer/widget modules pull in magicgui, qtpy and scikit-image.
# They are resolved lazily (PEP 562) so that importing the package -- for the
# CLI, the hardware backends or a headless self-test -- stays cheap and does
# not require a GUI stack to be installed.

_LAZY = {
    "napari_get_reader": "._reader",
    "write_single_image": "._writer",
    "write_multiple": "._writer",
    "make_sample_data": "._sample_data",
    "ExampleQWidget": "._widget",
    "ImageThreshold": "._widget",
    "threshold_autogenerate_widget": "._widget",
    "threshold_magic_widget": "._widget",
    "MainWidget": ".widget.main",
}

__all__ = tuple(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module

        module = import_module(_LAZY[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_LAZY})
