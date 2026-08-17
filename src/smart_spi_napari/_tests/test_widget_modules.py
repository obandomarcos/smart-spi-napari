"""
Tests for the split widget modules and the shared styling.

Each panel is meant to stand on its own against a shared processor, so these
build them individually rather than only through MainWidget.
"""

import pytest

napari = pytest.importorskip("napari")

from qtpy.QtWidgets import QLabel  # noqa: E402

from smart_spi_napari.processors.AcquisitionProcessor import (  # noqa: E402
    AcquisitionProcessor,
)
from smart_spi_napari.widget import (  # noqa: E402
    AcquisitionWidget,
    MainWidget,
    MeasurementWidget,
    PatternWidget,
    ReconstructionWidget,
)
from smart_spi_napari.widget import style as style_module  # noqa: E402


@pytest.fixture
def processor():
    return AcquisitionProcessor(simulate=True)


@pytest.mark.parametrize(
    "panel",
    [AcquisitionWidget, PatternWidget, MeasurementWidget, ReconstructionWidget],
)
def test_each_panel_builds_on_its_own(panel, processor, make_napari_viewer):
    viewer = make_napari_viewer()
    widget = panel(processor, viewer)
    assert widget.h is processor
    assert widget.name


def test_panels_share_one_processor(make_napari_viewer):
    viewer = make_napari_viewer()
    main = MainWidget(viewer, simulate=True)
    for panel in (
        main.acquisition_widget,
        main.pattern_widget,
        main.measurement_widget,
        main.reconstruction_widget,
    ):
        assert panel.h is main.h


def test_tabs_follow_the_stages_of_the_experiment(make_napari_viewer):
    viewer = make_napari_viewer()
    main = MainWidget(viewer, simulate=True)
    assert [main.tabText(i) for i in range(main.count())] == [
        "Acquisition",
        "Patterns",
        "Measure",
        "Reconstruct",
    ]


def test_old_import_path_still_works():
    """Existing scripts import from the pre-split module."""
    from smart_spi_napari.widget import _acquisition_widget as legacy

    assert legacy.MainWidget is MainWidget
    assert legacy.DAQWidget is AcquisitionWidget
    assert legacy.DMDWidget is PatternWidget
    for name in ("Order_modes", "Pattern_modes", "Reconstruction_modes"):
        assert hasattr(legacy, name)


# -- styling ---------------------------------------------------------------


def test_palette_is_hex_colours(make_napari_viewer):
    viewer = make_napari_viewer()
    colours = style_module.palette(viewer)
    assert set(colours) >= {"background", "text", "primary", "warning"}
    for value in colours.values():
        assert value.startswith("#")


def test_palette_falls_back_without_a_viewer():
    colours = style_module.palette(None)
    assert colours["text"].startswith("#")


def test_font_size_comes_from_the_theme(make_napari_viewer):
    viewer = make_napari_viewer()
    assert style_module.base_point_size(viewer) > 0


def test_font_roles_differ():
    heading = style_module.plugin_font("heading")
    hint = style_module.plugin_font("hint")
    body = style_module.plugin_font("body")
    assert heading.bold()
    assert hint.italic()
    assert not body.bold()
    assert heading.pointSizeF() > body.pointSizeF() > hint.pointSizeF()


def test_stylesheet_mentions_theme_colours(make_napari_viewer):
    viewer = make_napari_viewer()
    sheet = style_module.stylesheet(viewer)
    assert style_module.palette(viewer)["primary"] in sheet


def test_section_box_does_not_bold_its_children(qtbot):
    """
    Regression: setting a bold font on the group box propagated to every child,
    so all labels, spin boxes and buttons rendered bold.
    """
    box = style_module.SectionBox("Section")
    label = QLabel("body text")
    box.addWidget(label)
    qtbot.addWidget(box)

    assert not box.font().bold()
    assert not label.font().bold()


def test_apply_style_is_safe_without_a_viewer(qtbot):
    label = QLabel("x")
    qtbot.addWidget(label)
    style_module.apply_style(label, None)
    assert label.styleSheet()


def test_style_survives_a_theme_change(make_napari_viewer):
    viewer = make_napari_viewer()
    main = MainWidget(viewer, simulate=True)
    viewer.theme = "light"
    assert main.styleSheet()
    viewer.theme = "dark"
    assert main.styleSheet()


# -- controls that used to do nothing --------------------------------------


def test_pattern_centre_settings_reach_the_processor(
    processor, make_napari_viewer
):
    """
    Regression: X/Y center existed in the GUI but build_sequence hard-coded
    512/384, so moving them had no effect at all.
    """
    viewer = make_napari_viewer()
    panel = PatternWidget(processor, viewer)

    panel.xcenter.val = 600
    panel.ycenter.val = 300
    panel.set_dmd_pattern_settings()

    assert processor.x_center == 600
    assert processor.y_center == 300


def test_pattern_centre_moves_the_square_on_the_panel(processor):
    """The centre must actually change where the patterns land."""
    processor.pattern_size = 4
    processor.number_of_patterns = 16
    processor.pattern_size_dmd = 32
    processor.init_dmd()

    processor.x_center, processor.y_center = 512, 384
    processor.build_sequence()
    centred = processor.p.stack.copy()

    processor.x_center, processor.y_center = 300, 300
    processor.build_sequence()
    moved = processor.p.stack

    assert centred.shape == moved.shape
    assert not (centred == moved).all()
