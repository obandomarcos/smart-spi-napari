#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   style.py
@Author  :   Marcos Obando
@Desc    :   Shared look and feel for the SMART-SPI widgets.

Everything here is derived from the *current napari theme* rather than
hard-coded, so the plugin follows napari between light and dark instead of
fighting it. Colours come from ``napari.utils.theme``; font sizes are relative
to the theme's own ``font_size``, so the plugin also follows napari's font
scaling setting instead of pinning pixel sizes that break on HiDPI screens.

Use it as:

    from .style import SectionBox, HintLabel, apply_style

    apply_style(self, viewer)          # once, on the top-level widget
    box = SectionBox("DAQ")            # titled group for a block of settings
'''

from qtpy.QtGui import QFont
from qtpy.QtWidgets import QGroupBox, QLabel, QVBoxLayout

__all__ = [
    "palette",
    "base_point_size",
    "plugin_font",
    "stylesheet",
    "apply_style",
    "SectionBox",
    "HintLabel",
    "HeadingLabel",
    "StatusLabel",
]

#: Point-size offsets from the theme's base size, per role.
_ROLE_SIZE = {"heading": 1.0, "body": 0.0, "hint": -0.5, "status": 0.0}

_FALLBACK = {
    "background": "#23242b",
    "foreground": "#2e333e",
    "primary": "#424a54",
    "secondary": "#565f6c",
    "highlight": "#61696e",
    "text": "#f0f1f2",
    "icon": "#d1d2d4",
    "warning": "#e3b617",
    "current": "#4560c4",
}


def _theme(viewer):
    """The napari Theme object in use, or None if it cannot be read."""
    if viewer is None:
        return None
    try:
        from napari.utils.theme import get_theme

        return get_theme(viewer.theme)
    except Exception:  # noqa: BLE001 - styling must never break the widget
        return None


def palette(viewer=None):
    """Theme colours as ``{role: '#rrggbb'}``, falling back to the dark theme."""
    theme = _theme(viewer)
    if theme is None:
        return dict(_FALLBACK)

    colours = {}
    for role, default in _FALLBACK.items():
        value = getattr(theme, role, None)
        if value is None:
            colours[role] = default
            continue
        # napari returns a colour object in newer versions, a string in older.
        colours[role] = value.as_hex() if hasattr(value, "as_hex") else str(value)
    return colours


def base_point_size(viewer=None):
    """
    The theme's font size in points.

    napari stores it as a CSS-ish string such as ``'9pt'``; anything
    unparseable falls back to Qt's application default.
    """
    theme = _theme(viewer)
    raw = getattr(theme, "font_size", None) if theme else None
    if raw:
        digits = "".join(c for c in str(raw) if c.isdigit() or c == ".")
        try:
            size = float(digits)
            if size > 0:
                return size
        except ValueError:
            pass

    from qtpy.QtWidgets import QApplication

    default = QApplication.font().pointSizeF()
    return default if default > 0 else 9.0


def plugin_font(role="body", viewer=None):
    """A QFont for one of: heading, body, hint, status."""
    font = QFont()
    font.setPointSizeF(base_point_size(viewer) + _ROLE_SIZE.get(role, 0.0))
    if role == "heading":
        font.setBold(True)
    if role == "hint":
        font.setItalic(True)
    if role == "status":
        font.setBold(True)
    return font


def stylesheet(viewer=None):
    """
    Qt style sheet for the plugin.

    Deliberately narrow: napari already themes the standard controls, so this
    only adds what it does not cover -- section framing, dimming for disabled
    inputs (which is how the reconstruction panel shows which parameters apply)
    and consistent spacing.
    """
    c = palette(viewer)
    size = base_point_size(viewer)

    return f"""
    QGroupBox[smartspi="section"] {{
        border: 1px solid {c['primary']};
        border-radius: 4px;
        margin-top: {size + 4:.0f}px;
        padding: {size:.0f}px 6px 6px 6px;
    }}
    QGroupBox[smartspi="section"]::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 8px;
        padding: 0 4px;
        color: {c['text']};
        font-weight: bold;
    }}
    QLabel[smartspi="hint"] {{
        color: {c['icon']};
        font-style: italic;
        font-weight: normal;
        padding: 0 2px 4px 2px;
    }}
    QLabel[smartspi="status"] {{
        color: {c['text']};
        background: {c['foreground']};
        border: 1px solid {c['primary']};
        border-radius: 4px;
        padding: 5px 8px;
    }}
    QLabel[smartspi="status"][state="simulation"] {{
        border-color: {c['warning']};
    }}
    QPushButton {{
        padding: 5px 10px;
    }}
    QPushButton[smartspi="primary"] {{
        font-weight: bold;
    }}
    QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
        color: {c['highlight']};
    }}
    QListWidget {{
        border: 1px solid {c['primary']};
        border-radius: 3px;
    }}
    """


def apply_style(widget, viewer=None):
    """
    Style ``widget`` and everything under it, and follow theme changes.

    Safe to call on any widget; failures are swallowed because appearance must
    never stop an acquisition.
    """
    try:
        widget.setStyleSheet(stylesheet(viewer))
    except Exception:  # noqa: BLE001
        return

    if viewer is None:
        return

    def restyle(*_args):
        try:
            widget.setStyleSheet(stylesheet(viewer))
        except (RuntimeError, Exception):  # noqa: BLE001 - widget may be gone
            pass

    try:
        viewer.events.theme.connect(restyle)
    except Exception:  # noqa: BLE001 - older napari without the event
        pass


class SectionBox(QGroupBox):
    """
    A titled frame grouping related controls, with a vertical layout ready.

    Replaces the old ``QSplitter`` + bare ``QLabel`` section markers, which
    drew nothing and expanded to leave a large empty gap in the panel.
    """

    def __init__(self, title, parent=None, viewer=None):
        super().__init__(title, parent)
        self.setProperty("smartspi", "section")
        # Deliberately NOT setFont(heading): Qt propagates a widget's font to
        # its children, so a bold group box makes every label, spin box and
        # button inside it bold too. The title alone is bolded in the style
        # sheet, which does not inherit.
        self.setFont(plugin_font("body", viewer))
        self.content_layout = QVBoxLayout()
        self.content_layout.setContentsMargins(6, 4, 6, 6)
        self.content_layout.setSpacing(4)
        self.setLayout(self.content_layout)

    def addWidget(self, widget):  # noqa: N802 - mirrors QLayout naming
        self.content_layout.addWidget(widget)
        return widget

    def addLayout(self, layout):  # noqa: N802 - mirrors QLayout naming
        self.content_layout.addLayout(layout)
        return layout


class HintLabel(QLabel):
    """Small italic explanatory text under a control."""

    def __init__(self, text="", parent=None, viewer=None):
        super().__init__(text, parent)
        self.setProperty("smartspi", "hint")
        self.setFont(plugin_font("hint", viewer))
        self.setWordWrap(True)


class HeadingLabel(QLabel):
    """Bold label for a block that does not warrant a full section frame."""

    def __init__(self, text="", parent=None, viewer=None):
        super().__init__(text, parent)
        self.setFont(plugin_font("heading", viewer))


class StatusLabel(QLabel):
    """Boxed status line, e.g. which backends the widget is driving."""

    def __init__(self, text="", parent=None, viewer=None, state=None):
        super().__init__(text, parent)
        self.setProperty("smartspi", "status")
        if state:
            self.setProperty("state", state)
        self.setFont(plugin_font("status", viewer))
        self.setWordWrap(True)
