#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   glcompat.py
@Author  :   Marcos Obando
@Desc    :   Work around a PyOpenGL/vispy incompatibility that crashes napari.

napari renders Points layers with vispy's "gl+" backend, which it selects at
import time in ``napari/_vispy/visuals/markers.py``::

    try:
        use(gl='gl+')
    except RuntimeError:
        ...falls back to plain GL point rendering...

"gl+" routes some calls through PyOpenGL. On several Linux setups (seen with
PyOpenGL 3.1.10 + numpy 2.x, e.g. under WSLg) PyOpenGL's *string* queries return
None while everything else works -- ``glGetIntegerv`` is fine, only
``glGetString`` fails, because it is declared as returning a ``GLubyteArray``
and the array return handler misbehaves. vispy then does::

    self.capabilities['gl_version'] = gl.glGetParameter(gl.GL_VERSION)
    # -> AttributeError: 'NoneType' object has no attribute 'decode'

inside a paint callback, and the process aborts with SIGABRT before any window
appears. Because ``use(gl='gl+')`` itself *succeeds*, napari's own fallback
never triggers.

This module probes for the fault in an off-screen GL context and, only when it
is actually present, makes ``use(gl='gl+')`` raise so napari takes its
documented fallback path. The cost is instanced point rendering, which this
plugin does not use.
'''

__all__ = [
    "probe_pyopengl_strings",
    "disable_instanced_points",
    "ensure_compatible_gl",
]

_probe_result = None
# Qt objects the probe creates. They must outlive the probe call: a QApplication
# or QOffscreenSurface collected while Qt still refers to it segfaults the
# process, so keep module-level references rather than locals.
_probe_keepalive = []


def probe_pyopengl_strings(force=False):
    """
    Can PyOpenGL read GL strings in this environment?

    Returns True (works), False (returns None -- the fault described above) or
    None when it could not be determined, e.g. no GL context can be created.
    The result is cached; pass ``force=True`` to re-probe.

    Creates an off-screen surface, so no window flashes on screen. It sets
    ``AA_ShareOpenGLContexts`` before instantiating QApplication, matching what
    napari expects, in case this is what creates the application object.
    """
    global _probe_result
    if _probe_result is not None and not force:
        return _probe_result

    try:
        from qtpy.QtCore import Qt
        from qtpy.QtGui import QOffscreenSurface, QOpenGLContext
        from qtpy.QtWidgets import QApplication

        if QApplication.instance() is None:
            QApplication.setAttribute(Qt.AA_ShareOpenGLContexts, True)
            _probe_keepalive.append(QApplication([]))

        surface = QOffscreenSurface()
        surface.create()
        context = QOpenGLContext()
        _probe_keepalive.extend((surface, context))
        if not context.create() or not context.makeCurrent(surface):
            return None
        try:
            import OpenGL.GL as GL

            _probe_result = GL.glGetString(GL.GL_VERSION) is not None
        finally:
            context.doneCurrent()
    except Exception:  # noqa: BLE001 - a probe must never break startup
        return None

    return _probe_result


def disable_instanced_points(reason="PyOpenGL string queries are broken"):
    """
    Make ``vispy.use(gl='gl+')`` raise RuntimeError.

    napari catches that and falls back to plain GL point rendering. Must be
    called before napari builds a viewer. Returns True if the patch was
    applied.
    """
    try:
        import vispy
    except ImportError:
        return False

    if getattr(vispy.use, "_smartspi_guard", False):
        return True

    original = vispy.use

    def guarded(*args, **kwargs):
        if kwargs.get("gl") == "gl+":
            raise RuntimeError(f"gl+ disabled by smart-spi-napari: {reason}")
        return original(*args, **kwargs)

    guarded._smartspi_guard = True
    vispy.use = guarded
    return True


def ensure_compatible_gl(mode="auto", verbose=True):
    """
    Apply the workaround according to ``mode``.

    mode
        "auto" -- probe, and patch only if the fault is present (default)
        "on"   -- always patch, without probing
        "off"  -- never patch

    Returns True if the workaround was applied.
    """
    if mode == "off":
        return False

    if mode == "on":
        applied = disable_instanced_points("requested with --safe-gl")
        if applied and verbose:
            print("GL: instanced point rendering disabled (--safe-gl).")
        return applied

    works = probe_pyopengl_strings()
    if works is False:
        applied = disable_instanced_points()
        if applied and verbose:
            print(
                "GL: PyOpenGL cannot read GL strings in this environment; "
                "disabling vispy's gl+ backend so napari can start "
                "(point rendering falls back to plain GL)."
            )
        return applied

    if works is None and verbose:
        print("GL: could not probe PyOpenGL; leaving the GL backend alone.")
    return False
