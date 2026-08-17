"""
Tests for the vispy/PyOpenGL workaround that lets napari start on OpenGL
stacks where PyOpenGL's string queries return None.
"""

import pytest

from smart_spi_napari import glcompat


@pytest.fixture
def restore_vispy_use():
    """Undo any patch of ``vispy.use`` so tests stay independent."""
    vispy = pytest.importorskip("vispy")
    original = vispy.use
    yield
    vispy.use = original


def test_probe_returns_a_verdict_without_raising():
    result = glcompat.probe_pyopengl_strings(force=True)
    # True = fine, False = the fault is present, None = undeterminable.
    assert result in (True, False, None)


def test_disable_instanced_points_makes_glplus_raise(restore_vispy_use):
    import vispy

    assert glcompat.disable_instanced_points("test reason") is True
    with pytest.raises(RuntimeError, match="test reason"):
        vispy.use(gl="gl+")


def test_other_vispy_use_calls_still_pass_through(restore_vispy_use):
    import vispy

    calls = []
    vispy.use = lambda *a, **k: calls.append(k)
    glcompat.disable_instanced_points()

    vispy.use(app="pyqt5")
    assert calls == [{"app": "pyqt5"}]


def test_patching_is_idempotent(restore_vispy_use):
    import vispy

    glcompat.disable_instanced_points()
    patched_once = vispy.use
    glcompat.disable_instanced_points()
    assert vispy.use is patched_once


def test_mode_off_never_patches(restore_vispy_use):
    import vispy

    before = vispy.use
    assert glcompat.ensure_compatible_gl("off") is False
    assert vispy.use is before


def test_mode_on_patches_without_probing(restore_vispy_use, monkeypatch):
    import vispy

    def fail(*args, **kwargs):
        raise AssertionError("mode='on' must not probe")

    monkeypatch.setattr(glcompat, "probe_pyopengl_strings", fail)
    assert glcompat.ensure_compatible_gl("on", verbose=False) is True
    with pytest.raises(RuntimeError):
        vispy.use(gl="gl+")


@pytest.mark.parametrize(
    ("verdict", "expected"), [(True, False), (False, True), (None, False)]
)
def test_auto_mode_follows_the_probe(
    verdict, expected, restore_vispy_use, monkeypatch
):
    monkeypatch.setattr(
        glcompat, "probe_pyopengl_strings", lambda *a, **k: verdict
    )
    assert glcompat.ensure_compatible_gl("auto", verbose=False) is expected
