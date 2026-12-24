from __future__ import annotations

import numpy as np
import pytest

from chladni.lyrics import parse_lrc
from chladni.render.chladni_plate import chladni_field
from chladni.render.pipeline import (
    RENDER_MODES,
    make_renderer,
    render_frame_sequence,
    render_still,
)
from chladni.themes import THEME_NAMES, get_theme

VISUAL_MODES = tuple(m for m in RENDER_MODES if m != "auto")


@pytest.mark.parametrize("mode", VISUAL_MODES)
def test_each_mode_renders_rgb(analysis, mode):
    theme = get_theme("gold")
    renderer = make_renderer(
        mode, 160, 90, theme, title="TEST", artist="LAB", particle_count=400, seed=2
    )
    if mode == "waveform-terrain":
        renderer.warmup(analysis.frames, 0)
    frame = renderer.render(analysis.frame_at(8))
    assert frame.shape == (90, 160, 3)
    assert frame.dtype == np.uint8
    assert frame.max() > 10


@pytest.mark.parametrize("theme_name", THEME_NAMES)
def test_themes_apply(analysis, theme_name):
    frames = list(
        render_frame_sequence(
            analysis,
            "kinetic-type",
            theme=theme_name,
            width=128,
            height=72,
            title="THEME",
            max_frames=2,
            particle_count=200,
        )
    )
    assert len(frames) == 2
    assert frames[0].shape == (72, 128, 3)


def test_chladni_formula_nodes():
    xs = np.linspace(0, 1, 64)
    ys = np.linspace(0, 1, 64)
    x, y = np.meshgrid(xs, ys)
    z = chladni_field(x, y, 3.0, 2.0)
    # field must change sign and contain a near-zero nodal set
    assert np.min(z) < 0 < np.max(z)
    assert np.mean(np.abs(z) < 0.08) > 0.02
    degenerate = chladni_field(x, y, 2.0, 2.0)
    assert np.max(np.abs(degenerate)) < 1e-6


def test_kinetic_type_with_lyrics(analysis):
    lyrics = parse_lrc("[00:00.00] Hello\n[00:00.80] Beat\n")
    frame = render_still(
        analysis,
        "kinetic-type",
        10,
        theme="cyber",
        width=160,
        height=90,
        title="SONG",
        artist="ARTIST",
        lyrics=lyrics,
    )
    assert frame.shape == (90, 160, 3)


def test_unknown_mode():
    with pytest.raises(ValueError):
        make_renderer("nope", 64, 64, get_theme("gold"))
