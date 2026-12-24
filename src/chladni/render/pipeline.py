"""Mode factory and frame sequence rendering."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from chladni.audio import AudioAnalysis, FrameFeatures
from chladni.crt import apply_crt
from chladni.lyrics import LyricCue
from chladni.render.chladni_plate import ChladniPlateRenderer
from chladni.render.crt_vhs import CrtVhsRenderer
from chladni.render.kinetic_type import KineticTypeRenderer
from chladni.render.waveform_terrain import WaveformTerrainRenderer
from chladni.themes import Theme, get_theme

MODES = ("chladni-plate", "waveform-terrain", "kinetic-type", "crt-vhs")


def make_renderer(
    mode: str,
    width: int,
    height: int,
    theme: Theme,
    *,
    title: str = "CHLADNI",
    artist: str = "",
    lyrics: list[LyricCue] | None = None,
    crt: float = 0.0,
    seed: int = 11,
    particle_count: int | None = None,
):
    key = mode.strip().lower()
    if key == "chladni-plate":
        return ChladniPlateRenderer(
            width, height, theme, particle_count=particle_count, seed=seed
        )
    if key == "waveform-terrain":
        return WaveformTerrainRenderer(width, height, theme, seed=seed)
    if key == "kinetic-type":
        return KineticTypeRenderer(
            width, height, theme, title=title, artist=artist, lyrics=lyrics, seed=seed
        )
    if key == "crt-vhs":
        return CrtVhsRenderer(
            width,
            height,
            theme,
            title=title,
            artist=artist,
            crt_amount=max(crt, 0.7),
            seed=seed,
        )
    known = ", ".join(MODES)
    raise ValueError(f"unknown mode {mode!r}; expected one of: {known}")


def render_frame_sequence(
    analysis: AudioAnalysis,
    mode: str,
    *,
    theme: str | Theme = "gold",
    width: int = 1280,
    height: int = 720,
    crt: float = 0.0,
    title: str = "CHLADNI",
    artist: str = "",
    lyrics: list[LyricCue] | None = None,
    seed: int = 11,
    particle_count: int | None = None,
    max_frames: int | None = None,
) -> Iterator[np.ndarray]:
    theme_obj = theme if isinstance(theme, Theme) else get_theme(theme)
    renderer = make_renderer(
        mode,
        width,
        height,
        theme_obj,
        title=title,
        artist=artist,
        lyrics=lyrics,
        crt=crt,
        seed=seed,
        particle_count=particle_count,
    )
    n = analysis.n_frames if max_frames is None else min(max_frames, analysis.n_frames)
    if mode == "waveform-terrain":
        renderer.warmup(analysis.frames, 0)
    apply_post = crt > 0.0 and mode != "crt-vhs"
    for i in range(n):
        features = analysis.frame_at(i)
        frame = renderer.render(features)
        if apply_post:
            frame = apply_crt(
                frame,
                crt,
                beat=features.beat,
                time=features.time,
                theme=theme_obj,
                seed=seed,
            )
        yield frame


def render_still(
    analysis: AudioAnalysis,
    mode: str,
    frame_index: int,
    **kwargs,
) -> np.ndarray:
    """Render a single frame, warming temporal state up to ``frame_index``."""

    theme = kwargs.get("theme", "gold")
    theme_obj = theme if isinstance(theme, Theme) else get_theme(str(theme))
    width = int(kwargs.get("width", 1280))
    height = int(kwargs.get("height", 720))
    renderer = make_renderer(
        mode,
        width,
        height,
        theme_obj,
        title=str(kwargs.get("title", "CHLADNI")),
        artist=str(kwargs.get("artist", "")),
        lyrics=kwargs.get("lyrics"),
        crt=float(kwargs.get("crt", 0.0)),
        seed=int(kwargs.get("seed", 11)),
        particle_count=kwargs.get("particle_count"),
    )
    start = max(0, frame_index - 36)
    if mode == "waveform-terrain":
        renderer.warmup(analysis.frames, start)
    elif mode == "chladni-plate":
        for i in range(start, frame_index):
            renderer.render(analysis.frame_at(i))
    frame = None
    crt = float(kwargs.get("crt", 0.0))
    seed = int(kwargs.get("seed", 11))
    for i in range(start if mode != "chladni-plate" else frame_index, frame_index + 1):
        features: FrameFeatures = analysis.frame_at(i)
        frame = renderer.render(features)
        if crt > 0.0 and mode != "crt-vhs":
            frame = apply_crt(
                frame,
                crt,
                beat=features.beat,
                time=features.time,
                theme=theme_obj,
                seed=seed,
            )
    assert frame is not None
    return frame
