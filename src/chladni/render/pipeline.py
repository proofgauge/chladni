"""Mode factory and frame sequence rendering."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from chladni.audio import AudioAnalysis, FrameFeatures
from chladni.composite import (
    apply_post_bloom,
    apply_shake,
    blend_frames,
    composite_background,
    frame_to_rgba,
    load_image_rgb,
    load_logo_rgba,
    overlay_logo,
    overlay_lyrics,
)
from chladni.crt import apply_crt
from chladni.director import crossfade_alpha, plan_scenes, scene_at
from chladni.lyrics import LyricCue
from chladni.params import RenderParams, apply_feature_gains
from chladni.render.chladni_plate import ChladniPlateRenderer
from chladni.render.crt_vhs import CrtVhsRenderer
from chladni.render.kinetic_type import KineticTypeRenderer
from chladni.render.lissajous import LissajousRenderer
from chladni.render.radial_spectrum import RadialSpectrumRenderer
from chladni.render.synthwave_grid import SynthwaveGridRenderer
from chladni.render.waveform_terrain import WaveformTerrainRenderer
from chladni.themes import Theme, resolve_theme

MODES = ("chladni-plate", "waveform-terrain", "kinetic-type", "crt-vhs")
STUDIO_MODES = (
    "auto",
    "chladni-plate",
    "lissajous",
    "radial-spectrum",
    "synthwave-grid",
    "kinetic-type",
)
RENDER_MODES = MODES + (
    "lissajous",
    "radial-spectrum",
    "synthwave-grid",
    "auto",
)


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
    particle_scale: float = 1.0,
):
    key = mode.strip().lower()
    if key == "chladni-plate":
        count = particle_count
        if count is None:
            area = width * height
            count = int(np.clip(area * 0.028 * max(particle_scale, 0.0), 400, 28000))
        return ChladniPlateRenderer(width, height, theme, particle_count=count, seed=seed)
    if key == "waveform-terrain":
        return WaveformTerrainRenderer(width, height, theme, seed=seed)
    if key == "kinetic-type":
        return KineticTypeRenderer(
            width,
            height,
            theme,
            title=title,
            artist=artist,
            lyrics=lyrics,
            seed=seed,
            particle_scale=particle_scale,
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
    if key == "lissajous":
        return LissajousRenderer(width, height, theme, seed=seed)
    if key == "radial-spectrum":
        return RadialSpectrumRenderer(width, height, theme, seed=seed)
    if key == "synthwave-grid":
        return SynthwaveGridRenderer(width, height, theme, seed=seed)
    known = ", ".join(RENDER_MODES)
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
    params: RenderParams | None = None,
) -> Iterator[np.ndarray]:
    params = params or RenderParams(
        theme=theme if isinstance(theme, str) else theme.name,
        crt=crt,
        title=title,
        artist=artist,
    )
    theme_obj = theme if isinstance(theme, Theme) else resolve_theme(params.theme, params.palette)
    n = analysis.n_frames if max_frames is None else min(max_frames, analysis.n_frames)
    key = mode.strip().lower()
    if key not in RENDER_MODES:
        known = ", ".join(RENDER_MODES)
        raise ValueError(f"unknown mode {mode!r}; expected one of: {known}")

    background = None
    if params.bg_image:
        background = load_image_rgb(params.bg_image, (width, height))
    logo = load_logo_rgba(params.logo) if params.logo else None

    if key == "auto":
        source = _render_auto(
            analysis,
            n,
            theme_obj,
            width,
            height,
            lyrics,
            seed,
            particle_count,
            params,
        )
    else:
        source = (
            (frame, key)
            for frame in _render_single(
                analysis,
                key,
                n,
                theme_obj,
                width,
                height,
                lyrics,
                seed,
                particle_count,
                params,
            )
        )

    for i, (frame, scene_mode) in enumerate(source):
        features = apply_feature_gains(analysis.frame_at(i), params)
        yield _postprocess(
            frame,
            features,
            theme_obj,
            params,
            background=background,
            logo=logo,
            lyrics=lyrics,
            mode=scene_mode,
        )


def render_still(
    analysis: AudioAnalysis,
    mode: str,
    frame_index: int,
    **kwargs,
) -> np.ndarray:
    """Render a single frame, warming temporal state up to ``frame_index``."""

    params = kwargs.get("params")
    if params is None:
        theme = kwargs.get("theme", "gold")
        params = RenderParams(
            theme=theme if isinstance(theme, str) else getattr(theme, "name", "gold"),
            palette=str(kwargs.get("palette", "")),
            crt=float(kwargs.get("crt", 0.0)),
            title=str(kwargs.get("title", "CHLADNI")),
            artist=str(kwargs.get("artist", "")),
            particles=float(kwargs.get("particles", 1.0)),
            shake=float(kwargs.get("shake", 0.0)),
            bloom=float(kwargs.get("bloom", 1.0)),
            bg_image=str(kwargs.get("bg_image", "")),
            bg_opacity=float(kwargs.get("bg_opacity", 0.45)),
            logo=str(kwargs.get("logo", "")),
            bass_gain=float(kwargs.get("bass_gain", 1.0)),
            mid_gain=float(kwargs.get("mid_gain", 1.0)),
            high_gain=float(kwargs.get("high_gain", 1.0)),
            beat_sensitivity=float(kwargs.get("beat_sensitivity", 1.0)),
        )
    width = int(kwargs.get("width", 1280))
    height = int(kwargs.get("height", 720))
    lyrics = kwargs.get("lyrics")
    seed = int(kwargs.get("seed", 11))
    particle_count = kwargs.get("particle_count")
    target = min(frame_index, analysis.n_frames - 1)
    # Warm a short window so studio previews stay interactive.
    start = max(0, target - 24)
    last = None
    # Slice analysis by rendering a contiguous prefix through the target frame.
    # Frames before ``start`` are skipped by advancing renderer state only when
    # the sequence reaches them; for stills we render from ``start``.
    sliced = analysis
    if start > 0:
        sliced = _slice_analysis(analysis, start, target + 1)
        local_target = target - start
    else:
        local_target = target
    for i, frame in enumerate(
        render_frame_sequence(
            sliced,
            mode,
            theme=kwargs.get("theme", params.theme),
            width=width,
            height=height,
            crt=params.crt,
            title=params.title,
            artist=params.artist,
            lyrics=lyrics,
            seed=seed,
            particle_count=particle_count,
            max_frames=local_target + 1,
            params=params,
        )
    ):
        last = frame
        if i >= local_target:
            break
    assert last is not None
    return last


def _slice_analysis(analysis: AudioAnalysis, start: int, end: int) -> AudioAnalysis:
    frames = analysis.frames[start:end]
    # Reindex so renderers see a contiguous local timeline starting at 0,
    # while preserving original timestamps for lyric sync.
    return AudioAnalysis(
        sample_rate=analysis.sample_rate,
        duration=analysis.duration,
        fps=analysis.fps,
        samples=analysis.samples,
        frames=frames,
        onset_times=analysis.onset_times,
        bpm=analysis.bpm,
    )


def _render_single(
    analysis: AudioAnalysis,
    mode: str,
    n: int,
    theme: Theme,
    width: int,
    height: int,
    lyrics: list[LyricCue] | None,
    seed: int,
    particle_count: int | None,
    params: RenderParams,
) -> Iterator[np.ndarray]:
    renderer = make_renderer(
        mode,
        width,
        height,
        theme,
        title=params.title,
        artist=params.artist,
        lyrics=lyrics,
        crt=params.crt,
        seed=seed,
        particle_count=particle_count,
        particle_scale=params.particles,
    )
    if mode == "waveform-terrain":
        renderer.warmup(
            [apply_feature_gains(f, params) for f in analysis.frames],
            0,
        )
    apply_post = params.crt > 0.0 and mode != "crt-vhs"
    for i in range(n):
        features = apply_feature_gains(analysis.frame_at(i), params)
        frame = renderer.render(features)
        if apply_post:
            frame = apply_crt(
                frame,
                params.crt,
                beat=features.beat,
                time=features.time,
                theme=theme,
                seed=seed,
            )
        yield frame


def _render_auto(
    analysis: AudioAnalysis,
    n: int,
    theme: Theme,
    width: int,
    height: int,
    lyrics: list[LyricCue] | None,
    seed: int,
    particle_count: int | None,
    params: RenderParams,
) -> Iterator[tuple[np.ndarray, str]]:
    scenes = plan_scenes(analysis)
    fade = max(4, int(round(analysis.fps * 0.28)))
    renderers: dict[str, object] = {}
    warmed: set[str] = set()

    def get_renderer(mode: str):
        if mode not in renderers:
            renderers[mode] = make_renderer(
                mode,
                width,
                height,
                theme,
                title=params.title,
                artist=params.artist,
                lyrics=lyrics,
                crt=params.crt,
                seed=seed,
                particle_count=particle_count,
                particle_scale=params.particles,
            )
        return renderers[mode]

    def warmup(mode: str, until: int) -> None:
        if mode in warmed:
            return
        renderer = get_renderer(mode)
        start = max(0, until - 28)
        gained = [apply_feature_gains(analysis.frame_at(i), params) for i in range(start, until)]
        if mode == "waveform-terrain":
            renderer.warmup(gained or [apply_feature_gains(analysis.frame_at(0), params)], 0)
            for feat in gained:
                renderer.render(feat)
        else:
            for feat in gained:
                renderer.render(feat)
        warmed.add(mode)

    for i in range(n):
        scene = scene_at(scenes, i)
        warmup(scene.mode, i)
        features = apply_feature_gains(analysis.frame_at(i), params)
        frame = _render_mode_frame(
            get_renderer(scene.mode), scene.mode, features, theme, params, seed
        )
        alpha = crossfade_alpha(scenes, i, fade)
        if alpha > 0.0:
            nxt = scene_at(scenes, min(scene.end, analysis.n_frames - 1))
            if nxt.mode != scene.mode:
                warmup(nxt.mode, i)
                nxt_frame = _render_mode_frame(
                    get_renderer(nxt.mode), nxt.mode, features, theme, params, seed
                )
                frame = blend_frames(frame, nxt_frame, alpha)
        active = scene.mode
        if alpha > 0.5:
            active = scene_at(scenes, min(scene.end, analysis.n_frames - 1)).mode
        yield frame, active


def _render_mode_frame(
    renderer, mode: str, features: FrameFeatures, theme: Theme, params, seed: int
):
    frame = renderer.render(features)
    if params.crt > 0.0 and mode != "crt-vhs":
        frame = apply_crt(
            frame,
            params.crt,
            beat=features.beat,
            time=features.time,
            theme=theme,
            seed=seed,
        )
    return frame


def _postprocess(
    frame: np.ndarray,
    features: FrameFeatures,
    theme: Theme,
    params: RenderParams,
    *,
    background: np.ndarray | None,
    logo,
    lyrics: list[LyricCue] | None,
    mode: str,
) -> np.ndarray:
    out = frame
    if abs(params.bloom - 1.0) > 1e-3:
        out = apply_post_bloom(out, params.bloom, features.beat)
    if params.shake > 0.0:
        out = apply_shake(out, features, params.shake)
    if background is not None:
        out = composite_background(out, background, params.bg_opacity)
    # kinetic-type already draws synced lyrics; every other mode gets the overlay.
    if lyrics and mode != "kinetic-type":
        out = overlay_lyrics(out, lyrics, features, theme)
    if logo is not None:
        out = overlay_logo(out, logo, features)
    if params.transparent:
        return frame_to_rgba(out, theme)
    return out
