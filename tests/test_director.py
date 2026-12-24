from __future__ import annotations

import numpy as np

from chladni.audio import AudioAnalysis, FrameFeatures
from chladni.director import (
    SCENE_MODES,
    crossfade_alpha,
    detect_drops,
    energy_curve,
    phrase_boundaries,
    plan_scenes,
    scene_at,
)


def _feat(index: int, fps: float, energy: float, beat: float) -> FrameFeatures:
    spec = np.full(64, energy, dtype=np.float32)
    wave = np.zeros(256, dtype=np.float32)
    return FrameFeatures(
        index=index,
        time=index / fps,
        rms=energy,
        sub_bass=energy,
        bass=energy,
        mid=energy * 0.8,
        presence=energy * 0.5,
        brilliance=energy * 0.4,
        centroid=0.3,
        onset=beat,
        beat=beat,
        spectrum=spec,
        waveform=wave,
    )


def _analysis_with_drop(seconds: float = 8.0, fps: float = 30.0) -> AudioAnalysis:
    n = int(seconds * fps)
    frames = []
    onset_times = []
    for i in range(n):
        t = i / fps
        # Quiet first half, hard drop after 4 seconds.
        energy = 0.18 if t < 4.0 else 0.92
        beat = 0.95 if abs((t % 0.5) - 0.0) < 0.04 else 0.12
        if beat > 0.9:
            onset_times.append(t)
        frames.append(_feat(i, fps, energy, beat))
    return AudioAnalysis(
        sample_rate=44100,
        duration=seconds,
        fps=fps,
        samples=np.zeros(int(seconds * 44100), dtype=np.float32),
        frames=frames,
        onset_times=np.array(onset_times, dtype=np.float64),
        bpm=120.0,
    )


def test_energy_curve_and_drop_detection():
    analysis = _analysis_with_drop()
    curve = energy_curve(analysis)
    assert curve.shape[0] == analysis.n_frames
    drops = detect_drops(analysis, curve)
    drop_idx = np.flatnonzero(drops)
    assert drop_idx.size >= 1
    # Drop should land near the 4-second energy jump.
    assert np.min(np.abs(drop_idx / analysis.fps - 4.0)) < 0.8


def test_phrase_boundaries_cover_track():
    analysis = _analysis_with_drop()
    bounds = phrase_boundaries(analysis)
    assert bounds[0] == 0
    assert bounds[-1] == analysis.n_frames
    assert bounds == sorted(bounds)
    assert len(bounds) >= 3


def test_plan_scenes_switches_modes_and_covers_frames():
    analysis = _analysis_with_drop()
    scenes = plan_scenes(analysis)
    assert len(scenes) >= 2
    assert scenes[0].start == 0
    assert scenes[-1].end == analysis.n_frames
    for prev, nxt in zip(scenes, scenes[1:], strict=False):
        assert prev.end == nxt.start
        assert prev.mode != nxt.mode
        assert prev.mode in SCENE_MODES
    modes = {scene.mode for scene in scenes}
    assert len(modes) >= 2
    assert scene_at(scenes, 0).start == 0
    assert scene_at(scenes, analysis.n_frames - 1).end == analysis.n_frames
    # A drop scene should be flagged somewhere after the quiet opening.
    assert any(scene.drop for scene in scenes)


def test_crossfade_ramps_before_scene_end():
    analysis = _analysis_with_drop()
    scenes = plan_scenes(analysis)
    fade = 8
    first = scenes[0]
    assert crossfade_alpha(scenes, first.start, fade) == 0.0
    late = first.end - 1
    assert crossfade_alpha(scenes, late, fade) > 0.5
    assert crossfade_alpha(scenes, scenes[-1].start, fade) == 0.0
