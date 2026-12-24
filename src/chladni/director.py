"""Auto-director: phrase/drop scene segmentation and mode assignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from chladni.audio import AudioAnalysis

SCENE_MODES = (
    "chladni-plate",
    "waveform-terrain",
    "kinetic-type",
    "crt-vhs",
    "lissajous",
    "radial-spectrum",
    "synthwave-grid",
)


@dataclass(frozen=True)
class Scene:
    start: int
    end: int
    mode: str
    energy: float
    drop: bool
    phrase: int

    @property
    def duration_frames(self) -> int:
        return max(0, self.end - self.start)


def energy_curve(analysis: AudioAnalysis) -> np.ndarray:
    raw = np.array(
        [0.45 * f.rms + 0.35 * f.bass + 0.20 * f.energy for f in analysis.frames],
        dtype=np.float64,
    )
    win = max(3, int(round(analysis.fps * 0.35)))
    return uniform_filter1d(raw, size=win, mode="nearest")


def detect_drops(analysis: AudioAnalysis, curve: np.ndarray | None = None) -> np.ndarray:
    """Return frame indices of beat drops: energy trough followed by a rise."""

    energy = energy_curve(analysis) if curve is None else np.asarray(curve, dtype=np.float64)
    n = energy.size
    drops = np.zeros(n, dtype=bool)
    if n < 4:
        return drops
    look = max(2, int(round(analysis.fps * 0.45)))
    min_gap = max(2, int(round(analysis.fps * 1.2)))
    last = -min_gap
    for i in range(look, n):
        prev = float(np.mean(energy[i - look : i]))
        now = float(energy[i])
        rising = now - prev
        beat = analysis.frames[i].beat
        if rising > 0.16 and now > 0.48 and beat > 0.35 and (i - last) >= min_gap:
            drops[i] = True
            last = i
    return drops


def phrase_boundaries(analysis: AudioAnalysis) -> list[int]:
    """Phrase cuts on 8-beat groups, snapped toward nearby onsets."""

    fps = analysis.fps
    bpm = analysis.bpm if analysis.bpm > 1 else 120.0
    beat_frames = max(1, int(round(fps * 60.0 / bpm)))
    phrase = beat_frames * 8
    n = analysis.n_frames
    bounds = [0]
    onset_frames = {int(round(t * fps)) for t in analysis.onset_times}
    t = phrase
    while t < n - max(4, beat_frames):
        snap = t
        for delta in range(0, beat_frames + 1):
            if (t - delta) in onset_frames:
                snap = t - delta
                break
            if (t + delta) in onset_frames and (t + delta) < n:
                snap = t + delta
                break
        if snap - bounds[-1] >= max(4, beat_frames * 2):
            bounds.append(int(snap))
        t += phrase
    if bounds[-1] != n:
        bounds.append(n)
    return bounds


def plan_scenes(analysis: AudioAnalysis) -> list[Scene]:
    """Segment the track and assign a visual mode to each phrase / drop."""

    if analysis.n_frames <= 0:
        return []
    curve = energy_curve(analysis)
    drops = detect_drops(analysis, curve)
    bounds = phrase_boundaries(analysis)
    # Insert drop cuts that fall inside a phrase and leave room on both sides.
    min_len = max(4, int(round(analysis.fps * 0.8)))
    extra = [int(i) for i in np.flatnonzero(drops)]
    cuts = sorted(set(bounds + extra))
    merged = [cuts[0]]
    for cut in cuts[1:]:
        if cut == analysis.n_frames:
            continue
        if cut - merged[-1] >= min_len and analysis.n_frames - cut >= min_len:
            merged.append(cut)
    if merged[-1] != analysis.n_frames:
        merged.append(analysis.n_frames)

    scenes: list[Scene] = []
    prev_mode = ""
    for phrase_i, (start, end) in enumerate(zip(merged[:-1], merged[1:], strict=True)):
        if end <= start:
            continue
        energy = float(np.mean(curve[start:end]))
        drop = bool(np.any(drops[start:end]))
        mode = choose_mode(energy, drop, phrase_i, prev_mode)
        scenes.append(
            Scene(
                start=start,
                end=end,
                mode=mode,
                energy=energy,
                drop=drop,
                phrase=phrase_i,
            )
        )
        prev_mode = mode
    if not scenes:
        scenes.append(
            Scene(
                start=0,
                end=analysis.n_frames,
                mode="chladni-plate",
                energy=float(np.mean(curve)),
                drop=False,
                phrase=0,
            )
        )
    return scenes


def choose_mode(energy: float, drop: bool, phrase: int, prev_mode: str) -> str:
    if drop:
        ranked = (
            "radial-spectrum",
            "crt-vhs",
            "synthwave-grid",
            "waveform-terrain",
            "chladni-plate",
            "lissajous",
            "kinetic-type",
        )
    elif energy < 0.36:
        ranked = (
            "kinetic-type",
            "lissajous",
            "chladni-plate",
            "synthwave-grid",
            "waveform-terrain",
            "radial-spectrum",
            "crt-vhs",
        )
    elif energy < 0.62:
        ranked = (
            "chladni-plate",
            "lissajous",
            "synthwave-grid",
            "waveform-terrain",
            "kinetic-type",
            "radial-spectrum",
            "crt-vhs",
        )
    else:
        ranked = (
            "synthwave-grid",
            "radial-spectrum",
            "waveform-terrain",
            "chladni-plate",
            "lissajous",
            "crt-vhs",
            "kinetic-type",
        )
    # Rotate so a long track visits every mode.
    rotated = ranked[phrase % len(ranked) :] + ranked[: phrase % len(ranked)]
    for mode in rotated:
        if mode != prev_mode:
            return mode
    return rotated[0]


def scene_at(scenes: list[Scene], frame_index: int) -> Scene:
    if not scenes:
        raise ValueError("no scenes planned")
    for scene in scenes:
        if scene.start <= frame_index < scene.end:
            return scene
    return scenes[-1]


def crossfade_alpha(scenes: list[Scene], frame_index: int, fade_frames: int) -> float:
    """Return 0..1 blend toward the next scene; 0 means fully current."""

    if fade_frames <= 0 or len(scenes) < 2:
        return 0.0
    scene = scene_at(scenes, frame_index)
    if scene is scenes[-1]:
        return 0.0
    remaining = scene.end - frame_index
    if remaining > fade_frames:
        return 0.0
    return float(np.clip(1.0 - (remaining - 1) / fade_frames, 0.0, 1.0))
