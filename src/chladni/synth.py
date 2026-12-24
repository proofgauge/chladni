"""Procedural demo-track generator so the CLI works with zero external audio."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

DEFAULT_SR = 44100
DEFAULT_BPM = 120.0


def generate_demo_audio(
    duration: float = 6.0,
    sample_rate: int = DEFAULT_SR,
    bpm: float = DEFAULT_BPM,
    seed: int = 7,
) -> np.ndarray:
    """Synthesize a punchy electronic demo with kick, snare, hats, bass, and lead."""

    if duration <= 0:
        raise ValueError("duration must be positive")
    rng = np.random.default_rng(seed)
    n = int(round(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    beat = 60.0 / bpm
    mix = np.zeros(n, dtype=np.float64)

    # Harmonic bed: slow detuned pad so the spectrum is never empty.
    pad = (
        0.07 * np.sin(2 * np.pi * 110.0 * t)
        + 0.05 * np.sin(2 * np.pi * 164.81 * t + 0.4)
        + 0.04 * np.sin(2 * np.pi * 220.0 * t * 1.003)
        + 0.03 * np.sin(2 * np.pi * 329.63 * t)
    )
    pad *= 0.55 + 0.45 * np.sin(2 * np.pi * 0.25 * t) ** 2
    mix += pad

    n_beats = int(np.ceil(duration / beat)) + 1
    bass_notes = [55.0, 55.0, 65.41, 73.42, 55.0, 82.41, 73.42, 65.41]
    lead_notes = [440.0, 523.25, 659.25, 587.33, 493.88, 440.0, 392.0, 523.25]

    for i in range(n_beats):
        t0 = i * beat
        if t0 >= duration:
            break
        mix += _place(n, sample_rate, t0, _kick(sample_rate))
        if i % 2 == 1:
            mix += _place(n, sample_rate, t0, _snare(sample_rate, rng))
        mix += _place(n, sample_rate, t0, _hat(sample_rate, rng, open_hat=False))
        mix += _place(n, sample_rate, t0 + beat * 0.5, _hat(sample_rate, rng, open_hat=i % 4 == 3))

        bass_f = bass_notes[i % len(bass_notes)]
        mix += _place(n, sample_rate, t0, _bass(sample_rate, bass_f, beat * 0.92))

        if i % 2 == 0:
            lead_f = lead_notes[i % len(lead_notes)]
            mix += _place(n, sample_rate, t0 + beat * 0.25, _lead(sample_rate, lead_f, beat * 0.7))

    # Soft clip and normalize.
    mix = np.tanh(mix * 1.15)
    peak = float(np.max(np.abs(mix)) + 1e-9)
    mix = (mix / peak * 0.89).astype(np.float32)
    return mix


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int = DEFAULT_SR) -> Path:
    """Write mono float32 samples as 16-bit PCM WAV."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    ints = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(ints.tobytes())
    return out


def _place(n: int, sample_rate: int, t0: float, grain: np.ndarray) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    start = int(round(t0 * sample_rate))
    if start >= n or start < 0:
        return out
    end = min(n, start + grain.size)
    out[start:end] = grain[: end - start]
    return out


def _kick(sample_rate: int) -> np.ndarray:
    length = int(0.28 * sample_rate)
    t = np.arange(length) / sample_rate
    freq = 148.0 * np.exp(-t * 18.0) + 42.0
    phase = 2 * np.pi * np.cumsum(freq) / sample_rate
    env = np.exp(-t * 14.0)
    click = np.exp(-t * 90.0) * 0.35
    return (np.sin(phase) * env + click * np.sin(2 * np.pi * 1800 * t)).astype(np.float64) * 0.95


def _snare(sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    length = int(0.18 * sample_rate)
    t = np.arange(length) / sample_rate
    noise = rng.standard_normal(length)
    tone = np.sin(2 * np.pi * 196.0 * t) * np.exp(-t * 22.0)
    env = np.exp(-t * 16.0)
    return (0.55 * noise * env + 0.45 * tone).astype(np.float64) * 0.55


def _hat(sample_rate: int, rng: np.random.Generator, open_hat: bool) -> np.ndarray:
    dur = 0.14 if open_hat else 0.045
    length = int(dur * sample_rate)
    t = np.arange(length) / sample_rate
    noise = rng.standard_normal(length)
    # crude high-pass: differentiate
    noise = np.diff(noise, prepend=noise[:1])
    env = np.exp(-t * (18.0 if open_hat else 55.0))
    return (noise * env * 0.18).astype(np.float64)


def _bass(sample_rate: int, freq: float, dur: float) -> np.ndarray:
    length = max(1, int(dur * sample_rate))
    t = np.arange(length) / sample_rate
    saw = 2.0 * ((t * freq) % 1.0) - 1.0
    sub = np.sin(2 * np.pi * freq * 0.5 * t)
    env = np.minimum(1.0, t * 80.0) * np.exp(-t * 2.4)
    return ((0.55 * saw + 0.45 * sub) * env * 0.28).astype(np.float64)


def _lead(sample_rate: int, freq: float, dur: float) -> np.ndarray:
    length = max(1, int(dur * sample_rate))
    t = np.arange(length) / sample_rate
    vibrato = 1.0 + 0.008 * np.sin(2 * np.pi * 5.5 * t)
    tone = np.sin(2 * np.pi * freq * vibrato * t)
    fifth = 0.35 * np.sin(2 * np.pi * freq * 1.5 * t)
    env = np.minimum(1.0, t * 40.0) * np.exp(-t * 3.2)
    return ((tone + fifth) * env * 0.16).astype(np.float64)
