from __future__ import annotations

import numpy as np
import pytest

from chladni.audio import analyze_audio, analyze_samples, decode_audio, detect_onsets
from chladni.synth import generate_demo_audio


def test_decode_wav(demo_wav):
    samples = decode_audio(demo_wav)
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert samples.size > 1000
    assert np.max(np.abs(samples)) <= 1.0 + 1e-5


def test_analyze_frame_accurate(demo_samples):
    fps = 30.0
    analysis = analyze_samples(demo_samples, fps=fps)
    expected = int(np.ceil((demo_samples.size / 44100.0) * fps))
    assert analysis.n_frames == expected
    assert analysis.frames[0].time == 0.0
    assert analysis.frames[1].time == pytest.approx(1.0 / fps)
    feat = analysis.frames[5]
    assert 0.0 <= feat.rms <= 1.0
    assert 0.0 <= feat.bass <= 1.0
    assert feat.spectrum.shape == (64,)
    assert feat.waveform.shape == (256,)
    assert feat.centroid >= 0.0


def test_bands_respond_to_tone():
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    bass = 0.6 * np.sin(2 * np.pi * 80.0 * t)
    analysis = analyze_samples(bass, sample_rate=sr, fps=20.0)
    mid_track = analyze_samples(0.6 * np.sin(2 * np.pi * 1000.0 * t), sample_rate=sr, fps=20.0)
    assert np.mean([f.bass for f in analysis.frames]) > np.mean(
        [f.presence for f in analysis.frames]
    )
    assert np.mean([f.mid for f in mid_track.frames]) > np.mean(
        [f.sub_bass for f in mid_track.frames]
    )


def test_onset_detection_finds_impulses():
    fps = 30.0
    flux = np.zeros(90, dtype=np.float64)
    hits = [10, 25, 40, 55, 70]
    flux[hits] = 1.0
    onset, flags = detect_onsets(flux, fps=fps)
    detected = np.flatnonzero(flags)
    assert detected.size >= 4
    for hit in hits:
        assert np.min(np.abs(detected - hit)) <= 1
    assert onset[10] > 0.4


def test_demo_audio_has_beats(demo_samples):
    analysis = analyze_samples(demo_samples, fps=30.0)
    assert analysis.onset_times.size >= 3
    beat_peak = max(f.beat for f in analysis.frames)
    assert beat_peak > 0.4
    assert 70.0 <= analysis.bpm <= 180.0


def test_analyze_audio_file(demo_wav):
    analysis = analyze_audio(demo_wav, fps=30.0)
    assert analysis.duration == pytest.approx(2.0, abs=0.05)
    assert analysis.peak_beat_index() >= 0


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        decode_audio("definitely-missing-audio.wav")


def test_generate_demo_audio_shape():
    samples = generate_demo_audio(duration=0.5, seed=1)
    assert samples.dtype == np.float32
    assert samples.size == int(0.5 * 44100)
    assert np.max(np.abs(samples)) <= 1.0
