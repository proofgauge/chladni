"""PCM edge cases using silence, deterministic noise and isolated impulses."""

import wave

import numpy as np
import pytest

from chladni import audio


@pytest.mark.parametrize("sr, fps, size, frames", [
    (44100, 30, 45570, 31),
    (44100, 60, 22785, 31),
    (48000, 25, 13440, 7),
    (48000, 24000/1001, 18018, 9),
])
@pytest.mark.parametrize("tail", [-1, 0, 1])
def test_frame_boundaries_and_true_silence(sr, fps, size, frames, tail):
    result = audio.analyze_samples(np.zeros(size + tail), sr, fps)
    assert result.n_frames == frames + (tail > 0)
    assert result.frames[-1].time < result.duration
    assert result.onset_times.size == 0
    for f in result.frames:
        assert f.rms == f.energy == f.centroid == f.onset == f.beat == 0
        assert not np.any(f.spectrum)
        assert not np.any(f.waveform)


def test_silent_wav_through_decoder(tmp_path):
    path = tmp_path / "silent.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 44100, 0, "NONE", ""))
        stream.writeframes(bytes(45570 * 2))
    result = audio.analyze_audio(path, fps=30)
    assert result.n_frames == 31
    assert all(f.rms == 0 and f.energy == 0 for f in result.frames)


def test_flux_matches_batched_fft_reference(monkeypatch):
    captured = []
    original = audio.detect_onsets

    def record(flux, fps):
        captured.append(flux)
        return original(flux, fps)

    monkeypatch.setattr(audio, "detect_onsets", record)
    signal = np.random.default_rng(9).normal(0, .02, 44100).astype(np.float32)
    signal[[5000, 11000, 38000]] = 1
    audio.analyze_samples(signal)
    size = audio.FFT_SIZE
    padded = np.pad(signal, size//2)
    frames = np.array([padded[i:i+size] for i in range(0, len(signal), 1470)])
    window = np.hanning(size).astype(np.float32)
    reference = np.log1p(np.abs(np.fft.rfft(frames.astype(float) * window)))
    expected = np.r_[0., np.maximum(np.diff(reference, axis=0), 0).sum(axis=1)]
    np.testing.assert_allclose(captured[0], expected, rtol=1e-12)


@pytest.mark.parametrize("bad", [[], [np.nan], [np.inf], np.zeros((12, 2))])
def test_invalid_pcm_rejected(bad):
    with pytest.raises(ValueError):
        audio.analyze_samples(bad)


@pytest.mark.parametrize("kw", [{"fps": np.nan}, {"sample_rate": 0}, {"sample_rate": np.inf}])
def test_invalid_clock_rejected(kw):
    with pytest.raises(ValueError):
        audio.analyze_samples(np.zeros(10), **kw)
