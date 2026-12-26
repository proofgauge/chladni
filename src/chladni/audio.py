"""Frame-accurate audio analysis: RMS, FFT bands, centroid, onsets, beats."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

DEFAULT_SAMPLE_RATE = 44100
FFT_SIZE = 4096
SPECTRUM_BINS = 64
WAVEFORM_SAMPLES = 256

BANDS: dict[str, tuple[float, float]] = {
    "sub_bass": (20.0, 60.0),
    "bass": (60.0, 250.0),
    "mid": (250.0, 2000.0),
    "presence": (2000.0, 6000.0),
    "brilliance": (6000.0, 16000.0),
}

SUPPORTED_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}


@dataclass(frozen=True)
class FrameFeatures:
    """Per-video-frame audio descriptors, all energies normalized to ~0..1."""

    index: int
    time: float
    rms: float
    sub_bass: float
    bass: float
    mid: float
    presence: float
    brilliance: float
    centroid: float
    onset: float
    beat: float
    spectrum: np.ndarray
    waveform: np.ndarray

    @property
    def energy(self) -> float:
        return float(
            0.22 * self.sub_bass
            + 0.28 * self.bass
            + 0.22 * self.mid
            + 0.16 * self.presence
            + 0.12 * self.brilliance
        )


@dataclass
class AudioAnalysis:
    """Full-track analysis aligned to a constant video frame rate."""

    sample_rate: int
    duration: float
    fps: float
    samples: np.ndarray
    frames: list[FrameFeatures]
    onset_times: np.ndarray
    bpm: float

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    def frame_at(self, index: int) -> FrameFeatures:
        if not self.frames:
            raise ValueError("analysis contains no frames")
        index = int(np.clip(index, 0, len(self.frames) - 1))
        return self.frames[index]

    def peak_beat_index(self) -> int:
        if not self.frames:
            return 0
        scores = np.array(
            [f.beat * 0.65 + f.onset * 0.25 + f.rms * 0.10 for f in self.frames],
            dtype=np.float64,
        )
        return int(np.argmax(scores))


def decode_audio(path: str | Path, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Decode WAV/MP3/FLAC/OGG (and similar) to mono float32 PCM via FFmpeg."""

    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio file not found: {audio_path}")

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode {audio_path}: {err or 'unknown error'}")
    samples = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32, copy=True)
    if samples.size == 0:
        raise RuntimeError(f"decoded audio is empty: {audio_path}")
    if not np.isfinite(samples).all():
        raise ValueError("audio contains non-finite samples")
    peak = float(np.max(np.abs(samples)))
    if peak > 1.0:
        samples /= peak
    return samples


def analyze_samples(
    samples: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    fps: float = 30.0,
) -> AudioAnalysis:
    """Analyze a mono PCM buffer and emit one feature vector per video frame."""

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("expected a finite one-dimensional mono PCM array")
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be finite and positive")
    if samples.size == 0:
        raise ValueError("cannot analyze empty audio")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")

    duration = samples.size / float(sample_rate)
    # Multiplying a rounded duration can invent a trailing frame at an exact
    # boundary. Multiply the sample count first and allow a one-ulp rounding error.
    count = samples.size * fps / sample_rate
    n_frames = max(1, math.ceil(math.nextafter(count, 0.0)))
    hop = sample_rate / float(fps)
    window = np.hanning(FFT_SIZE).astype(np.float32)
    freqs = np.fft.rfftfreq(FFT_SIZE, d=1.0 / sample_rate)

    band_masks = {
        name: (freqs >= lo) & (freqs < hi) for name, (lo, hi) in BANDS.items()
    }
    log_edges = np.geomspace(30.0, min(16000.0, sample_rate * 0.45), SPECTRUM_BINS + 1)
    log_centers = np.sqrt(log_edges[:-1] * log_edges[1:])

    rms = np.zeros(n_frames, dtype=np.float64)
    bands = {name: np.zeros(n_frames, dtype=np.float64) for name in BANDS}
    centroid = np.zeros(n_frames, dtype=np.float64)
    spectra = np.zeros((n_frames, SPECTRUM_BINS), dtype=np.float64)
    waveforms = np.zeros((n_frames, WAVEFORM_SAMPLES), dtype=np.float32)
    # Only the immediately preceding FFT is needed for spectral flux.
    flux = np.zeros(n_frames, dtype=np.float64)
    previous = None

    half = FFT_SIZE // 2
    for i in range(n_frames):
        center = int(round(i * hop))
        start = center - half
        chunk = np.zeros(FFT_SIZE, dtype=np.float32)
        src_start = max(0, start)
        src_end = min(samples.size, start + FFT_SIZE)
        dst_start = src_start - start
        if src_end > src_start:
            chunk[dst_start : dst_start + (src_end - src_start)] = samples[src_start:src_end]

        rms[i] = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
        spec = np.abs(np.fft.rfft(chunk.astype(np.float64) * window))
        log_mag = np.log1p(spec)
        if previous is not None:
            flux[i] = np.maximum(log_mag - previous, 0).sum()
        previous = log_mag
        power = spec * spec
        for name, mask in band_masks.items():
            bands[name][i] = float(np.sqrt(np.mean(power[mask]))) if np.any(mask) else 0.0

        mag_sum = float(np.sum(spec) + 1e-12)
        centroid[i] = float(np.sum(freqs * spec) / mag_sum)

        # Interpolate onto log centers so narrow low-frequency bins never drop out.
        spectra[i] = np.interp(log_centers, freqs, spec)

        # Longer window, then downsample, so the scope shows a stable cycle.
        scope_len = WAVEFORM_SAMPLES * 4
        wave_start = max(0, center - scope_len // 2)
        wave = samples[wave_start : wave_start + scope_len]
        if wave.size >= 2:
            xp = np.linspace(0.0, 1.0, wave.size)
            xq = np.linspace(0.0, 1.0, WAVEFORM_SAMPLES)
            waveforms[i] = np.interp(xq, xp, wave).astype(np.float32)
        elif wave.size == 1:
            waveforms[i] = wave[0]

    rms_n = _normalize_track(rms)
    band_n = {name: _normalize_track(values) for name, values in bands.items()}
    spec_n = _normalize_track(spectra)
    centroid_n = np.clip(centroid / (sample_rate * 0.5), 0.0, 1.0)

    onset_env, onset_flags = detect_onsets(flux, fps=fps)
    beat_env = _beat_envelope(onset_env, onset_flags, fps=fps)
    onset_times = np.array(
        [i / fps for i, flag in enumerate(onset_flags) if flag], dtype=np.float64
    )
    bpm = estimate_bpm(onset_times)

    frames: list[FrameFeatures] = []
    for i in range(n_frames):
        frames.append(
            FrameFeatures(
                index=i,
                time=i / fps,
                rms=float(rms_n[i]),
                sub_bass=float(band_n["sub_bass"][i]),
                bass=float(band_n["bass"][i]),
                mid=float(band_n["mid"][i]),
                presence=float(band_n["presence"][i]),
                brilliance=float(band_n["brilliance"][i]),
                centroid=float(centroid_n[i]),
                onset=float(onset_env[i]),
                beat=float(beat_env[i]),
                spectrum=spec_n[i].astype(np.float32),
                waveform=waveforms[i],
            )
        )

    return AudioAnalysis(
        sample_rate=sample_rate,
        duration=duration,
        fps=fps,
        samples=samples,
        frames=frames,
        onset_times=onset_times,
        bpm=bpm,
    )


def analyze_audio(
    path: str | Path,
    fps: float = 30.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> AudioAnalysis:
    """Decode a file and analyze it at the given video frame rate."""

    samples = decode_audio(path, sample_rate=sample_rate)
    return analyze_samples(samples, sample_rate=sample_rate, fps=fps)


def detect_onsets(flux: np.ndarray, fps: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive-threshold peak picking on a spectral-flux envelope.

    Returns ``(onset_strength, onset_flags)`` aligned to ``flux``.
    """

    flux = np.asarray(flux, dtype=np.float64).reshape(-1)
    if flux.size == 0:
        return flux, np.zeros(0, dtype=bool)

    strength = _normalize_track(flux)
    win = max(3, int(round(fps * 0.35)))
    if win % 2 == 0:
        win += 1
    local = median_filter(strength, size=win, mode="nearest")
    threshold = local * 1.35 + 0.04
    min_distance = max(1, int(round(fps * 0.12)))
    peaks, props = find_peaks(strength, height=threshold, distance=min_distance)
    flags = np.zeros(strength.size, dtype=bool)
    flags[peaks] = True
    onset = np.zeros_like(strength)
    if peaks.size:
        heights = props.get("peak_heights", strength[peaks])
        onset[peaks] = np.clip(heights, 0.0, 1.0)
        # Spread a short impulse so renderers can ease into the hit.
        for peak, height in zip(peaks, onset[peaks], strict=True):
            if peak + 1 < onset.size:
                onset[peak + 1] = max(onset[peak + 1], height * 0.45)
    return onset, flags


def estimate_bpm(onset_times: np.ndarray) -> float:
    """Estimate tempo from median inter-onset interval, folded into 70–180 BPM."""

    times = np.asarray(onset_times, dtype=np.float64)
    if times.size < 3:
        return 120.0
    ioi = np.diff(times)
    ioi = ioi[(ioi > 0.2) & (ioi < 1.5)]
    if ioi.size == 0:
        return 120.0
    bpm = 60.0 / float(np.median(ioi))
    while bpm < 70.0:
        bpm *= 2.0
    while bpm > 180.0:
        bpm *= 0.5
    return float(bpm)


def _beat_envelope(onset: np.ndarray, flags: np.ndarray, fps: float) -> np.ndarray:
    decay = float(np.exp(-1.0 / max(fps * 0.18, 1.0)))
    env = np.zeros_like(onset)
    acc = 0.0
    for i in range(onset.size):
        acc *= decay
        if flags[i] or onset[i] > 0.55:
            acc = max(acc, float(max(onset[i], 0.7)))
        env[i] = acc
    return np.clip(env, 0.0, 1.0)


def _normalize_track(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo = float(np.percentile(arr, 5))
    hi = float(np.percentile(arr, 95))
    if hi - lo < 1e-9:
        peak = float(np.max(np.abs(arr)))
        if peak < 1e-12:
            return np.zeros_like(arr)
        return np.clip(arr / peak, 0.0, 1.0)
    scaled = (arr - lo) / (hi - lo)
    return np.clip(scaled, 0.0, 1.0)
