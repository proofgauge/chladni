"""H.264 MP4 muxing with original audio via FFmpeg."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

import numpy as np


def even_size(width: int, height: int) -> tuple[int, int]:
    return width - (width % 2), height - (height % 2)


def aspect_size(aspect: str, long_edge: int = 1280) -> tuple[int, int]:
    key = aspect.strip()
    if key == "16:9":
        w, h = long_edge, int(round(long_edge * 9 / 16))
    elif key == "9:16":
        w, h = int(round(long_edge * 9 / 16)), long_edge
    elif key == "1:1":
        w = h = long_edge if long_edge % 2 == 0 else long_edge - 1
        return even_size(w, h)
    else:
        raise ValueError(f"unsupported aspect {aspect!r}; expected 16:9, 9:16, or 1:1")
    return even_size(w, h)


def mux_video(
    frames: Iterable[np.ndarray],
    audio_path: str | Path,
    out_path: str | Path,
    *,
    fps: float,
    width: int,
    height: int,
) -> Path:
    """Encode RGB frames and mux ``audio_path`` into an H.264/AAC MP4."""

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to write MP4 output")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    audio = Path(audio_path)
    width, height = even_size(width, height)

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(audio),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    count = 0
    try:
        for frame in frames:
            rgb = _ensure_rgb(frame, width, height)
            proc.stdin.write(rgb.tobytes())
            count += 1
    except BrokenPipeError as exc:
        stderr = proc.stderr.read() if proc.stderr is not None else b""
        proc.wait()
        err = stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg mux pipe broke: {err[-2000:]}") from exc
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        proc.stdin = None
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        err = stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg mux failed ({proc.returncode}): {err[-2000:]}")
    if count == 0:
        raise RuntimeError("no frames were written")
    if not out.is_file() or out.stat().st_size < 32:
        raise RuntimeError(f"output video was not created: {out}")
    return out


def probe_media(path: str | Path) -> dict:
    """Return ffprobe JSON for tests and CLI diagnostics."""

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffprobe failed: {err}")
    return json.loads(proc.stdout.decode("utf-8"))


def _ensure_rgb(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB frame, got {arr.shape}")
    if arr.shape[0] != height or arr.shape[1] != width:
        raise ValueError(f"frame size {arr.shape[1]}x{arr.shape[0]} != {width}x{height}")
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)
