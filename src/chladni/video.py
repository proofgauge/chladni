"""H.264 MP4 muxing with original audio via FFmpeg."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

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

    cmd_tail = [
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
    ]
    return _mux_raw(
        frames,
        audio_path,
        out_path,
        fps=fps,
        width=width,
        height=height,
        pix_fmt="rgb24",
        channels=3,
        cmd_tail=cmd_tail,
    )


def mux_webm_alpha(
    frames: Iterable[np.ndarray],
    audio_path: str | Path | None,
    out_path: str | Path,
    *,
    fps: float,
    width: int,
    height: int,
) -> Path:
    """Encode RGBA frames as VP9 WebM with alpha (``yuva420p``)."""

    cmd_tail = [
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuva420p",
        "-auto-alt-ref",
        "0",
        "-b:v",
        "0",
        "-crf",
        "28",
        "-row-mt",
        "1",
    ]
    if audio_path is not None:
        cmd_tail.extend(["-c:a", "libopus", "-b:a", "160k", "-shortest"])
    return _mux_raw(
        frames,
        audio_path,
        out_path,
        fps=fps,
        width=width,
        height=height,
        pix_fmt="rgba",
        channels=4,
        cmd_tail=cmd_tail,
    )


def write_png_sequence(
    frames: Iterable[np.ndarray],
    out_dir: str | Path,
    *,
    width: int,
    height: int,
) -> Path:
    """Write an RGBA (or RGB) PNG sequence for NLE / OBS overlays."""

    from PIL import Image

    dest = Path(out_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise ValueError("PNG output requires a new or empty directory")
    # A partial sequence or stale tail from an older render changes the clip length.
    with TemporaryDirectory(dir=dest.parent, prefix=".chladni-") as staging:
        sequence = Path(staging) / "sequence"
        sequence.mkdir()
        count = 0
        for i, frame in enumerate(frames):
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
                raise ValueError(f"expected an RGB or RGBA frame, got {arr.shape}")
            packed = _ensure_frame(arr, width, height, arr.shape[-1])
            Image.fromarray(packed).save(sequence / f"frame_{i:05d}.png")
            count += 1
        if not count:
            raise RuntimeError("no frames were written")
        if dest.exists():
            dest.rmdir()  # Windows cannot replace an existing empty directory.
        sequence.rename(dest)
    return dest


def export_render(
    frames: Iterable[np.ndarray],
    audio_path: str | Path,
    out_path: str | Path,
    *,
    fps: float,
    width: int,
    height: int,
    transparent: bool = False,
) -> Path:
    out = Path(out_path)
    if not transparent:
        return mux_video(frames, audio_path, out, fps=fps, width=width, height=height)
    suffix = out.suffix.lower()
    if suffix == ".webm":
        return mux_webm_alpha(frames, audio_path, out, fps=fps, width=width, height=height)
    if suffix in {"", ".png"}:
        target = out if suffix != ".png" else out.parent / out.stem
        return write_png_sequence(frames, target, width=width, height=height)
    raise ValueError("--transparent requires a .webm output or a PNG sequence directory")


def _mux_raw(
    frames: Iterable[np.ndarray],
    audio_path: str | Path | None,
    out_path: str | Path,
    *,
    fps: float,
    width: int,
    height: int,
    pix_fmt: str,
    channels: int,
    cmd_tail: list[str],
) -> Path:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to write video output")

    out = Path(out_path)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if min(width, height) < 2 or (width, height) != even_size(width, height):
        raise ValueError("video width and height must be positive even integers")
    if out.is_symlink() or (out.exists() and not out.is_file()):
        raise ValueError("video output must be a regular file")
    if audio_path is not None:
        source = Path(audio_path)
        if not source.is_file():
            raise FileNotFoundError(f"missing audio file: {source}")
        if out.exists() and source.samefile(out):
            raise ValueError("video output conflicts with the audio source")
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-nostats",
        "-v",
        "error",
        "-xerror",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if audio_path is not None:
        cmd.extend(["-i", str(Path(audio_path).absolute()), "-map", "0:v:0", "-map", "1:a:0"])
    cmd.extend(cmd_tail)

    # Do not wait for the final frame to consume an undrained stderr pipe.
    # A render can last hours and a frame generator can fail at any point.
    with TemporaryDirectory(dir=out.parent, prefix=".chladni-") as stage, TemporaryFile() as log:
        candidate = Path(stage) / out.name
        cmd.append(str(candidate.absolute()))
        count = 0
        try:
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log) as proc:
                assert proc.stdin is not None
                for frame in frames:
                    packed = _ensure_frame(frame, width, height, channels)
                    proc.stdin.write(packed.tobytes())
                    count += 1
        except BrokenPipeError as exc:
            log.seek(0)
            detail = log.read(2000).decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg mux pipe broke: {detail}") from exc
        if not count:
            raise RuntimeError("no frames were written")
        if proc.returncode:
            log.seek(0)
            detail = log.read(2000).decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg mux failed ({proc.returncode}): {detail}")
        if not candidate.is_file() or candidate.stat().st_size < 32:
            raise RuntimeError(f"output video was not created: {out}")
        candidate.replace(out)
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
    return _ensure_frame(frame, width, height, 3)


def _ensure_frame(frame: np.ndarray, width: int, height: int, channels: int) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != channels:
        raise ValueError(f"expected HxWx{channels} frame, got {arr.shape}")
    if arr.shape[0] != height or arr.shape[1] != width:
        raise ValueError(f"frame size {arr.shape[1]}x{arr.shape[0]} != {width}x{height}")
    if arr.dtype != np.uint8:
        if not np.isfinite(arr).all():
            raise ValueError("frame contains non-finite values")
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)
