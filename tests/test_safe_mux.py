"""Media export checks using only flat pixels and silence."""

import subprocess
import wave

import numpy as np
import pytest
from PIL import Image

from chladni.cli import main
from chladni.video import mux_video, mux_webm_alpha, probe_media, write_png_sequence


@pytest.fixture
def silence(tmp_path):
    path = tmp_path / "silent.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", ""))
        f.writeframes(bytes(2 * 48000))
    return path


def test_select_rendered_frames_even_with_larger_video_on_audio_input(tmp_path):
    path = tmp_path / "source.mkv"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=128x72:r=8:d=1",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=1", str(path),
        ],
        check=True,
    )
    frames = [np.zeros((36, 64, 3), np.uint8)] * 8
    out = mux_video(frames, path, tmp_path / "out.mp4", fps=8, width=64, height=36)
    video, audio = probe_media(out)["streams"]
    assert (video["width"], video["height"], int(video["nb_frames"])) == (64, 36, 8)
    assert audio["codec_type"] == "audio"


def test_interrupted_encoder_preserves_old_clip(tmp_path, silence):
    def interrupted():
        yield np.zeros((36, 64, 3), np.uint8)
        raise ValueError("lost frame")

    out = tmp_path / "out.mp4"
    out.write_bytes(b"previous")
    with pytest.raises(ValueError, match="lost frame"):
        mux_video(interrupted(), silence, out, fps=8, width=64, height=36)
    assert out.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {out, silence}


def test_hard_link_to_source_is_protected(tmp_path, silence):
    out = tmp_path / "output.mp4"
    out.hardlink_to(silence)
    with pytest.raises(ValueError, match="conflicts"):
        mux_video([], silence, out, fps=30, width=64, height=36)


@pytest.mark.parametrize("w,h,fps", [(0, 2, 8), (65, 36, 8), (10, 10, np.nan), (8, 8, 0)])
def test_bad_video_geometry_before_iteration(tmp_path, w, h, fps):
    with pytest.raises(ValueError):
        mux_webm_alpha([], None, tmp_path / "out.webm", fps=fps, width=w, height=h)
    assert not list(tmp_path.iterdir())


def test_preserve_float_alpha_and_avoid_stale_tail(tmp_path):
    frame = np.full((36, 64, 4), 0.5, np.float32)
    dest = tmp_path / "overlay"
    dest.mkdir()
    write_png_sequence([frame, frame], dest, width=64, height=36)
    with Image.open(dest / "frame_00000.png") as image:
        assert image.getpixel((0, 0)) == (128, 128, 128, 128)
    with pytest.raises(ValueError, match="empty directory"):
        write_png_sequence([frame], dest, width=64, height=36)
    assert len(list(dest.iterdir())) == 2


def test_incomplete_png_sequence_is_never_published(tmp_path):
    frames = [np.ones((1, 2, 4)), np.full((1, 2, 4), np.nan)]
    with pytest.raises(ValueError, match="finite"):
        write_png_sequence(frames, tmp_path / "overlay", width=2, height=1)
    assert not list(tmp_path.iterdir())


def test_cli_no_silent_fallback_to_default_dimensions(tmp_path, silence):
    out = tmp_path / "out.mp4"
    args = ["render", "--mode", "chladni-plate", "--audio", str(silence), "--out", str(out)]
    assert main(args + ["--width", "32"]) == 1
    assert not out.exists()
