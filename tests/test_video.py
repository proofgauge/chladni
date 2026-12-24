from __future__ import annotations

import numpy as np

from chladni.video import aspect_size, mux_video, probe_media


def test_aspect_sizes():
    assert aspect_size("16:9") == (1280, 720)
    w, h = aspect_size("9:16")
    assert (w, h) == (720, 1280)
    assert aspect_size("1:1")[0] == aspect_size("1:1")[1]


def test_mux_mp4_with_audio(tmp_path, demo_wav):
    width, height, fps = 160, 90, 30
    n = 12

    def frames():
        for i in range(n):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[..., 0] = (i * 20) % 255
            img[..., 1] = 40
            img[..., 2] = 80
            yield img

    out = tmp_path / "clip.mp4"
    mux_video(frames(), demo_wav, out, fps=fps, width=width, height=height)
    assert out.is_file()
    info = probe_media(out)
    kinds = {s["codec_type"] for s in info["streams"]}
    assert "video" in kinds
    assert "audio" in kinds
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    audio = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert video["codec_name"] == "h264"
    assert video["pix_fmt"] == "yuv420p"
    assert audio["codec_name"] == "aac"
    assert int(video["width"]) == width
    assert int(video["height"]) == height
