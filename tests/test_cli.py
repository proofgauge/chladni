from __future__ import annotations

from pathlib import Path

from chladni.cli import main
from chladni.video import probe_media


def test_demo_audio_cli(tmp_path):
    out = tmp_path / "demo.wav"
    assert main(["demo-audio", "--out", str(out), "--duration", "1.0"]) == 0
    assert out.is_file()
    assert out.stat().st_size > 1000


def test_render_cli(tmp_path, demo_wav):
    out = tmp_path / "out.mp4"
    code = main(
        [
            "render",
            "--audio",
            str(demo_wav),
            "--mode",
            "kinetic-type",
            "--out",
            str(out),
            "--theme",
            "obsidian",
            "--title",
            "CLI",
            "--artist",
            "TEST",
            "--width",
            "160",
            "--height",
            "90",
            "--max-frames",
            "8",
            "--crt",
            "0.2",
        ]
    )
    assert code == 0
    assert out.is_file()
    info = probe_media(out)
    kinds = {s["codec_type"] for s in info["streams"]}
    assert kinds >= {"video", "audio"}


def test_preview_cli(tmp_path, demo_wav):
    out = tmp_path / "sheet.png"
    code = main(
        [
            "preview",
            "--audio",
            str(demo_wav),
            "--out",
            str(out),
            "--theme",
            "phosphor",
            "--cell-width",
            "160",
            "--cell-height",
            "90",
            "--title",
            "PREVIEW",
        ]
    )
    assert code == 0
    assert Path(out).is_file()
    assert out.stat().st_size > 1000


def test_crt_out_of_range(demo_wav, tmp_path):
    code = main(
        [
            "preview",
            "--audio",
            str(demo_wav),
            "--out",
            str(tmp_path / "x.png"),
            "--crt",
            "1.5",
        ]
    )
    assert code == 1
