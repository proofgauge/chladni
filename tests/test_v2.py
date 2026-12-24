from __future__ import annotations

import json

import numpy as np
from PIL import Image

from chladni.composite import (
    composite_background,
    frame_to_rgba,
    overlay_logo,
    overlay_lyrics,
)
from chladni.lyrics import parse_lrc, parse_srt
from chladni.params import (
    RenderParams,
    apply_feature_gains,
    load_config,
    merge_params,
    parse_simple_yaml,
)
from chladni.render.pipeline import render_frame_sequence, render_still
from chladni.themes import get_theme, parse_hex_color, resolve_theme, theme_from_palette
from chladni.video import export_render, probe_media, write_png_sequence


def test_lrc_and_srt_files(tmp_path):
    lrc = tmp_path / "song.lrc"
    lrc.write_text("[00:00.00] Alpha\n[00:01.00] Beta\n", encoding="utf-8")
    srt = tmp_path / "song.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nAlpha\n\n2\n00:00:01,000 --> 00:00:02,000\nBeta\n",
        encoding="utf-8",
    )
    from chladni.lyrics import load_lyrics

    assert load_lyrics(lrc)[1].text == "Beta"
    assert load_lyrics(srt)[0].text == "Alpha"
    assert parse_lrc(lrc.read_text())[0].start == 0.0
    assert parse_srt(srt.read_text())[1].end == 2.0


def test_custom_palette_and_hex():
    assert parse_hex_color("#0a0b0c") == (10, 11, 12)
    assert parse_hex_color("abc") == (170, 187, 204)
    theme = theme_from_palette("#12081c,#ff4fd8,#3cf0ff")
    assert theme.name == "custom"
    assert theme.bg == (18, 8, 28)
    assert theme.primary == (255, 79, 216)
    assert theme.accent == (60, 240, 255)
    resolved = resolve_theme("gold", "#000000,#ffffff,#ff0000")
    assert resolved.bg == (0, 0, 0)
    assert resolve_theme("cyber").name == "cyber"


def test_config_json_and_yaml(tmp_path):
    payload = {
        "theme": "cyber",
        "bass_gain": 1.4,
        "palette": "#010203,#aabbcc,#112233",
        "transparent": False,
    }
    json_path = tmp_path / "show.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    yaml_path = tmp_path / "show.yaml"
    yaml_path.write_text(
        "theme: phosphor\nbass-gain: 1.3\nshake: 0.4\ntransparent: true\n",
        encoding="utf-8",
    )
    loaded = load_config(json_path)
    assert loaded["bass_gain"] == 1.4
    params = merge_params(RenderParams(), loaded)
    assert params.theme == "cyber"
    assert params.bass_gain == 1.4
    yml = load_config(yaml_path)
    yparams = merge_params(RenderParams(), yml)
    assert yparams.theme == "phosphor"
    assert yparams.bass_gain == 1.3
    assert yparams.shake == 0.4
    assert yparams.transparent is True
    parsed = parse_simple_yaml("title: NIGHT\nbloom: 1.2\n")
    assert parsed["title"] == "NIGHT"
    assert parsed["bloom"] == 1.2


def test_feature_gains(analysis):
    feat = analysis.frame_at(10)
    params = RenderParams(bass_gain=1.5, mid_gain=0.5, high_gain=1.2, beat_sensitivity=1.4)
    gained = apply_feature_gains(feat, params)
    assert gained.bass == min(1.5, feat.bass * 1.5) or gained.bass >= feat.bass
    assert gained.mid <= feat.mid * 0.5 + 1e-6 or feat.mid == 0
    assert gained.beat >= feat.beat or feat.beat == 0


def _solid(path, color, size=(64, 36), mode="RGB"):
    Image.new(mode, size, color).save(path)
    return path


def test_bg_logo_and_lyrics_compositing(tmp_path, analysis):
    bg = np.zeros((36, 64, 3), dtype=np.uint8)
    bg[..., 0] = 200
    frame = np.zeros((36, 64, 3), dtype=np.uint8)
    frame[..., 1] = 180
    mixed = composite_background(frame, bg, 0.5)
    assert mixed.shape == frame.shape
    assert not np.array_equal(mixed, frame)
    assert mixed[..., 0].mean() > 20

    logo_path = tmp_path / "logo.png"
    Image.new("RGBA", (20, 10), (255, 220, 80, 255)).save(logo_path)
    logo = Image.open(logo_path).convert("RGBA")
    stamped = overlay_logo(frame, logo, analysis.frame_at(5))
    assert stamped.shape == frame.shape
    assert not np.array_equal(stamped, frame)

    lyrics = parse_lrc("[00:00.00] HELLO PLATE\n[00:01.50] SECOND\n")
    captioned = overlay_lyrics(frame, lyrics, analysis.frame_at(2), get_theme("gold"))
    assert captioned.shape == frame.shape
    assert captioned.max() > frame.max()


def test_lyrics_overlay_on_non_kinetic_mode(analysis, tmp_path):
    lyrics = parse_lrc("[00:00.00] NODAL LINE\n[00:01.00] SAND\n")
    plain = render_still(
        analysis, "chladni-plate", 8, theme="gold", width=160, height=90, particle_count=300
    )
    captioned = render_still(
        analysis,
        "chladni-plate",
        8,
        theme="gold",
        width=160,
        height=90,
        particle_count=300,
        lyrics=lyrics,
    )
    assert captioned.shape == plain.shape
    assert not np.array_equal(captioned, plain)


def test_auto_mode_renders(analysis):
    frames = list(
        render_frame_sequence(
            analysis,
            "auto",
            theme="gold",
            width=128,
            height=72,
            title="AUTO",
            max_frames=12,
            particle_count=250,
        )
    )
    assert len(frames) == 12
    assert frames[0].shape == (72, 128, 3)
    assert frames[-1].max() > 10


def test_new_parameters_change_frame(analysis):
    base = RenderParams(theme="gold", bloom=1.0, shake=0.0, particles=1.0)
    shaken = RenderParams(theme="gold", bloom=1.4, shake=1.2, particles=0.6, bass_gain=1.4)
    a = render_still(
        analysis,
        "kinetic-type",
        10,
        width=128,
        height=72,
        params=base,
        particle_count=200,
    )
    b = render_still(
        analysis,
        "kinetic-type",
        10,
        width=128,
        height=72,
        params=shaken,
        particle_count=200,
    )
    assert a.shape == b.shape
    assert not np.array_equal(a, b)


def test_transparent_png_and_webm(tmp_path, demo_wav, analysis):
    theme = get_theme("gold")
    frames = []
    for i in range(6):
        rgb = render_still(
            analysis,
            "kinetic-type",
            i,
            width=64,
            height=36,
            params=RenderParams(theme="gold", transparent=True),
            particle_count=80,
        )
        assert rgb.shape == (36, 64, 4)
        frames.append(rgb)
    seq = write_png_sequence(frames, tmp_path / "seq", width=64, height=36)
    png = Image.open(seq / "frame_00000.png")
    assert png.mode == "RGBA"
    assert png.size == (64, 36)

    rgba = frame_to_rgba(np.zeros((36, 64, 3), dtype=np.uint8), theme)
    assert rgba.shape[2] == 4
    assert rgba[..., 3].max() < 48

    webm = tmp_path / "overlay.webm"
    export_render(
        frames,
        demo_wav,
        webm,
        fps=30,
        width=64,
        height=36,
        transparent=True,
    )
    assert webm.is_file()
    info = probe_media(webm)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert video["codec_name"] == "vp9"
    kinds = {s["codec_type"] for s in info["streams"]}
    assert "audio" in kinds


def test_cli_v2_flags(tmp_path, demo_wav):
    from chladni.cli import main

    cover = tmp_path / "cover.png"
    logo = tmp_path / "logo.png"
    _solid(cover, (20, 40, 80), size=(80, 46))
    Image.new("RGBA", (16, 16), (255, 200, 40, 220)).save(logo)
    lyrics = tmp_path / "line.lrc"
    lyrics.write_text("[00:00.00] V2 LINE\n", encoding="utf-8")
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps({"theme": "obsidian", "bloom": 1.1}), encoding="utf-8")
    out = tmp_path / "v2.mp4"
    code = main(
        [
            "render",
            "--audio",
            str(demo_wav),
            "--mode",
            "auto",
            "--out",
            str(out),
            "--config",
            str(config),
            "--palette",
            "#101018,#d0d4ff,#7080c0",
            "--lyrics",
            str(lyrics),
            "--bg-image",
            str(cover),
            "--logo",
            str(logo),
            "--shake",
            "0.3",
            "--width",
            "160",
            "--height",
            "90",
            "--max-frames",
            "6",
        ]
    )
    assert code == 0
    assert out.is_file()

    seq = tmp_path / "overlay_frames"
    code = main(
        [
            "render",
            "--audio",
            str(demo_wav),
            "--mode",
            "chladni-plate",
            "--out",
            str(seq),
            "--transparent",
            "--width",
            "64",
            "--height",
            "36",
            "--max-frames",
            "4",
            "--particles",
            "0.4",
        ]
    )
    assert code == 0
    assert (seq / "frame_00000.png").is_file()
    assert Image.open(seq / "frame_00000.png").mode == "RGBA"
