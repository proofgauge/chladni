"""2x2 proof sheet of all four visual modes at the peak beat."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from chladni.audio import AudioAnalysis
from chladni.lyrics import LyricCue
from chladni.params import RenderParams
from chladni.render.common import load_font
from chladni.render.pipeline import MODES, render_still
from chladni.themes import get_theme, resolve_theme


def render_preview_sheet(
    analysis: AudioAnalysis,
    out_path: str | Path,
    *,
    theme: str = "gold",
    title: str = "CHLADNI",
    artist: str = "",
    lyrics: list[LyricCue] | None = None,
    crt: float = 0.0,
    cell_width: int = 960,
    cell_height: int = 540,
    seed: int = 11,
    params=None,
) -> Path:
    peak = analysis.peak_beat_index()
    palette = params.palette if params else ""
    theme_obj = resolve_theme(theme, palette)
    cells: list[Image.Image] = []
    labels = {
        "chladni-plate": "CHLADNI PLATE",
        "waveform-terrain": "WAVEFORM TERRAIN",
        "kinetic-type": "KINETIC TYPE",
        "crt-vhs": "CRT / VHS",
    }
    for mode in MODES:
        frame = render_still(
            analysis,
            mode,
            peak,
            theme=theme,
            width=cell_width,
            height=cell_height,
            crt=crt if mode != "crt-vhs" else max(crt, 0.75),
            title=title,
            artist=artist,
            lyrics=lyrics,
            seed=seed,
            params=params,
        )
        rgb = frame[..., :3] if frame.ndim == 3 and frame.shape[2] == 4 else frame
        cell = Image.fromarray(rgb, mode="RGB")
        _label_cell(cell, labels[mode], theme_obj.text, theme_obj.bg)
        cells.append(cell)

    sheet = Image.new("RGB", (cell_width * 2, cell_height * 2), theme_obj.bg)
    sheet.paste(cells[0], (0, 0))
    sheet.paste(cells[1], (cell_width, 0))
    sheet.paste(cells[2], (0, cell_height))
    sheet.paste(cells[3], (cell_width, cell_height))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG", optimize=True)
    return out


def _label_cell(
    image: Image.Image,
    text: str,
    fill: tuple[int, int, int],
    bg: tuple[int, int, int],
) -> None:
    draw = ImageDraw.Draw(image, "RGBA")
    font = load_font("mono", max(14, image.size[0] // 42))
    pad = 10
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = 16, image.size[1] - th - 22
    draw.rectangle([x - pad, y - 6, x + tw + pad, y + th + 8], fill=(*bg, 180))
    draw.text((x, y), text, font=font, fill=(*fill, 255))


def sheet_array(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def render_v2_proof_sheet(
    analysis: AudioAnalysis,
    out_path: str | Path,
    *,
    lyrics: list[LyricCue] | None = None,
    bg_image: str = "",
    logo: str = "",
    cell_width: int = 960,
    cell_height: int = 540,
    seed: int = 11,
) -> Path:
    """Showcase auto-director cuts, synced lyrics, custom palette, and cover art."""

    from chladni.director import plan_scenes, scene_at

    scenes = plan_scenes(analysis)
    first = scenes[0]
    later = scenes[min(1, len(scenes) - 1)]
    mid_a = min(analysis.n_frames - 1, first.start + max(1, first.duration_frames // 2))
    mid_b = min(analysis.n_frames - 1, later.start + max(1, later.duration_frames // 2))
    peak = analysis.peak_beat_index()

    panels = [
        (
            "AUTO DIRECTOR  ·  " + scene_at(scenes, mid_a).mode.upper(),
            render_still(
                analysis,
                "auto",
                mid_a,
                theme="gold",
                width=cell_width,
                height=cell_height,
                title="CHLADNI",
                artist="PINNACLE",
                lyrics=lyrics,
                seed=seed,
            ),
            get_theme("gold"),
        ),
        (
            "AUTO DIRECTOR  ·  " + scene_at(scenes, mid_b).mode.upper(),
            render_still(
                analysis,
                "auto",
                mid_b,
                theme="gold",
                width=cell_width,
                height=cell_height,
                title="CHLADNI",
                artist="PINNACLE",
                lyrics=lyrics,
                seed=seed,
            ),
            get_theme("gold"),
        ),
        (
            "CUSTOM PALETTE  ·  LRC SYNC",
            render_still(
                analysis,
                "chladni-plate",
                peak,
                theme="gold",
                palette="#12081c,#ff4fd8,#3cf0ff",
                width=cell_width,
                height=cell_height,
                title="CHLADNI",
                artist="PINNACLE",
                lyrics=lyrics,
                seed=seed,
                params=RenderParams(
                    theme="gold",
                    palette="#12081c,#ff4fd8,#3cf0ff",
                    title="CHLADNI",
                    artist="PINNACLE",
                    bloom=1.15,
                    shake=0.35,
                ),
            ),
            resolve_theme("gold", "#12081c,#ff4fd8,#3cf0ff"),
        ),
        (
            "COVER ART  ·  LOGO COMPOSITE",
            render_still(
                analysis,
                "waveform-terrain",
                peak,
                theme="cyber",
                width=cell_width,
                height=cell_height,
                title="CHLADNI",
                artist="PINNACLE",
                lyrics=lyrics,
                seed=seed,
                params=RenderParams(
                    theme="cyber",
                    title="CHLADNI",
                    artist="PINNACLE",
                    bg_image=bg_image,
                    bg_opacity=0.42,
                    logo=logo,
                    bloom=1.1,
                ),
            ),
            get_theme("cyber"),
        ),
    ]

    sheet = Image.new("RGB", (cell_width * 2, cell_height * 2), (6, 6, 8))
    positions = [(0, 0), (cell_width, 0), (0, cell_height), (cell_width, cell_height)]
    for (label, frame, theme_obj), pos in zip(panels, positions, strict=True):
        rgb = frame[..., :3] if frame.ndim == 3 and frame.shape[2] == 4 else frame
        cell = Image.fromarray(rgb, mode="RGB")
        _label_cell(cell, label, theme_obj.text, theme_obj.bg)
        sheet.paste(cell, pos)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG", optimize=True)
    return out

