"""2x2 proof sheet of all four visual modes at the peak beat."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from chladni.audio import AudioAnalysis
from chladni.lyrics import LyricCue
from chladni.render.common import load_font
from chladni.render.pipeline import MODES, render_still
from chladni.themes import get_theme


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
) -> Path:
    peak = analysis.peak_beat_index()
    theme_obj = get_theme(theme)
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
        )
        cell = Image.fromarray(frame, mode="RGB")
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
