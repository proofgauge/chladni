"""Shared drawing, bloom, fonts, and color helpers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

from chladni.themes import Theme, rgb_f

FONT_CANDIDATES = {
    "display": [
        "/usr/share/fonts/truetype/macos/Inter-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDisplay-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "display_medium": [
        "/usr/share/fonts/truetype/macos/Inter-SemiBold.ttf",
        "/usr/share/fonts/truetype/macos/Inter-Medium.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "sans": [
        "/usr/share/fonts/truetype/macos/Inter-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf",
        "/usr/share/fonts/truetype/macos/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ],
    "serif": [
        "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    ],
}


def blank_canvas(width: int, height: int, theme: Theme) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.float32)
    img[...] = rgb_f(theme.bg)
    return img


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def from_uint8(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def bloom(img: np.ndarray, sigma: float = 2.4, strength: float = 0.55) -> np.ndarray:
    glow = gaussian_filter(img, sigma=(sigma, sigma, 0.0))
    return np.clip(img + glow * strength, 0.0, 1.0)


def vignette(img: np.ndarray, strength: float = 0.55) -> np.ndarray:
    h, w = img.shape[:2]
    ys, xs = np.indices((h, w), dtype=np.float32)
    nx = (xs / max(w - 1, 1)) * 2.0 - 1.0
    ny = (ys / max(h - 1, 1)) * 2.0 - 1.0
    r = np.sqrt(nx * nx + ny * ny)
    vig = np.clip(1.0 - strength * np.clip(r - 0.2, 0.0, 1.2) ** 1.5, 0.2, 1.0)
    return img * vig[..., None]


def lerp_color(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    t = float(np.clip(t, 0.0, 1.0))
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def add_color(img: np.ndarray, mask: np.ndarray, color: tuple[float, float, float]) -> None:
    img[..., 0] += mask * color[0]
    img[..., 1] += mask * color[1]
    img[..., 2] += mask * color[2]


@lru_cache(maxsize=64)
def load_font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(8, int(size))
    for path in FONT_CANDIDATES.get(kind, FONT_CANDIDATES["sans"]):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def pil_from_float(img: np.ndarray) -> Image.Image:
    return Image.fromarray(to_uint8(img), mode="RGB")


def float_from_pil(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def draw_tracked_text(
    image: Image.Image,
    text: str,
    font: ImageFont.ImageFont,
    center: tuple[float, float],
    fill: tuple[int, int, int],
    tracking: float = 0.0,
    glow: tuple[int, int, int] | None = None,
    glow_radius: int = 0,
) -> None:
    if not text:
        return
    dummy = ImageDraw.Draw(image)
    widths = []
    for ch in text:
        bbox = dummy.textbbox((0, 0), ch, font=font)
        widths.append(bbox[2] - bbox[0])
    spacing = tracking
    total = sum(widths) + spacing * max(0, len(text) - 1)
    x = center[0] - total / 2.0
    y = center[1]
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for ch, w in zip(text, widths, strict=True):
        draw.text((x, y), ch, font=font, fill=(*fill, 255), anchor="lm")
        x += w + spacing
    if glow is not None and glow_radius > 0:
        glow_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(glow_layer)
        x = center[0] - total / 2.0
        for ch, w in zip(text, widths, strict=True):
            gdraw.text((x, y), ch, font=font, fill=(*glow, 180), anchor="lm")
            x += w + spacing
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=glow_radius))
        image.paste(Image.alpha_composite(image.convert("RGBA"), glow_layer).convert("RGB"))
    image.paste(Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB"))


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
