"""Background, logo, lyric, shake, bloom, and alpha overlay compositing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from chladni.audio import FrameFeatures
from chladni.lyrics import LyricCue, cue_at
from chladni.render.common import bloom, draw_tracked_text, float_from_pil, load_font, to_uint8
from chladni.themes import Theme


def load_image_rgb(path: str | Path, size: tuple[int, int]) -> np.ndarray:
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")
    image = Image.open(image_path).convert("RGB")
    image = _cover_resize(image, size)
    return np.asarray(image, dtype=np.uint8)


def load_logo_rgba(path: str | Path) -> Image.Image:
    logo_path = Path(path)
    if not logo_path.is_file():
        raise FileNotFoundError(f"logo not found: {logo_path}")
    return Image.open(logo_path).convert("RGBA")


def composite_background(
    frame: np.ndarray,
    background: np.ndarray,
    opacity: float,
) -> np.ndarray:
    """Blend cover art under the audio-reactive frame.

    ``opacity`` is the background weight: 0 keeps the visual, 1 favors the cover.
    """

    opacity = float(np.clip(opacity, 0.0, 1.0))
    vis = frame.astype(np.float32) / 255.0
    bg = background.astype(np.float32) / 255.0
    # Screen-leaning composite so bright nodal / terrain energy stays readable.
    screen = 1.0 - (1.0 - bg) * (1.0 - vis)
    mixed = bg * opacity + vis * (1.0 - opacity) * 0.55 + screen * (1.0 - opacity) * 0.45
    return to_uint8(mixed)


def overlay_logo(
    frame: np.ndarray,
    logo: Image.Image,
    features: FrameFeatures,
    *,
    margin_ratio: float = 0.035,
) -> np.ndarray:
    h, w = frame.shape[:2]
    canvas = Image.fromarray(frame, mode="RGB").convert("RGBA")
    target_w = max(16, int(w * (0.11 + 0.025 * features.beat)))
    scale = target_w / max(1, logo.size[0])
    target_h = max(8, int(logo.size[1] * scale))
    mark = logo.resize((target_w, target_h), Image.Resampling.LANCZOS)
    alpha = mark.getchannel("A")
    pulse = 0.42 + 0.28 * features.beat + 0.10 * features.rms
    alpha = alpha.point(lambda p: int(p * pulse))
    mark.putalpha(alpha)
    mx = int(w * margin_ratio)
    my = int(h * margin_ratio)
    canvas.alpha_composite(mark, (w - target_w - mx, h - target_h - my))
    return np.asarray(canvas.convert("RGB"), dtype=np.uint8)


def overlay_lyrics(
    frame: np.ndarray,
    lyrics: list[LyricCue],
    features: FrameFeatures,
    theme: Theme,
) -> np.ndarray:
    cue = cue_at(lyrics, features.time)
    if cue is None or not cue.text:
        return frame
    image = Image.fromarray(frame, mode="RGB")
    h, w = frame.shape[:2]
    beat = features.beat
    size = int(min(w, h) * (0.048 + 0.012 * beat))
    tracking = 1.5 + 10.0 * beat
    glow_r = int(3 + 10 * beat)
    # Soft plate behind the line so lyrics read on busy modes.
    plate = Image.new("RGBA", image.size, (0, 0, 0, 0))
    from PIL import ImageDraw

    draw = ImageDraw.Draw(plate)
    band_h = int(h * 0.16)
    y0 = int(h * 0.78)
    draw.rectangle([0, y0, w, min(h, y0 + band_h)], fill=(*theme.bg, int(90 + 50 * beat)))
    image = Image.alpha_composite(image.convert("RGBA"), plate).convert("RGB")
    draw_tracked_text(
        image,
        cue.text,
        load_font("serif", size),
        (w * 0.5, h * 0.86),
        theme.text,
        tracking=tracking,
        glow=theme.glow,
        glow_radius=glow_r,
    )
    return np.asarray(image, dtype=np.uint8)


def apply_shake(frame: np.ndarray, features: FrameFeatures, amount: float) -> np.ndarray:
    if amount <= 1e-6 or features.beat <= 0.02:
        return frame
    h, w = frame.shape[:2]
    mag = amount * features.beat * min(w, h) * 0.018
    dx = int(round(np.sin(features.time * 37.0) * mag))
    dy = int(round(np.cos(features.time * 29.0) * mag * 0.7))
    if dx == 0 and dy == 0:
        return frame
    shifted = np.roll(frame, shift=(dy, dx), axis=(0, 1))
    if dy > 0:
        shifted[:dy] = frame[:dy]
    elif dy < 0:
        shifted[dy:] = frame[dy:]
    if dx > 0:
        shifted[:, :dx] = frame[:, :dx]
    elif dx < 0:
        shifted[:, dx:] = frame[:, dx:]
    return shifted


def apply_post_bloom(frame: np.ndarray, amount: float, beat: float) -> np.ndarray:
    if abs(amount - 1.0) < 1e-3:
        return frame
    img = frame.astype(np.float32) / 255.0
    strength = max(0.0, 0.22 * amount + 0.12 * beat * amount)
    if amount < 1.0:
        # Mix back toward a lightly blurred plate to reduce glow.
        soft = gaussian_filter(img, sigma=(0.6, 0.6, 0.0))
        img = img * amount + soft * (1.0 - amount) * 0.35 + img * (1.0 - amount) * 0.65
        return to_uint8(img)
    img = bloom(img, sigma=1.6 + 1.2 * beat, strength=strength)
    return to_uint8(img)


def frame_to_rgba(frame: np.ndarray, theme: Theme) -> np.ndarray:
    """Key the theme background toward transparency for overlay export."""

    rgb = frame.astype(np.float32)
    bg = np.array(theme.bg, dtype=np.float32)
    dist = np.linalg.norm(rgb - bg[None, None, :], axis=2)
    luma = rgb.mean(axis=2)
    keyed = np.clip((dist - 10.0) / 42.0, 0.0, 1.0)
    alpha = np.clip(keyed * 0.75 + (luma / 255.0) * 0.70, 0.0, 1.0)
    alpha = np.where(dist < 18.0, alpha * 0.25, alpha)
    rgba = np.zeros((frame.shape[0], frame.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = frame
    rgba[..., 3] = (alpha * 255.0 + 0.5).astype(np.uint8)
    return rgba


def _cover_resize(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    tw, th = size
    sw, sh = image.size
    scale = max(tw / max(sw, 1), th / max(sh, 1))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = image.resize((nw, nh), Image.Resampling.LANCZOS)
    left = max(0, (nw - tw) // 2)
    top = max(0, (nh - th) // 2)
    return resized.crop((left, top, left + tw, top + th))


def blend_frames(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    t = float(np.clip(t, 0.0, 1.0))
    mixed = a.astype(np.float32) * (1.0 - t) + b.astype(np.float32) * t
    return np.clip(mixed + 0.5, 0, 255).astype(np.uint8)


# Imported by tests that want the float helper without pulling pipeline.
def as_float(frame: np.ndarray) -> np.ndarray:
    return float_from_pil(Image.fromarray(frame, mode="RGB"))
