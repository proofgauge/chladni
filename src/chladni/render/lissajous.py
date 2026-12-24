"""Audio-reactive Lissajous / XY oscilloscope with phosphor trails."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from chladni.audio import FrameFeatures
from chladni.render.common import bloom, float_from_pil, to_uint8, vignette
from chladni.themes import Theme, rgb_f


class LissajousRenderer:
    def __init__(self, width: int, height: int, theme: Theme, *, seed: int = 13) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.rng = np.random.default_rng(seed)
        self.trail = np.zeros((height, width), dtype=np.float32)
        self.phase = 0.0

    def render(self, features: FrameFeatures) -> np.ndarray:
        theme = self.theme
        image = Image.new("RGB", (self.width, self.height), theme.bg)
        draw = ImageDraw.Draw(image, "RGBA")
        self._draw_guides(draw, features)

        wave = np.asarray(features.waveform, dtype=np.float32)
        if wave.size < 8:
            wave = np.zeros(64, dtype=np.float32)
        delay = max(2, int(4 + 10 * features.presence + 6 * features.centroid))
        xs = wave
        ys = np.roll(wave, delay)
        amp = min(self.width, self.height) * (0.28 + 0.10 * features.rms + 0.06 * features.beat)
        cx, cy = self.width * 0.5, self.height * 0.5

        # Parametric companion whose ratio morphs with the spectrum.
        a = 2.0 + 3.0 * features.bass
        b = 3.0 + 3.5 * features.presence
        self.phase += 0.08 + 0.12 * features.rms
        t = np.linspace(0.0, 2.0 * np.pi, 420, dtype=np.float32)
        px = np.sin(a * t + self.phase) * (0.72 + 0.28 * features.mid)
        py = np.sin(b * t) * (0.72 + 0.28 * features.brilliance)

        scope = [
            (cx + float(x) * amp, cy - float(y) * amp) for x, y in zip(xs, ys, strict=True)
        ]
        curve = [
            (cx + float(x) * amp * 1.05, cy - float(y) * amp * 1.05)
            for x, y in zip(px, py, strict=True)
        ]
        glow_w = 7 + int(6 * features.beat)
        draw.line(curve, fill=(*theme.accent, 70), width=glow_w)
        draw.line(curve, fill=(*theme.secondary, 180), width=2)
        draw.line(scope, fill=(*theme.glow, 90), width=glow_w - 1)
        draw.line(scope, fill=(*theme.primary, 230), width=2)

        img = float_from_pil(image)
        luma = img.mean(axis=2)
        self.trail = np.maximum(self.trail * (0.78 - 0.08 * features.beat), luma)
        phosphor = self.trail[..., None] * np.array(rgb_f(theme.glow), dtype=np.float32)
        img = np.clip(img * 0.82 + phosphor * 0.55, 0.0, 1.0)
        img = bloom(img, sigma=1.7 + features.beat, strength=0.40 + 0.25 * features.beat)
        img = vignette(img, 0.5)
        return to_uint8(img)

    def _draw_guides(self, draw: ImageDraw.ImageDraw, features: FrameFeatures) -> None:
        w, h = self.width, self.height
        cx, cy = w // 2, h // 2
        col = (*self.theme.muted, 70)
        draw.line([(cx, 0), (cx, h)], fill=col, width=1)
        draw.line([(0, cy), (w, cy)], fill=col, width=1)
        radius = int(min(w, h) * (0.34 + 0.04 * features.bass))
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            outline=(*self.theme.primary, 50),
            width=1,
        )
        for k in range(1, 4):
            r = int(radius * k / 4)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(*self.theme.muted, 35), width=1)
