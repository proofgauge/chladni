"""Classic synthwave perspective grid with a reactive sun and horizon."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from chladni.audio import FrameFeatures
from chladni.render.common import bloom, float_from_pil, to_uint8, vignette
from chladni.themes import Theme


class SynthwaveGridRenderer:
    def __init__(self, width: int, height: int, theme: Theme, *, seed: int = 23) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.rng = np.random.default_rng(seed)
        self.scroll = 0.0
        self.ridge = np.zeros(48, dtype=np.float32)

    def render(self, features: FrameFeatures) -> np.ndarray:
        theme = self.theme
        image = Image.new("RGB", (self.width, self.height), theme.bg)
        draw = ImageDraw.Draw(image, "RGBA")
        spec = np.asarray(features.spectrum, dtype=np.float32)
        xp = np.linspace(0.0, 1.0, spec.size)
        ridge = np.interp(np.linspace(0.0, 1.0, self.ridge.size), xp, spec).astype(np.float32)
        self.ridge = 0.65 * ridge + 0.35 * self.ridge
        self.scroll = (self.scroll + 0.045 + 0.05 * features.rms + 0.03 * features.beat) % 1.0

        h = self.height
        horizon = int(h * 0.46)
        self._draw_sky(draw, features, horizon)
        self._draw_sun(draw, features, horizon)
        self._draw_mountains(draw, features, horizon)
        self._draw_grid(draw, features, horizon)
        img = float_from_pil(image)
        img = bloom(img, sigma=1.6 + features.beat, strength=0.36 + 0.22 * features.beat)
        img = vignette(img, 0.46)
        return to_uint8(img)

    def _draw_sky(self, draw: ImageDraw.ImageDraw, features: FrameFeatures, horizon: int) -> None:
        bg = self.theme.bg
        fog = self.theme.fog
        for y in range(horizon + 1):
            t = y / max(horizon, 1)
            col = tuple(int(bg[i] * (1 - t) + fog[i] * t) for i in range(3))
            draw.line([(0, y), (self.width, y)], fill=col)
        draw.rectangle([0, horizon, self.width, self.height], fill=(*self.theme.fog, 255))

    def _draw_sun(self, draw: ImageDraw.ImageDraw, features: FrameFeatures, horizon: int) -> None:
        cx = self.width * 0.5
        radius = self.height * (0.11 + 0.025 * features.bass + 0.02 * features.beat)
        cy = horizon - radius * 0.15
        for i in range(10, 0, -1):
            r = radius * (1.0 + 0.16 * i)
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r],
                fill=(*self.theme.glow, int(10 + 5 * (10 - i) + 16 * features.beat)),
            )
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=(*self.theme.secondary, 240),
        )
        slit = max(2, int(radius * 0.10))
        for k in range(5):
            y = int(cy - radius * 0.05 + k * slit * 1.65)
            if y < horizon:
                draw.rectangle(
                    [cx - radius, y, cx + radius, min(horizon, y + slit // 2)],
                    fill=(*self.theme.bg, 170),
                )

    def _draw_mountains(
        self, draw: ImageDraw.ImageDraw, features: FrameFeatures, horizon: int
    ) -> None:
        w = self.width
        pts = [(0, horizon)]
        n = self.ridge.size
        for i, val in enumerate(self.ridge):
            x = (i / (n - 1)) * w
            y = horizon - (8 + 46 * float(val) * (0.7 + 0.5 * features.bass))
            pts.append((x, y))
        pts.append((w, horizon))
        draw.polygon(pts, fill=(*self.theme.accent, 160))
        draw.line(pts[1:-1], fill=(*self.theme.primary, 200), width=2)

    def _draw_grid(self, draw: ImageDraw.ImageDraw, features: FrameFeatures, horizon: int) -> None:
        w, h = self.width, self.height
        # Horizontal perspective lines scrolling toward camera.
        rows = 18
        for i in range(rows):
            v = ((i + self.scroll) / rows) ** 1.35
            y = horizon + (h - horizon) * v
            alpha = int(70 + 140 * v + 40 * features.beat)
            draw.line([(0, y), (w, y)], fill=(*self.theme.primary, min(255, alpha)), width=1)
        # Verticals converging on the vanishing point.
        cols = 16
        vx, vy = w * 0.5, float(horizon)
        for i in range(cols + 1):
            x = (i / cols) * w
            alpha = int(80 + 50 * features.mid)
            draw.line([(vx, vy), (x, h)], fill=(*self.theme.secondary, alpha), width=1)
        draw.line([(0, horizon), (w, horizon)], fill=(*self.theme.glow, 220), width=2)
