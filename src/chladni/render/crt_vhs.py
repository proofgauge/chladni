"""Standalone CRT/VHS mode: phosphor scope, spectrum, titles, then tube FX."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from chladni.audio import FrameFeatures
from chladni.crt import apply_crt
from chladni.render.common import draw_tracked_text, float_from_pil, load_font, to_uint8
from chladni.themes import Theme


class CrtVhsRenderer:
    def __init__(
        self,
        width: int,
        height: int,
        theme: Theme,
        *,
        title: str = "CHLADNI",
        artist: str = "",
        crt_amount: float = 0.85,
        seed: int = 5,
    ) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.title = title or "CHLADNI"
        self.artist = artist
        self.crt_amount = float(np.clip(max(crt_amount, 0.62), 0.0, 1.0))
        self.seed = seed
        self.persist = np.zeros((height, width), dtype=np.float32)

    def render(self, features: FrameFeatures) -> np.ndarray:
        theme = self.theme
        image = Image.new("RGB", (self.width, self.height), theme.bg)
        draw = ImageDraw.Draw(image, "RGBA")
        self._draw_grid(draw, features)
        self._draw_scope(draw, features)
        self._draw_bars(draw, features)
        self._draw_hud(image, draw, features)
        img = float_from_pil(image)
        # phosphor persistence
        luma = img.mean(axis=2)
        self.persist = np.maximum(self.persist * 0.82, luma)
        glow = self.persist[..., None] * np.array(theme.primary, dtype=np.float32) / 255.0
        img = np.clip(img * 0.78 + glow * 0.45, 0.0, 1.0)
        frame = to_uint8(img)
        return apply_crt(
            frame,
            self.crt_amount,
            beat=features.beat,
            time=features.time,
            theme=theme,
            seed=self.seed,
        )

    def _draw_grid(self, draw: ImageDraw.ImageDraw, features: FrameFeatures) -> None:
        w, h = self.width, self.height
        step = max(16, min(w, h) // 18)
        alpha = int(28 + 30 * features.mid)
        col = (*self.theme.muted, alpha)
        for x in range(0, w, step):
            draw.line([(x, 0), (x, h)], fill=col, width=1)
        for y in range(0, h, step):
            draw.line([(0, y), (w, y)], fill=col, width=1)
        # center crosshair
        cx, cy = w // 2, int(h * 0.48)
        draw.line([(cx, 0), (cx, h)], fill=(*self.theme.primary, 50), width=1)
        draw.line([(0, cy), (w, cy)], fill=(*self.theme.primary, 50), width=1)

    def _draw_scope(self, draw: ImageDraw.ImageDraw, features: FrameFeatures) -> None:
        wave = np.asarray(features.waveform, dtype=np.float32)
        if wave.size < 2:
            return
        w, h = self.width, self.height
        cy = h * 0.48
        amp = h * (0.16 + 0.10 * features.rms + 0.06 * features.beat)
        pts = []
        for i, sample in enumerate(wave):
            x = (i / (wave.size - 1)) * (w * 0.86) + w * 0.07
            y = cy - float(sample) * amp
            pts.append((x, y))
        glow = (*self.theme.glow, 90)
        core = (*self.theme.primary, 230)
        draw.line(pts, fill=glow, width=6)
        draw.line(pts, fill=core, width=2)

    def _draw_bars(self, draw: ImageDraw.ImageDraw, features: FrameFeatures) -> None:
        spec = features.spectrum
        n = spec.size
        w, h = self.width, self.height
        left = w * 0.08
        right = w * 0.92
        base = h * 0.82
        max_h = h * 0.16
        span = right - left
        bw = span / n
        for i, val in enumerate(spec):
            bh = max_h * float(val)
            x0 = left + i * bw + 1
            x1 = left + (i + 1) * bw - 1
            color = self.theme.secondary if val > 0.7 else self.theme.accent
            draw.rectangle([x0, base - bh, x1, base], fill=(*color, 210))
            # peak cap
            draw.rectangle([x0, base - bh - 2, x1, base - bh], fill=(*self.theme.glow, 230))

    def _draw_hud(
        self, image: Image.Image, draw: ImageDraw.ImageDraw, features: FrameFeatures
    ) -> None:
        w, h = self.width, self.height
        title_size = int(min(w, h) * 0.055)
        draw_tracked_text(
            image,
            self.title.upper(),
            load_font("mono", title_size),
            (w * 0.5, h * 0.12),
            self.theme.text,
            tracking=3.0 + 8.0 * features.beat,
            glow=self.theme.glow,
            glow_radius=int(3 + 8 * features.beat),
        )
        if self.artist:
            draw_tracked_text(
                image,
                self.artist.upper(),
                load_font("mono", int(title_size * 0.55)),
                (w * 0.5, h * 0.18),
                self.theme.secondary,
                tracking=4.0,
                glow=self.theme.primary,
                glow_radius=3,
            )
        hud = (
            f"RMS {features.rms:0.2f}  BASS {features.bass:0.2f}  "
            f"CENT {features.centroid:0.2f}  BEAT {features.beat:0.2f}"
        )
        draw_tracked_text(
            image,
            hud,
            load_font("mono", max(10, int(min(w, h) * 0.022))),
            (w * 0.5, h * 0.93),
            self.theme.muted,
            tracking=1.0,
        )
        # REC lamp
        lamp = (220, 40, 40) if int(features.time * 2) % 2 == 0 else (80, 20, 20)
        draw.ellipse([w * 0.06, h * 0.06, w * 0.06 + 12, h * 0.06 + 12], fill=lamp)
        draw_tracked_text(
            image,
            "REC",
            load_font("mono", 14),
            (w * 0.06 + 36, h * 0.06 + 6),
            lamp,
            tracking=1.5,
        )
