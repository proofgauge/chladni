"""Retro-futuristic scrolling FFT terrain with perspective projection."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from chladni.audio import FrameFeatures
from chladni.render.common import bloom, float_from_pil, to_uint8, vignette
from chladni.themes import Theme, rgb_f


class WaveformTerrainRenderer:
    def __init__(self, width: int, height: int, theme: Theme, *, seed: int = 3) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.rng = np.random.default_rng(seed)
        self.cols = 64
        self.rows = 36
        self.history = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.scroll = 0.0

    def warmup(self, frames: list[FrameFeatures], until: int) -> None:
        start = max(0, until - self.rows)
        if start == 0 and frames:
            for _ in range(self.rows):
                self._push(frames[0])
        for i in range(start, until):
            self._push(frames[i])

    def render(self, features: FrameFeatures) -> np.ndarray:
        self._push(features)
        image = Image.new("RGB", (self.width, self.height), self.theme.bg)
        draw = ImageDraw.Draw(image, "RGBA")
        self._draw_sky(draw, features)
        self._draw_terrain(draw, features)
        img = float_from_pil(image)
        img = bloom(img, sigma=1.8 + 1.1 * features.beat, strength=0.38 + 0.22 * features.beat)
        img = vignette(img, 0.46)
        return to_uint8(img)

    def _push(self, features: FrameFeatures) -> None:
        spec = np.asarray(features.spectrum, dtype=np.float32)
        if spec.size != self.cols:
            xp = np.linspace(0.0, 1.0, spec.size)
            xq = np.linspace(0.0, 1.0, self.cols)
            spec = np.interp(xq, xp, spec).astype(np.float32)
        kernel = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float32)
        padded = np.pad(spec, 2, mode="edge")
        spec = np.convolve(padded, kernel, mode="valid")
        spec = np.clip(spec * (0.40 + 0.70 * features.rms) + features.beat * 0.08, 0.0, 1.25)
        self.history = np.roll(self.history, 1, axis=0)
        prev = self.history[1]
        self.history[0] = 0.62 * spec + 0.38 * prev
        self.scroll += 0.11 + 0.05 * features.rms

    def _draw_sky(self, draw: ImageDraw.ImageDraw, features: FrameFeatures) -> None:
        w, h = self.width, self.height
        horizon = int(h * 0.42)
        bg = self.theme.bg
        fog = self.theme.fog
        for y in range(horizon + 2):
            t = y / max(horizon, 1)
            col = tuple(int(bg[i] * (1 - t) + fog[i] * t) for i in range(3))
            draw.line([(0, y), (w, y)], fill=col)
        # synthwave sun sitting on the horizon
        cx = w * 0.5
        cy = horizon - h * 0.01
        radius = h * (0.075 + 0.018 * features.bass + 0.02 * features.beat)
        glow = self.theme.glow
        for i in range(12, 0, -1):
            r = radius * (1.0 + 0.18 * i)
            alpha = int(8 + 6 * (12 - i) + 18 * features.beat)
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r],
                fill=(*glow, min(70, alpha)),
            )
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=(*self.theme.secondary, 235),
        )
        # sun scan slits
        slit = max(2, int(radius * 0.12))
        for k in range(4):
            y = int(cy - radius * 0.15 + k * slit * 1.7)
            draw.rectangle([cx - radius, y, cx + radius, y + slit // 2], fill=(*self.theme.bg, 160))
        draw.line([(0, horizon), (w, horizon)], fill=(*self.theme.primary, 210), width=2)
        glow_h = int(5 + 8 * features.beat)
        for k in range(glow_h):
            a = int(100 * (1 - k / max(glow_h, 1)) * (0.45 + 0.55 * features.energy))
            draw.line([(0, horizon + k), (w, horizon + k)], fill=(*self.theme.glow, a))

    def _draw_terrain(self, draw: ImageDraw.ImageDraw, features: FrameFeatures) -> None:
        w, h = self.width, self.height
        horizon = h * 0.42
        height_scale = 0.11 + 0.07 * features.bass + 0.04 * features.beat
        frac = self.scroll % 1.0
        # ground wash under the mesh
        draw.polygon(
            [(0, horizon), (w, horizon), (w, h), (0, h)],
            fill=(*self.theme.fog, 255),
        )
        for row in range(self.rows - 1):
            near = (row + frac) / self.rows
            for col in range(self.cols - 1):
                p_fl = self._project_point(row, col, frac, height_scale, horizon)
                p_fr = self._project_point(row, col + 1, frac, height_scale, horizon)
                p_nl = self._project_point(row + 1, col, frac, height_scale, horizon)
                p_nr = self._project_point(row + 1, col + 1, frac, height_scale, horizon)
                peak = float(
                    max(
                        self.history[min(row, self.rows - 1), col],
                        self.history[min(row, self.rows - 1), col + 1],
                        self.history[min(row + 1, self.rows - 1), col],
                        self.history[min(row + 1, self.rows - 1), min(col + 1, self.cols - 1)],
                    )
                )
                fill = _terrain_color(self.theme, near, peak, features.beat)
                quad = [p_nl, p_nr, p_fr, p_fl]
                draw.polygon(quad, fill=fill)
                line_a = int(80 + 130 * near + 40 * features.beat)
                draw.line(
                    quad + [quad[0]],
                    fill=(*self.theme.primary, min(255, line_a)),
                    width=1 if near < 0.5 else 2,
                )
                if peak > 0.62 and near > 0.28:
                    draw.line(
                        [p_nl, p_nr],
                        fill=(*self.theme.secondary, int(90 + 130 * features.beat)),
                        width=2,
                    )

    def _project_point(
        self,
        row: int,
        col: int,
        frac: float,
        height_scale: float,
        horizon: float,
    ) -> tuple[float, float]:
        src_row = int(np.clip(row, 0, self.rows - 1))
        # row 0 = far / horizon, last row = near / camera
        v = np.clip((row + frac) / self.rows, 0.0, 1.15)
        persp = 0.16 + 0.84 * (v**1.25)
        u = col / (self.cols - 1)
        x = self.width * 0.5 + (u - 0.5) * self.width * 1.22 * persp
        y = horizon + (self.height - horizon + 8) * (v**1.08)
        ht = float(self.history[src_row, col]) * height_scale
        y -= ht * self.height * (0.18 + 0.55 * persp)
        return float(x), float(y)


def _terrain_color(
    theme: Theme, near: float, peak: float, beat: float
) -> tuple[int, int, int, int]:
    base = np.array(rgb_f(theme.fog))
    ridge = np.array(rgb_f(theme.primary))
    accent = np.array(rgb_f(theme.accent))
    t = float(np.clip(0.18 * near + 0.82 * peak, 0.0, 1.0))
    col = base * (1.0 - 0.55 * t) + ridge * t * 0.42 + accent * peak * 0.28
    col += beat * 0.08 * np.array(rgb_f(theme.glow))
    rgb = tuple(int(np.clip(c, 0, 1) * 255) for c in col)
    alpha = int(150 + 90 * near)
    return (*rgb, min(255, alpha))
