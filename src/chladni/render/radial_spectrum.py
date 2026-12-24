"""Circular spectrum visualizer with beat-reactive rings and spokes."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from chladni.audio import FrameFeatures
from chladni.render.common import bloom, float_from_pil, to_uint8, vignette
from chladni.themes import Theme


class RadialSpectrumRenderer:
    def __init__(self, width: int, height: int, theme: Theme, *, seed: int = 17) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.rng = np.random.default_rng(seed)
        self.spin = 0.0
        self.peaks = np.zeros(64, dtype=np.float32)

    def render(self, features: FrameFeatures) -> np.ndarray:
        theme = self.theme
        image = Image.new("RGB", (self.width, self.height), theme.bg)
        draw = ImageDraw.Draw(image, "RGBA")
        spec = np.asarray(features.spectrum, dtype=np.float32)
        if spec.size != self.peaks.size:
            xp = np.linspace(0.0, 1.0, spec.size)
            spec = np.interp(np.linspace(0.0, 1.0, self.peaks.size), xp, spec).astype(np.float32)
        self.peaks = np.maximum(self.peaks * 0.90, spec)
        self.spin += 0.012 + 0.03 * features.rms + 0.04 * features.beat

        cx, cy = self.width * 0.5, self.height * 0.5
        base_r = min(self.width, self.height) * (0.16 + 0.04 * features.bass + 0.03 * features.beat)
        max_len = min(self.width, self.height) * (0.28 + 0.06 * features.energy)
        n = spec.size
        for i, (val, peak) in enumerate(zip(spec, self.peaks, strict=True)):
            ang = self.spin + (i / n) * 2.0 * np.pi
            # Mirror for a balanced mandala.
            for sign in (1.0, -1.0):
                a = sign * ang
                ca, sa = float(np.cos(a)), float(np.sin(a))
                r0 = base_r
                r1 = base_r + max_len * float(val) * (0.75 + 0.45 * features.beat)
                rp = base_r + max_len * float(peak)
                x0, y0 = cx + ca * r0, cy + sa * r0
                x1, y1 = cx + ca * r1, cy + sa * r1
                xp, yp = cx + ca * rp, cy + sa * rp
                color = theme.primary if i % 2 == 0 else theme.secondary
                draw.line([(x0, y0), (x1, y1)], fill=(*color, 220), width=3)
                draw.ellipse([xp - 2, yp - 2, xp + 2, yp + 2], fill=(*theme.glow, 200))

        # Inner pulse core
        core = base_r * (0.72 + 0.18 * features.bass)
        draw.ellipse(
            [cx - core, cy - core, cx + core, cy + core],
            outline=(*theme.accent, 200),
            width=2,
        )
        inner = core * (0.45 + 0.2 * features.beat)
        draw.ellipse(
            [cx - inner, cy - inner, cx + inner, cy + inner],
            fill=(*theme.glow, int(40 + 80 * features.beat)),
        )
        img = float_from_pil(image)
        img = bloom(img, sigma=1.8 + 1.2 * features.beat, strength=0.42 + 0.28 * features.beat)
        img = vignette(img, 0.5)
        return to_uint8(img)
