"""Beat-synced kinetic typography with lyric cards and particle dust."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from chladni.audio import FrameFeatures
from chladni.lyrics import LyricCue, cue_at
from chladni.render.common import (
    bloom,
    draw_tracked_text,
    float_from_pil,
    load_font,
    to_uint8,
    vignette,
)
from chladni.themes import Theme


class KineticTypeRenderer:
    def __init__(
        self,
        width: int,
        height: int,
        theme: Theme,
        *,
        title: str = "CHLADNI",
        artist: str = "",
        lyrics: list[LyricCue] | None = None,
        seed: int = 19,
        particle_scale: float = 1.0,
    ) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.title = title or "CHLADNI"
        self.artist = artist
        self.lyrics = lyrics or []
        self.rng = np.random.default_rng(seed)
        n = int(np.clip(width * height * 0.00035 * max(particle_scale, 0.0), 20, 840))
        self.dust_x = self.rng.uniform(0, width, n).astype(np.float32)
        self.dust_y = self.rng.uniform(0, height, n).astype(np.float32)
        self.dust_z = self.rng.uniform(0.3, 1.0, n).astype(np.float32)
        self.dust_v = self.rng.uniform(0.15, 0.7, n).astype(np.float32)

    def render(self, features: FrameFeatures) -> np.ndarray:
        theme = self.theme
        image = Image.new("RGB", (self.width, self.height), theme.bg)
        draw = ImageDraw.Draw(image, "RGBA")
        self._draw_backdrop(draw, features)
        self._step_dust(features)
        self._draw_dust(draw, features)

        beat = features.beat
        onset = features.onset
        scale = 1.0 + 0.10 * beat + 0.06 * onset
        tracking = 2.0 + 18.0 * beat + 8.0 * features.presence
        glow_r = int(4 + 14 * beat + 6 * features.rms)

        title_size = int(min(self.width, self.height) * 0.11 * scale)
        artist_size = int(min(self.width, self.height) * 0.038 * (1.0 + 0.04 * beat))
        lyric_size = int(min(self.width, self.height) * 0.055 * (1.0 + 0.08 * beat))

        cx = self.width * 0.5
        cy = self.height * 0.46

        cue = cue_at(self.lyrics, features.time) if self.lyrics else None
        show_title_card = features.time < 1.6 or cue is None

        if show_title_card:
            draw_tracked_text(
                image,
                self.title.upper(),
                load_font("display", title_size),
                (cx, cy - self.height * 0.04),
                theme.text,
                tracking=tracking * 0.55,
                glow=theme.glow,
                glow_radius=glow_r,
            )
            if self.artist:
                draw_tracked_text(
                    image,
                    self.artist.upper(),
                    load_font("display_medium", artist_size),
                    (cx, cy + self.height * 0.08),
                    theme.secondary,
                    tracking=tracking * 0.9,
                    glow=theme.primary,
                    glow_radius=max(2, glow_r // 2),
                )
        else:
            draw_tracked_text(
                image,
                self.title.upper(),
                load_font("display_medium", max(12, int(title_size * 0.38))),
                (cx, self.height * 0.12),
                theme.secondary,
                tracking=tracking * 0.4,
                glow=theme.glow,
                glow_radius=max(2, glow_r // 2),
            )
        if cue is not None:
            lyric_y = cy + (self.height * 0.18 if show_title_card else 0.0)
            draw_tracked_text(
                image,
                cue.text,
                load_font("serif", lyric_size),
                (cx, lyric_y),
                theme.text,
                tracking=tracking * 0.35,
                glow=theme.glow,
                glow_radius=glow_r,
            )

        # hairline rules
        rule_w = self.width * (0.22 + 0.18 * beat)
        y_rule = cy + self.height * 0.16
        draw.line(
            [(cx - rule_w, y_rule), (cx + rule_w, y_rule)],
            fill=(*theme.primary, int(90 + 120 * beat)),
            width=1,
        )

        self._draw_spectrum_footer(draw, features)
        img = float_from_pil(image)
        img = bloom(img, sigma=1.6 + beat, strength=0.28 + 0.25 * beat)
        img = vignette(img, 0.52)
        return to_uint8(img)

    def _draw_backdrop(self, draw: ImageDraw.ImageDraw, features: FrameFeatures) -> None:
        w, h = self.width, self.height
        # slow scanning bars
        for i in range(7):
            y = int((h * (i + 1) / 8 + features.time * 12) % h)
            alpha = int(18 + 30 * features.mid)
            draw.line([(0, y), (w, y)], fill=(*self.theme.muted, alpha), width=1)
        # corner ticks
        m = int(min(w, h) * 0.06)
        col = (*self.theme.primary, 140)
        for x0, y0, x1, y1 in (
            (m, m, m + 28, m),
            (m, m, m, m + 28),
            (w - m, m, w - m - 28, m),
            (w - m, m, w - m, m + 28),
            (m, h - m, m + 28, h - m),
            (m, h - m, m, h - m - 28),
            (w - m, h - m, w - m - 28, h - m),
            (w - m, h - m, w - m, h - m - 28),
        ):
            draw.line([(x0, y0), (x1, y1)], fill=col, width=2)

    def _step_dust(self, features: FrameFeatures) -> None:
        w, h = self.width, self.height
        drift = 0.4 + 1.8 * features.rms + 2.4 * features.beat
        self.dust_y -= self.dust_v * drift
        self.dust_x += np.sin(self.dust_y * 0.02 + features.time) * 0.35
        wrap = self.dust_y < -4
        n_wrap = int(np.count_nonzero(wrap))
        if n_wrap:
            self.dust_y[wrap] = h + self.rng.uniform(0, 12, n_wrap)
            self.dust_x[wrap] = self.rng.uniform(0, w, n_wrap)
        self.dust_x %= w

    def _draw_dust(self, draw: ImageDraw.ImageDraw, features: FrameFeatures) -> None:
        for x, y, z in zip(self.dust_x, self.dust_y, self.dust_z, strict=True):
            r = 0.6 + 1.8 * z + 1.2 * features.beat
            alpha = int(40 + 140 * z * (0.4 + 0.6 * features.energy))
            color = (*self.theme.sand, min(255, alpha))
            draw.ellipse([x - r, y - r, x + r, y + r], fill=color)

    def _draw_spectrum_footer(self, draw: ImageDraw.ImageDraw, features: FrameFeatures) -> None:
        spec = features.spectrum
        n = spec.size
        w, h = self.width, self.height
        base = h * 0.90
        max_h = h * 0.08
        gap = w / n
        for i, val in enumerate(spec):
            bh = max_h * float(val) * (0.7 + 0.5 * features.beat)
            x0 = i * gap + 1
            x1 = (i + 1) * gap - 1
            if x1 <= x0:
                x1 = x0 + 1
            color = self.theme.primary if i % 2 == 0 else self.theme.secondary
            draw.rectangle([x0, base - bh, x1, base], fill=(*color, 230))
