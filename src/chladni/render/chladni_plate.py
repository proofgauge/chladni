"""True 2D Chladni standing-wave plate with physically settling sand."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from chladni.audio import FrameFeatures
from chladni.render.common import add_color, blank_canvas, bloom, to_uint8, vignette
from chladni.themes import Theme, rgb_f


def chladni_field(x: np.ndarray, y: np.ndarray, n: float, m: float) -> np.ndarray:
    """Square-plate Chladni amplitude: cos(n π x) cos(m π y) − cos(m π x) cos(n π y)."""

    return np.cos(n * np.pi * x) * np.cos(m * np.pi * y) - np.cos(m * np.pi * x) * np.cos(
        n * np.pi * y
    )


class ChladniPlateRenderer:
    """Sand is agitated at antinodes and collects on nodal lines."""

    def __init__(
        self,
        width: int,
        height: int,
        theme: Theme,
        *,
        particle_count: int | None = None,
        seed: int = 11,
    ) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.rng = np.random.default_rng(seed)
        area = width * height
        self.n_particles = particle_count or int(np.clip(area * 0.028, 3500, 28000))
        self.n = 3.0
        self.m = 2.0
        self.target_n = 3.0
        self.target_m = 2.0
        self._layout_plate()
        self.px = self.rng.uniform(0.02, 0.98, self.n_particles).astype(np.float32)
        self.py = self.rng.uniform(0.02, 0.98, self.n_particles).astype(np.float32)
        self.vx = np.zeros(self.n_particles, dtype=np.float32)
        self.vy = np.zeros(self.n_particles, dtype=np.float32)
        self._grid_x, self._grid_y = self._plate_grids()
        self.settle(steps=28, vibration=0.55)

    def _layout_plate(self) -> None:
        margin = 0.08
        side = int(min(self.width, self.height) * (1.0 - 2 * margin))
        side = max(32, side)
        self.plate_size = side
        self.x0 = (self.width - side) // 2
        self.y0 = (self.height - side) // 2

    def _plate_grids(self) -> tuple[np.ndarray, np.ndarray]:
        s = self.plate_size
        lin = np.linspace(0.0, 1.0, s, dtype=np.float32)
        gx, gy = np.meshgrid(lin, lin)
        return gx, gy

    def settle(self, steps: int = 20, vibration: float = 0.5) -> None:
        dummy = FrameFeatures(
            index=0,
            time=0.0,
            rms=0.4,
            sub_bass=0.4,
            bass=0.5,
            mid=0.4,
            presence=0.3,
            brilliance=0.2,
            centroid=0.3,
            onset=0.0,
            beat=0.0,
            spectrum=np.zeros(64, dtype=np.float32),
            waveform=np.zeros(256, dtype=np.float32),
        )
        for _ in range(steps):
            self._step_particles(dummy, vibration=vibration, beat=0.0)

    def render(self, features: FrameFeatures) -> np.ndarray:
        self._update_modes(features)
        vibration = 0.28 + 0.85 * features.rms + 0.55 * features.bass
        self._step_particles(features, vibration=vibration, beat=features.beat)
        if features.onset > 0.45:
            self._scatter(features.onset)

        img = blank_canvas(self.width, self.height, self.theme)
        self._draw_stage(img, features)
        plate = self._render_plate(features)
        y0, x0 = self.y0, self.x0
        s = self.plate_size
        img[y0 : y0 + s, x0 : x0 + s] = plate
        img = bloom(img, sigma=1.8 + 1.4 * features.beat, strength=0.42 + 0.35 * features.beat)
        img = vignette(img, 0.5)
        return to_uint8(img)

    def _update_modes(self, features: FrameFeatures) -> None:
        # Frequency bands drive continuous mode numbers; beats snap/jump.
        bass_drive = 0.55 * features.bass + 0.45 * features.sub_bass
        high_drive = 0.55 * features.presence + 0.45 * features.brilliance
        self.target_n = 2.0 + 6.5 * bass_drive + 1.4 * features.mid
        self.target_m = 2.0 + 6.0 * high_drive + 1.2 * features.centroid
        if features.onset > 0.5:
            jump = 1.0 + 2.0 * features.onset
            self.target_n += jump * (1.0 if features.bass > features.presence else 0.4)
            self.target_m += jump * (1.0 if features.presence >= features.bass else 0.4)
        ease = 0.18 + 0.35 * features.beat
        self.n += (self.target_n - self.n) * ease
        self.m += (self.target_m - self.m) * ease
        self.n = float(np.clip(self.n, 1.4, 11.0))
        self.m = float(np.clip(self.m, 1.4, 11.0))
        # n == m makes the antisymmetric Chladni field vanish identically.
        if abs(self.n - self.m) < 0.55:
            self.m = float(np.clip(self.n + 0.85, 1.4, 11.0))
            if abs(self.n - self.m) < 0.55:
                self.m = float(np.clip(self.n - 0.85, 1.4, 11.0))

    def _step_particles(self, features: FrameFeatures, vibration: float, beat: float) -> None:
        z = chladni_field(self.px, self.py, self.n, self.m)
        amp = np.abs(z).astype(np.float32)
        # Vibration throws sand off antinodes; nodes stay quiet.
        kick = (0.004 + 0.018 * vibration + 0.03 * beat) * amp
        self.vx += self.rng.normal(0.0, 1.0, self.n_particles).astype(np.float32) * kick
        self.vy += self.rng.normal(0.0, 1.0, self.n_particles).astype(np.float32) * kick
        # Gentle nodal attraction so patterns lock quickly on CPU.
        eps = 1.5e-3
        zx = chladni_field(np.clip(self.px + eps, 0, 1), self.py, self.n, self.m)
        zy = chladni_field(self.px, np.clip(self.py + eps, 0, 1), self.n, self.m)
        gx = (np.abs(zx) - amp) / eps
        gy = (np.abs(zy) - amp) / eps
        pull = 0.012 + 0.01 * (1.0 - features.rms)
        self.vx -= gx.astype(np.float32) * pull
        self.vy -= gy.astype(np.float32) * pull
        friction = 0.78 - 0.08 * beat
        self.vx *= friction
        self.vy *= friction
        self.px += self.vx
        self.py += self.vy
        self._bounce()

    def _scatter(self, onset: float) -> None:
        mag = 0.012 + 0.04 * onset
        self.vx += self.rng.normal(0.0, mag, self.n_particles).astype(np.float32)
        self.vy += self.rng.normal(0.0, mag, self.n_particles).astype(np.float32)

    def _bounce(self) -> None:
        for pos, vel in ((self.px, self.vx), (self.py, self.vy)):
            low = pos < 0.0
            high = pos > 1.0
            pos[low] = -pos[low]
            vel[low] *= -0.4
            pos[high] = 2.0 - pos[high]
            vel[high] *= -0.4
            np.clip(pos, 0.0, 1.0, out=pos)

    def _draw_stage(self, img: np.ndarray, features: FrameFeatures) -> None:
        h, w = img.shape[:2]
        # radial stage light behind the plate
        ys, xs = np.indices((h, w), dtype=np.float32)
        cx, cy = w * 0.5, h * 0.5
        r = np.sqrt(((xs - cx) / w) ** 2 + ((ys - cy) / h) ** 2)
        glow = np.exp(-r * r * 6.5) * (0.18 + 0.22 * features.energy)
        add_color(img, glow, rgb_f(self.theme.glow))
        # faint concentric rings
        rings = 0.035 * (0.5 + 0.5 * np.sin(r * 48.0 - features.time * 3.0))
        add_color(img, rings * np.exp(-r * 3.0), rgb_f(self.theme.muted))

    def _render_plate(self, features: FrameFeatures) -> np.ndarray:
        s = self.plate_size
        theme = self.theme
        plate = np.zeros((s, s, 3), dtype=np.float32)
        plate[...] = tuple(c * 0.72 for c in rgb_f(theme.plate))

        # brushed metal
        noise = self.rng.normal(0.0, 0.015, (s, s)).astype(np.float32)
        brush = 0.02 * np.sin(np.linspace(0, 40, s, dtype=np.float32))[None, :]
        metal = 1.0 + noise + brush
        plate *= metal[..., None]

        field = chladni_field(self._grid_x, self._grid_y, self.n, self.m)
        sigma = 0.045 + 0.02 * (1.0 - min(features.centroid, 1.0))
        nodes = np.exp(-(field * field) / (2.0 * sigma * sigma)).astype(np.float32)
        shimmer = 0.85 + 0.15 * np.sin(features.time * 28.0 + field * 6.0)
        nodes *= shimmer.astype(np.float32)

        # sand density from particles
        ix = np.clip((self.px * (s - 1)).astype(np.int32), 0, s - 1)
        iy = np.clip((self.py * (s - 1)).astype(np.int32), 0, s - 1)
        density = np.zeros((s, s), dtype=np.float32)
        np.add.at(density, (iy, ix), 1.0)
        density = gaussian_filter(density, sigma=0.85 + 0.4 * features.beat)
        if density.max() > 0:
            density /= density.max()
        density = np.clip(density * 1.8, 0.0, 1.0)

        sand = np.clip(
            0.78 * density + 0.42 * nodes * (0.25 + 0.75 * np.clip(density * 1.4, 0, 1)),
            0.0,
            1.0,
        )
        sand = gaussian_filter(sand, sigma=0.4)
        glow_amt = 0.35 + 0.65 * features.beat + 0.25 * features.onset
        add_color(plate, sand * (0.62 + 0.38 * glow_amt), rgb_f(theme.sand))
        add_color(plate, nodes * 0.16 * glow_amt, rgb_f(theme.glow))

        # plate rim
        rim = np.zeros((s, s), dtype=np.float32)
        t = max(2, s // 90)
        rim[:t, :] = 1
        rim[-t:, :] = 1
        rim[:, :t] = 1
        rim[:, -t:] = 1
        add_color(plate, rim * 0.55, rgb_f(theme.secondary))
        inner = np.zeros((s, s), dtype=np.float32)
        inner[t : t + 1, t:-t] = 1
        inner[-t - 1 : -t, t:-t] = 1
        inner[t:-t, t : t + 1] = 1
        inner[t:-t, -t - 1 : -t] = 1
        add_color(plate, inner * 0.25, rgb_f(theme.accent))

        # beat flash across the plate
        if features.beat > 0.05:
            plate += features.beat * 0.08 * np.array(rgb_f(theme.glow), dtype=np.float32)
        return np.clip(plate, 0.0, 1.0)
