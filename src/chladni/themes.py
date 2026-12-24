"""Color themes for all render modes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    name: str
    bg: tuple[int, int, int]
    plate: tuple[int, int, int]
    primary: tuple[int, int, int]
    secondary: tuple[int, int, int]
    accent: tuple[int, int, int]
    glow: tuple[int, int, int]
    sand: tuple[int, int, int]
    text: tuple[int, int, int]
    muted: tuple[int, int, int]
    fog: tuple[int, int, int]


THEMES: dict[str, Theme] = {
    "gold": Theme(
        name="gold",
        bg=(8, 6, 4),
        plate=(28, 20, 12),
        primary=(232, 184, 74),
        secondary=(255, 224, 150),
        accent=(196, 98, 32),
        glow=(255, 196, 80),
        sand=(255, 214, 120),
        text=(255, 236, 200),
        muted=(140, 110, 70),
        fog=(18, 12, 8),
    ),
    "cyber": Theme(
        name="cyber",
        bg=(4, 6, 14),
        plate=(10, 16, 32),
        primary=(0, 240, 255),
        secondary=(255, 40, 180),
        accent=(120, 80, 255),
        glow=(80, 255, 240),
        sand=(180, 255, 255),
        text=(230, 250, 255),
        muted=(70, 110, 150),
        fog=(6, 10, 22),
    ),
    "obsidian": Theme(
        name="obsidian",
        bg=(6, 6, 10),
        plate=(16, 16, 22),
        primary=(196, 198, 214),
        secondary=(168, 140, 255),
        accent=(90, 110, 180),
        glow=(210, 214, 240),
        sand=(230, 232, 245),
        text=(236, 238, 248),
        muted=(90, 92, 110),
        fog=(10, 10, 16),
    ),
    "phosphor": Theme(
        name="phosphor",
        bg=(2, 8, 4),
        plate=(6, 18, 10),
        primary=(80, 255, 120),
        secondary=(180, 255, 160),
        accent=(40, 180, 90),
        glow=(120, 255, 140),
        sand=(190, 255, 170),
        text=(200, 255, 210),
        muted=(40, 110, 60),
        fog=(4, 12, 6),
    ),
}

THEME_NAMES = tuple(THEMES.keys())


def get_theme(name: str) -> Theme:
    key = name.strip().lower()
    if key not in THEMES:
        known = ", ".join(THEME_NAMES)
        raise ValueError(f"unknown theme {name!r}; expected one of: {known}")
    return THEMES[key]


def resolve_theme(theme: str = "gold", palette: str = "") -> Theme:
    base = get_theme(theme or "gold")
    if palette and palette.strip():
        return theme_from_palette(palette, base=base)
    return base


def theme_from_palette(palette: str, base: Theme | None = None) -> Theme:
    """Build a theme from ``#bg,#primary,#accent`` (hashes optional)."""

    parts = [p.strip() for p in palette.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError('--palette must be "#bg,#primary,#accent"')
    bg = parse_hex_color(parts[0])
    primary = parse_hex_color(parts[1])
    accent = parse_hex_color(parts[2])
    secondary = _mix(primary, (255, 255, 255), 0.35)
    glow = _mix(primary, (255, 255, 255), 0.2)
    sand = _mix(primary, secondary, 0.4)
    text = _mix(primary, (255, 255, 255), 0.55)
    muted = _mix(primary, bg, 0.55)
    plate = _mix(bg, primary, 0.12)
    fog = _mix(bg, primary, 0.08)
    return Theme(
        name="custom",
        bg=bg,
        plate=plate,
        primary=primary,
        secondary=secondary,
        accent=accent,
        glow=glow,
        sand=sand,
        text=text,
        muted=muted,
        fog=fog,
    )


def parse_hex_color(value: str) -> tuple[int, int, int]:
    raw = value.strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        raise ValueError(f"invalid hex color {value!r}")
    try:
        r = int(raw[0:2], 16)
        g = int(raw[2:4], 16)
        b = int(raw[4:6], 16)
    except ValueError as exc:
        raise ValueError(f"invalid hex color {value!r}") from exc
    return (r, g, b)


def rgb_f(color: tuple[int, int, int]) -> tuple[float, float, float]:
    return (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)


def _mix(
    a: tuple[int, int, int], b: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )
