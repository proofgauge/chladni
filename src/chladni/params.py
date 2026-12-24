"""Render parameters, feature gains, and JSON/YAML config loading."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from chladni.audio import FrameFeatures


@dataclass
class RenderParams:
    """User-facing visual and workflow controls."""

    theme: str = "gold"
    palette: str = ""
    crt: float = 0.0
    title: str = "CHLADNI"
    artist: str = ""
    lyrics: str = ""
    bass_gain: float = 1.0
    mid_gain: float = 1.0
    high_gain: float = 1.0
    beat_sensitivity: float = 1.0
    particles: float = 1.0
    shake: float = 0.0
    bloom: float = 1.0
    bg_image: str = ""
    bg_opacity: float = 0.45
    logo: str = ""
    transparent: bool = False

    def validate(self) -> None:
        if not 0.0 <= self.crt <= 1.0:
            raise ValueError("--crt must be between 0 and 1")
        if not 0.0 <= self.bg_opacity <= 1.0:
            raise ValueError("--bg-opacity must be between 0 and 1")
        for name in (
            "bass_gain",
            "mid_gain",
            "high_gain",
            "beat_sensitivity",
            "particles",
            "shake",
            "bloom",
        ):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"--{name.replace('_', '-')} must be >= 0")
        if self.particles > 8.0:
            raise ValueError("--particles is a multiplier; expected a value between 0 and 8")


def apply_feature_gains(features: FrameFeatures, params: RenderParams) -> FrameFeatures:
    """Scale band energies, beat impulses, and the viz spectrum."""

    bass = float(np.clip(features.bass * params.bass_gain, 0.0, 1.5))
    sub = float(np.clip(features.sub_bass * params.bass_gain, 0.0, 1.5))
    mid = float(np.clip(features.mid * params.mid_gain, 0.0, 1.5))
    presence = float(np.clip(features.presence * params.high_gain, 0.0, 1.5))
    brilliance = float(np.clip(features.brilliance * params.high_gain, 0.0, 1.5))
    onset = float(np.clip(features.onset * params.beat_sensitivity, 0.0, 1.5))
    beat = float(np.clip(features.beat * params.beat_sensitivity, 0.0, 1.5))
    spectrum = np.asarray(features.spectrum, dtype=np.float32).copy()
    n = max(1, spectrum.size)
    bass_end = max(1, n // 3)
    mid_end = max(bass_end + 1, (2 * n) // 3)
    spectrum[:bass_end] *= params.bass_gain
    spectrum[bass_end:mid_end] *= params.mid_gain
    spectrum[mid_end:] *= params.high_gain
    spectrum = np.clip(spectrum, 0.0, 1.5)
    return replace(
        features,
        sub_bass=sub,
        bass=bass,
        mid=mid,
        presence=presence,
        brilliance=brilliance,
        onset=onset,
        beat=beat,
        spectrum=spectrum.astype(np.float32),
    )


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a flat JSON or YAML mapping of render parameters."""

    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")
    text = config_path.read_text(encoding="utf-8")
    suffix = config_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        data = parse_simple_yaml(text)
    else:
        stripped = text.lstrip()
        data = json.loads(text) if stripped.startswith("{") else parse_simple_yaml(text)
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    return {_normalize_key(str(k)): v for k, v in data.items()}


def merge_params(base: RenderParams, overrides: dict[str, Any]) -> RenderParams:
    known = {f.name for f in fields(RenderParams)}
    updates: dict[str, Any] = {}
    for key, value in overrides.items():
        name = _normalize_key(key)
        if name not in known or value is None:
            continue
        updates[name] = _coerce_value(name, value)
    merged = replace(base, **updates)
    merged.validate()
    return merged


def params_from_namespace(args: Any, config_path: str = "") -> RenderParams:
    """Merge defaults < config file < explicit CLI values."""

    params = RenderParams()
    path = config_path or getattr(args, "config", "") or ""
    if path:
        params = merge_params(params, load_config(path))
    cli: dict[str, Any] = {}
    for field in fields(RenderParams):
        if not hasattr(args, field.name):
            continue
        value = getattr(args, field.name)
        if value is None:
            continue
        if field.name == "transparent" and value is False:
            # Unset store_true must not clobber a config true.
            continue
        cli[field.name] = value
    return merge_params(params, cli)


def parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse a minimal YAML subset: comments, scalars, and one-level maps."""

    result: dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.startswith(" ") or line.startswith("\t"):
            raise ValueError("nested YAML is not supported; use a flat mapping")
        if ":" not in line:
            raise ValueError(f"invalid YAML line: {raw}")
        key, value = line.split(":", 1)
        result[key.strip()] = _parse_scalar(value.strip())
    return result


def params_to_dict(params: RenderParams) -> dict[str, Any]:
    return asdict(params)


def _normalize_key(key: str) -> str:
    return key.strip().replace("-", "_")


def _parse_scalar(value: str) -> Any:
    if value == "":
        return ""
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    lowered = value.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"null", "none", "~"}:
        return None
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _coerce_value(name: str, value: Any) -> Any:
    if name == "transparent":
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if name in {
        "crt",
        "bass_gain",
        "mid_gain",
        "high_gain",
        "beat_sensitivity",
        "particles",
        "shake",
        "bloom",
        "bg_opacity",
    }:
        return float(value)
    if name in {"theme", "palette", "title", "artist", "lyrics", "bg_image", "logo"}:
        return "" if value is None else str(value)
    return value
