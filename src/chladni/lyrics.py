"""LRC and SRT lyric parsers for kinetic-type cards."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_LRC_LINE = re.compile(
    r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\](.*)$"
)
_SRT_TIME = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


@dataclass(frozen=True)
class LyricCue:
    start: float
    end: float
    text: str


def load_lyrics(path: str | Path) -> list[LyricCue]:
    lyric_path = Path(path)
    if not lyric_path.is_file():
        raise FileNotFoundError(f"lyrics file not found: {lyric_path}")
    text = lyric_path.read_text(encoding="utf-8-sig")
    suffix = lyric_path.suffix.lower()
    if suffix == ".lrc":
        return parse_lrc(text)
    if suffix == ".srt":
        return parse_srt(text)
    # sniff
    if "-->" in text:
        return parse_srt(text)
    return parse_lrc(text)


def parse_lrc(text: str) -> list[LyricCue]:
    raw: list[tuple[float, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = _LRC_LINE.match(line)
        if not match:
            continue
        minutes = int(match.group(1))
        seconds = int(match.group(2))
        frac = match.group(3) or "0"
        if len(frac) == 1:
            millis = int(frac) * 100
        elif len(frac) == 2:
            millis = int(frac) * 10
        else:
            millis = int(frac[:3])
        start = minutes * 60 + seconds + millis / 1000.0
        lyric = match.group(4).strip()
        if lyric:
            raw.append((start, lyric))
    raw.sort(key=lambda item: item[0])
    cues: list[LyricCue] = []
    for i, (start, lyric) in enumerate(raw):
        end = raw[i + 1][0] if i + 1 < len(raw) else start + 4.0
        cues.append(LyricCue(start=start, end=end, text=lyric))
    return cues


def parse_srt(text: str) -> list[LyricCue]:
    cues: list[LyricCue] = []
    blocks = re.split(r"\n\s*\n", text.strip(), flags=re.MULTILINE)
    for block in blocks:
        lines = [ln.strip("\ufeff") for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        time_line = lines[0] if "-->" in lines[0] else (lines[1] if len(lines) > 1 else "")
        match = _SRT_TIME.search(time_line)
        if not match:
            continue
        start = _hms(match.group(1), match.group(2), match.group(3), match.group(4))
        end = _hms(match.group(5), match.group(6), match.group(7), match.group(8))
        body_start = 1 if "-->" in lines[0] else 2
        body = " ".join(lines[body_start:]).strip()
        if body:
            cues.append(LyricCue(start=start, end=end, text=body))
    cues.sort(key=lambda cue: cue.start)
    return cues


def cue_at(cues: list[LyricCue], time: float) -> LyricCue | None:
    current = None
    for cue in cues:
        if cue.start <= time < cue.end:
            return cue
        if cue.start <= time:
            current = cue
    return current


def _hms(h: str, m: str, s: str, frac: str) -> float:
    millis = int(frac.ljust(3, "0")[:3])
    return int(h) * 3600 + int(m) * 60 + int(s) + millis / 1000.0
