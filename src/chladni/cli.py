"""Command-line interface for chladni."""

from __future__ import annotations

import argparse
import sys

from chladni import __version__
from chladni.audio import analyze_audio
from chladni.lyrics import load_lyrics
from chladni.preview import render_preview_sheet
from chladni.render.pipeline import MODES, render_frame_sequence
from chladni.synth import generate_demo_audio, write_wav
from chladni.themes import THEME_NAMES
from chladni.video import aspect_size, mux_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chladni",
        description="CPU-only physics-driven audio-reactive music video generator",
    )
    parser.add_argument("--version", action="version", version=f"chladni {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo-audio", help="synthesize a procedural demo track")
    demo.add_argument("--out", default="chladni-demo.wav", help="output WAV path")
    demo.add_argument("--duration", type=float, default=6.0, help="duration in seconds")
    demo.add_argument("--bpm", type=float, default=120.0)
    demo.add_argument("--seed", type=int, default=7)

    render = sub.add_parser("render", help="render an audio-reactive music video")
    _add_common_visual_args(render)
    render.add_argument("--audio", required=True, help="input audio (WAV/MP3/FLAC/OGG)")
    render.add_argument("--mode", required=True, choices=MODES)
    render.add_argument("--out", required=True, help="output MP4 path")
    render.add_argument("--fps", type=int, choices=(30, 60), default=30)
    render.add_argument("--aspect", choices=("16:9", "9:16", "1:1"), default="16:9")
    render.add_argument("--width", type=int, default=0, help="override long-edge derived size")
    render.add_argument("--height", type=int, default=0)
    render.add_argument("--seed", type=int, default=11)
    render.add_argument("--max-frames", type=int, default=0, help=argparse.SUPPRESS)

    preview = sub.add_parser("preview", help="render a 2x2 proof sheet of all modes")
    _add_common_visual_args(preview)
    preview.add_argument("--audio", required=True)
    preview.add_argument("--out", required=True, help="output PNG path")
    preview.add_argument("--fps", type=int, choices=(30, 60), default=30)
    preview.add_argument("--seed", type=int, default=11)
    preview.add_argument("--cell-width", type=int, default=960)
    preview.add_argument("--cell-height", type=int, default=540)

    return parser


def _add_common_visual_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--theme", choices=THEME_NAMES, default="gold")
    parser.add_argument("--crt", type=float, default=0.0, help="CRT post amount 0..1")
    parser.add_argument("--title", default="CHLADNI")
    parser.add_argument("--artist", default="")
    parser.add_argument("--lyrics", default="", help="optional LRC or SRT file")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo-audio":
            return _cmd_demo_audio(args)
        if args.command == "render":
            return _cmd_render(args)
        if args.command == "preview":
            return _cmd_preview(args)
        parser.error(f"unknown command {args.command}")
        return 2
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"chladni: {exc}", file=sys.stderr)
        return 1


def _cmd_demo_audio(args: argparse.Namespace) -> int:
    samples = generate_demo_audio(duration=args.duration, bpm=args.bpm, seed=args.seed)
    path = write_wav(args.out, samples)
    print(f"wrote {path} ({args.duration:.2f}s)")
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    crt = _clamp_crt(args.crt)
    if args.width and args.height:
        width, height = args.width, args.height
    else:
        width, height = aspect_size(args.aspect)
    lyrics = load_lyrics(args.lyrics) if args.lyrics else None
    analysis = analyze_audio(args.audio, fps=float(args.fps))
    max_frames = args.max_frames or None
    frames = render_frame_sequence(
        analysis,
        args.mode,
        theme=args.theme,
        width=width,
        height=height,
        crt=crt,
        title=args.title,
        artist=args.artist,
        lyrics=lyrics,
        seed=args.seed,
        max_frames=max_frames,
    )
    out = mux_video(
        _progress(frames, analysis.n_frames if max_frames is None else max_frames),
        args.audio,
        args.out,
        fps=float(args.fps),
        width=width,
        height=height,
    )
    print(f"wrote {out}")
    return 0


def _cmd_preview(args: argparse.Namespace) -> int:
    crt = _clamp_crt(args.crt)
    lyrics = load_lyrics(args.lyrics) if args.lyrics else None
    analysis = analyze_audio(args.audio, fps=float(args.fps))
    out = render_preview_sheet(
        analysis,
        args.out,
        theme=args.theme,
        title=args.title,
        artist=args.artist,
        lyrics=lyrics,
        crt=crt,
        cell_width=args.cell_width,
        cell_height=args.cell_height,
        seed=args.seed,
    )
    print(f"wrote {out}")
    return 0


def _clamp_crt(value: float) -> float:
    if value < 0.0 or value > 1.0:
        raise ValueError("--crt must be between 0 and 1")
    return float(value)


def _progress(frames, total: int):
    total = max(1, int(total))
    for i, frame in enumerate(frames, start=1):
        if i == 1 or i == total or i % 15 == 0:
            print(f"\rrendering {i}/{total}", end="", file=sys.stderr, flush=True)
        yield frame
    print(file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
