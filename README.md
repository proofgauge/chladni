# chladni

CPU-only, physics-driven, audio-reactive music video generator.

`chladni` decodes WAV / MP3 / FLAC / OGG with FFmpeg, extracts frame-accurate
RMS, FFT bands, spectral centroid, and onset/beat impulses, then renders one of
four visual modes into an H.264 MP4 with the original audio muxed in.

## Install

FFmpeg must be on `PATH`.

```bash
pip install -e .
```

## Quick start

```bash
chladni demo-audio --out demo.wav --duration 6
chladni render --audio demo.wav --mode chladni-plate --out out.mp4 --theme gold
chladni preview --audio demo.wav --out sheet.png --theme cyber
```

## Commands

### `chladni demo-audio`

Writes a procedural electronic demo track (kick, snare, hats, bass, lead, pad).

### `chladni render`

```bash
chladni render --audio <file> --mode <mode> --out <video.mp4> \
  [--theme gold|cyber|obsidian|phosphor] [--crt 0..1] \
  [--aspect 16:9|9:16|1:1] [--fps 30|60] \
  [--title "..."] [--artist "..."] [--lyrics track.lrc]
```

Modes:

| Mode | Description |
| --- | --- |
| `chladni-plate` | 2D Chladni standing-wave plate; sand settles on nodal lines |
| `waveform-terrain` | Perspective FFT terrain scrolling toward the camera |
| `kinetic-type` | Beat-synced title / lyric cards with particle dust |
| `crt-vhs` | Phosphor CRT scope with scanlines, chroma split, and tracking |

`--crt` applies the analog post-effect on top of any mode. Output is H.264 /
AAC MP4 (`yuv420p`, `+faststart`).

### `chladni preview`

Renders a 2×2 proof sheet of all four modes at the peak beat.

## Lyrics

`--lyrics` accepts LRC (`[mm:ss.xx] line`) or SRT. Without lyrics, kinetic-type
shows `--title` and `--artist`.

## License

MIT. Copyright (c) 2026 chladni contributors.
