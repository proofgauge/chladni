# chladni

![chladni audio-reactive demo](docs/demo.gif)

![chladni proof sheet](docs/proof-sheet.png)

CPU-only, physics-driven, audio-reactive music video generator. **v2.1.0 Studio UI**
adds a local web studio, three new visual modes, and the v2 director / lyric /
composite workflow.

`chladni` decodes WAV / MP3 / FLAC / OGG with FFmpeg, extracts frame-accurate
RMS, FFT bands, spectral centroid, and onset/beat impulses, then renders visual
modes into H.264 MP4 (or an alpha overlay) with the original audio muxed in.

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
chladni studio --host 127.0.0.1 --port 8767
```

## Studio UI

```bash
chladni studio [--host 127.0.0.1] [--port 8767] [--no-open]
```

Opens a dark-mode local SPA. Sliders and selectors cover mode (`auto`,
`chladni-plate`, `lissajous`, `radial-spectrum`, `synthwave-grid`,
`kinetic-type`), palette, bass/mid/high gain, beat sensitivity, particles,
shake, and bloom. The page posts to `/api/preview` for a live PNG frame and
keeps a one-click **Copy CLI Command** box in sync with the current controls.

## v2 workflow examples

Auto-director scene switching with crossfades at phrase boundaries and drops:

```bash
chladni render --audio demo.wav --mode auto --out auto.mp4 --theme gold --title "CHLADNI"
```

Timed lyrics on any visual mode (`.lrc` or `.srt`):

```bash
chladni render --audio track.wav --mode synthwave-grid --lyrics track.lrc \
  --out lyrics.mp4 --title "Night Plate" --artist "Ensemble"
```

Custom palette, gains, shake, and bloom:

```bash
chladni render --audio demo.wav --mode auto --out neon.mp4 \
  --palette "#12081c,#ff4fd8,#3cf0ff" \
  --bass-gain 1.25 --mid-gain 1.0 --high-gain 1.1 \
  --beat-sensitivity 1.2 --particles 1.3 --shake 0.45 --bloom 1.2
```

Cover art, logo watermark, and a reusable JSON/YAML config:

```bash
chladni render --audio demo.wav --mode auto --config show.yaml \
  --bg-image cover.png --bg-opacity 0.4 --logo mark.png --out show.mp4
```

Transparent overlay for Premiere / DaVinci / OBS:

```bash
chladni render --audio demo.wav --mode chladni-plate --transparent --out overlay.webm
chladni render --audio demo.wav --mode kinetic-type --transparent --out overlay_frames
```

## Commands

### `chladni demo-audio`

Writes a procedural electronic demo track (kick, snare, hats, bass, lead, pad).

### `chladni studio`

Serves the interactive MV studio on localhost. `--no-open` skips the browser.

### `chladni render`

```bash
chladni render --audio <file> --mode <mode> --out <video.mp4> \
  [--theme gold|cyber|obsidian|phosphor] [--palette "#bg,#primary,#accent"] \
  [--crt 0..1] [--aspect 16:9|9:16|1:1] [--fps 30|60] \
  [--title "..."] [--artist "..."] [--lyrics track.lrc] \
  [--bass-gain 1.0] [--mid-gain 1.0] [--high-gain 1.0] \
  [--beat-sensitivity 1.0] [--particles 1.0] [--shake 0.0] [--bloom 1.0] \
  [--bg-image cover.png] [--bg-opacity 0.45] [--logo mark.png] \
  [--config show.json] [--transparent]
```

Modes:

| Mode | Description |
| --- | --- |
| `auto` | Auto-director: switch and crossfade modes at phrases / drops |
| `chladni-plate` | 2D Chladni standing-wave plate; sand settles on nodal lines |
| `lissajous` | XY / parametric Lissajous scope with phosphor trails |
| `radial-spectrum` | Circular spectrum mandala with peak caps |
| `synthwave-grid` | Perspective synthwave grid, sun, and spectrum ridge |
| `kinetic-type` | Beat-synced title / lyric cards with particle dust |
| `waveform-terrain` | Perspective FFT terrain scrolling toward the camera |
| `crt-vhs` | Phosphor CRT scope with scanlines, chroma split, and tracking |

`--lyrics` draws beat-reactive synced lines on every mode. `--crt` applies the
analog post-effect on top of any mode. Default output is H.264 / AAC MP4
(`yuv420p`, `+faststart`). `--transparent` writes VP9 `yuva420p` WebM or a PNG
sequence directory.

### Reliable frame export

For encoded video, supply `--width` and `--height` together as positive
even integers or omit both. FFmpeg takes the rendered frames as video and
the first audio stream from the input. A failed encode leaves a previous
clip in place. Allow free space for the replacement in the output directory.

Use a new or empty directory for a transparent PNG sequence. A shorter
rerun in a populated directory could leave extra frames from an older cut,
so the exporter rejects that destination before rendering. The Python
frame API accepts uint8 arrays and normalized floating-point RGB or RGBA.
Check these paths with `python -m pytest tests/test_safe_mux.py` using
FFmpeg and FFprobe on PATH. The tests use flat frames and silence.

### Parameter reference

| Flag | Default | Meaning |
| --- | --- | --- |
| `--theme` | `gold` | Built-in palette |
| `--palette` | | Custom `#bg,#primary,#accent` |
| `--bass-gain` / `--mid-gain` / `--high-gain` | `1.0` | Band energy multipliers |
| `--beat-sensitivity` | `1.0` | Onset / beat impulse scale |
| `--particles` | `1.0` | Sand / dust density multiplier |
| `--shake` | `0.0` | Camera beat shake |
| `--bloom` | `1.0` | Post bloom multiplier |
| `--bg-image` | | Cover art composited under the visual |
| `--bg-opacity` | `0.45` | Background blend weight |
| `--logo` | | Beat-reactive corner watermark |
| `--config` | | JSON or flat YAML of the same keys |
| `--transparent` | off | Alpha WebM or PNG overlay export |

Config keys accept either `bass-gain` or `bass_gain`. CLI flags override the file.

### `chladni preview`

Renders a 2×2 proof sheet of the classic four modes at the peak beat.

## Lyrics

`--lyrics` accepts LRC (`[mm:ss.xx] line`) or SRT. Without lyrics, kinetic-type
shows `--title` and `--artist`.

## Verify PCM analysis without media assets

```bash
python -m pytest -q tests/test_pcm_boundaries.py
```

A mono buffer of 45,570 samples at 44,100 Hz spans exactly 31 frames at 30 fps. Adding one sample creates a partial 32nd frame. Silent input gives zero RMS, band energy and spectral flux. For direct analysis, pass a finite one-dimensional PCM buffer. The file decoder downmixes input to mono with FFmpeg.

```python
import numpy as np
from chladni.audio import analyze_samples

analysis = analyze_samples(np.zeros(45570, dtype=np.float32), 44100, 30)
assert len(analysis.frames) == 31
assert all(frame.energy == frame.rms == 0 for frame in analysis.frames)
```

Spectral flux compares consecutive log-magnitude transforms. Only one previous transform is retained. The tests compare the result with a separate batch FFT of deterministic noise and isolated impulses. The decoded PCM buffer, compact descriptors and frame objects still scale with track duration. RMS and band values are track-relative display controls, unsuitable for calibrated loudness measurements.

## License

MIT. Copyright (c) 2026 chladni contributors.
