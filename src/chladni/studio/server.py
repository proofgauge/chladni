"""Stdlib HTTP studio: live PNG preview and the dark-mode SPA."""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from chladni.audio import analyze_samples
from chladni.params import RenderParams, merge_params
from chladni.render.pipeline import STUDIO_MODES, render_still
from chladni.synth import generate_demo_audio
from chladni.themes import THEME_NAMES

STUDIO_DIR = Path(__file__).resolve().parent
INDEX_PATH = STUDIO_DIR / "index.html"
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 360


class StudioState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        samples = generate_demo_audio(duration=4.0, seed=7)
        self.analysis = analyze_samples(samples, fps=30.0)
        self.peak = self.analysis.peak_beat_index()


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, host: str, port: int) -> None:
        super().__init__((host, port), StudioHandler)
        self.state = StudioState()


class StudioHandler(BaseHTTPRequestHandler):
    server: StudioServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self._send_html()
            return
        if path == "/api/meta":
            self._send_json(
                200,
                {
                    "modes": list(STUDIO_MODES),
                    "themes": list(THEME_NAMES),
                    "version": "2.1.0",
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/preview":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(payload, dict):
                raise ValueError("preview payload must be a JSON object")
            png = self._render_preview(payload)
        except (ValueError, json.JSONDecodeError, KeyError) as exc:
            self._send_json(400, {"error": str(exc)})
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(png)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(png)

    def _render_preview(self, payload: dict[str, Any]) -> bytes:
        mode = str(payload.get("mode", "chladni-plate")).strip().lower()
        if mode not in STUDIO_MODES:
            raise ValueError(f"unknown mode {mode!r}")
        params = merge_params(
            RenderParams(),
            {
                "theme": payload.get("theme", "gold"),
                "palette": payload.get("palette", ""),
                "bass_gain": payload.get("bass_gain", 1.0),
                "mid_gain": payload.get("mid_gain", 1.0),
                "high_gain": payload.get("high_gain", 1.0),
                "beat_sensitivity": payload.get("beat_sensitivity", 1.0),
                "particles": payload.get("particles", 1.0),
                "shake": payload.get("shake", 0.0),
                "bloom": payload.get("bloom", 1.0),
                "title": payload.get("title", "CHLADNI"),
                "artist": payload.get("artist", "STUDIO"),
            },
        )
        state = self.server.state
        with state.lock:
            frame_index = int(payload.get("frame", state.peak))
            frame = render_still(
                state.analysis,
                mode,
                frame_index,
                width=PREVIEW_WIDTH,
                height=PREVIEW_HEIGHT,
                title=params.title,
                artist=params.artist,
                seed=11,
                params=params,
                particle_count=900,
            )
        rgb = frame[..., :3] if frame.ndim == 3 and frame.shape[2] == 4 else frame
        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
        buf = BytesIO()
        image.save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    def _send_html(self) -> None:
        body = INDEX_PATH.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve_studio(
    host: str = "127.0.0.1",
    port: int = 8767,
    *,
    open_browser: bool = True,
) -> None:
    server = StudioServer(host, port)
    bound = server.server_address[1]
    url = f"http://{host}:{bound}/"
    print(f"chladni studio  {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstudio stopped")
    finally:
        server.server_close()


def start_studio_thread(
    host: str = "127.0.0.1", port: int = 0
) -> tuple[StudioServer, threading.Thread]:
    """Start the studio on a background thread. ``port=0`` binds an ephemeral port."""

    server = StudioServer(host, port)
    thread = threading.Thread(target=server.serve_forever, name="chladni-studio", daemon=True)
    thread.start()
    return server, thread
