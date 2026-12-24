from __future__ import annotations

import json
from io import BytesIO
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from chladni.studio.server import start_studio_thread


def test_studio_serves_html_and_preview_png():
    server, thread = start_studio_thread(host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    try:
        with urlopen(base + "/", timeout=10) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "text/html" in resp.headers.get("Content-Type", "")
            assert "chladni studio" in html.lower()
            assert "Copy CLI Command" in html

        payload = json.dumps(
            {
                "mode": "chladni-plate",
                "theme": "gold",
                "bass_gain": 1.1,
                "bloom": 1.0,
                "frame": 8,
            }
        ).encode("utf-8")
        req = Request(
            base + "/api/preview",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=60) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/png"
            data = resp.read()
        image = Image.open(BytesIO(data))
        image.load()
        assert image.format == "PNG"
        assert image.size[0] >= 320
        assert image.size[1] >= 180
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_studio_rejects_unknown_mode():
    server, thread = start_studio_thread(host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    try:
        req = Request(
            f"http://{host}:{port}/api/preview",
            data=json.dumps({"mode": "not-a-mode"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urlopen(req, timeout=10)
            raise AssertionError("expected HTTP 400")
        except HTTPError as exc:
            assert exc.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
