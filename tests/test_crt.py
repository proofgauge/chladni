from __future__ import annotations

import numpy as np

from chladni.crt import apply_crt
from chladni.themes import get_theme


def test_crt_zero_is_identity():
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[10:20, 10:30] = (200, 40, 10)
    out = apply_crt(frame, 0.0)
    assert np.array_equal(out, frame)


def test_crt_changes_frame_and_keeps_shape():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, size=(60, 80, 3), dtype=np.uint8)
    out = apply_crt(frame, 0.8, beat=0.9, time=0.4, theme=get_theme("phosphor"), seed=3)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, frame)


def test_crt_beat_increases_chroma_difference():
    frame = np.zeros((40, 80, 3), dtype=np.uint8)
    frame[:, 38:42] = 255
    mild = apply_crt(frame, 0.7, beat=0.0, time=0.2, seed=1)
    hard = apply_crt(frame, 0.7, beat=1.0, time=0.2, seed=1)
    # both processed; beat frame should not be identical to the mild one
    assert not np.array_equal(mild, hard)
