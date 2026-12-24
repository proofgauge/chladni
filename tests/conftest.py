from __future__ import annotations

from pathlib import Path

import pytest

from chladni.audio import analyze_samples
from chladni.synth import generate_demo_audio, write_wav


@pytest.fixture(scope="session")
def demo_samples():
    return generate_demo_audio(duration=2.0, seed=7)


@pytest.fixture(scope="session")
def demo_wav(tmp_path_factory, demo_samples) -> Path:
    path = tmp_path_factory.mktemp("audio") / "demo.wav"
    write_wav(path, demo_samples)
    return path


@pytest.fixture(scope="session")
def analysis(demo_samples):
    return analyze_samples(demo_samples, fps=30.0)
