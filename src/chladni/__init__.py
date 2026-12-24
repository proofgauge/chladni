"""chladni — CPU-only physics-driven audio-reactive music video generator."""

from chladni.audio import AudioAnalysis, FrameFeatures, analyze_audio, decode_audio
from chladni.synth import generate_demo_audio, write_wav

__all__ = [
    "AudioAnalysis",
    "FrameFeatures",
    "analyze_audio",
    "decode_audio",
    "generate_demo_audio",
    "write_wav",
]

__version__ = "2.1.0"
