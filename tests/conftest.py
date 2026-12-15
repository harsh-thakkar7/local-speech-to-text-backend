"""Shared test helpers: a fake backend, a fake VAD, and small generated audio."""

from __future__ import annotations

import io
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.server import create_app  # noqa: E402
from app.types import Segment, Transcription, Word  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def sine_wav(seconds: float = 1.0, sample_rate: int = 16_000, frequency: float = 220.0) -> bytes:
    """Return a small mono 16-bit WAV of a quiet sine tone."""
    time = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    samples = (0.2 * np.sin(2 * np.pi * frequency * time) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


def sine_pcm16(seconds: float = 1.0, sample_rate: int = 16_000) -> bytes:
    time = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    return (0.2 * np.sin(2 * np.pi * 220.0 * time) * 32767).astype(np.int16).tobytes()


class FakeBackend:
    """Stands in for a model backend so contract tests need no download."""

    name = "fake"
    device = "cpu"

    def __init__(self, model_name: str = "base"):
        self.model_name = model_name

    def load(self) -> None:
        pass

    def transcribe(self, audio, *, language=None, word_timestamps=False, prompt=None):
        words = [Word(0.0, 0.4, "hello"), Word(0.4, 1.2, "world")] if word_timestamps else []
        return Transcription(
            text="hello world",
            segments=[Segment(id=0, start=0.0, end=1.2, text="hello world", words=words)],
            language=language or "en",
            duration=len(audio) / 16_000,
            backend="fake",
        )


class AlwaysSpeechVAD:
    def new_stream(self):
        return AlwaysSpeechStream()


class AlwaysSpeechStream:
    def probability(self, frame) -> float:
        return 0.9


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(backend="faster-whisper", model="base", model_dir=tmp_path / "models", web_dir=ROOT / "web")


@pytest.fixture
def client(settings) -> TestClient:
    app = create_app(
        settings,
        backend_for_model=lambda model: FakeBackend(model or "base"),
        vad_factory=AlwaysSpeechVAD,
    )
    return TestClient(app)
