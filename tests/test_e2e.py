"""Real model, real audio: transcribe a committed clip and look for a known word.

Default engine is faster-whisper `small` (measured best default: 4.10% WER
on the same 1,000 LibriSpeech clips). STT_E2E_MODEL can pick another engine,
for example STT_E2E_MODEL=canary. Canary 180M Flash stays available as an
optional backend; it scored 7.50%, and 10.16% with the round-2 fixes, so
it is not the default.
"""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.server import create_app

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FIXTURE = FIXTURES / "hello.wav"
REAL_FIXTURE = FIXTURES / "jfk.wav"


def _settings() -> Settings:
    choice = os.environ.get("STT_E2E_MODEL", "small").strip().lower()
    base = Settings.from_env()
    if choice in {"canary", "canary-180m-flash", "nvidia/canary-180m-flash", "flash"}:
        pytest.importorskip("onnx_asr")
        return base.with_overrides(backend="canary", model="nvidia/canary-180m-flash")
    pytest.importorskip("faster_whisper")
    return base.with_overrides(backend="faster-whisper", model=choice)


def transcribe_fixture(fixture: Path) -> dict:
    settings = _settings()
    client = TestClient(create_app(settings))
    with fixture.open("rb") as handle:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": (fixture.name, handle, "audio/wav")},
            data={"model": "whisper-1", "response_format": "json"},
        )
    if response.status_code == 503:
        pytest.skip(f"model not available here: {response.json()['error']['message']}")
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.skipif(not FIXTURE.exists(), reason="tests/fixtures/hello.wav is missing")
def test_transcribes_known_word():
    body = transcribe_fixture(FIXTURE)
    assert "hello" in body["text"].lower(), body["text"]
    assert body["segments"], body
    assert body["segments"][0]["end"] > body["segments"][0]["start"]
    assert body["language"], "language should be reported"


@pytest.mark.skipif(not REAL_FIXTURE.exists(), reason="tests/fixtures/jfk.wav is missing")
def test_real_recording_known_words():
    body = transcribe_fixture(REAL_FIXTURE)
    text = body["text"].lower()
    assert "ask not" in text, body["text"]
    assert "country" in text, body["text"]
    assert body["language"] == "en", body["language"]
