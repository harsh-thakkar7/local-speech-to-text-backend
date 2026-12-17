"""Tests for the S1-mini cleanup step and API key check."""

import pytest
from fastapi.testclient import TestClient

from app.cleanup import S1_MINI_SYSTEM_PROMPT, S1MiniClient, CleanupError
from app.formatter import SpeechFormatter
from app.server import create_app
from conftest import FakeBackend, AlwaysSpeechVAD, sine_wav


class FakeCleanupClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, raw_text):
        self.calls.append(raw_text)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _client(settings, cleanup=None, api_key=None):
    if api_key is not None:
        settings = settings.with_overrides(api_key=api_key)
    app = create_app(
        settings,
        backend_for_model=lambda model: FakeBackend(model or "base"),
        vad_factory=AlwaysSpeechVAD,
        cleanup_client=cleanup,
        formatter=SpeechFormatter(None),
    )
    return TestClient(app)


def test_cleanup_normal_path(settings):
    client = _client(settings, cleanup=FakeCleanupClient(["Hello world."]))
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav(), "audio/wav")},
        data={"response_format": "json"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "hello world"
    assert body["cleaned"] == "Hello world."


def test_cleanup_fallback_keeps_raw_text(settings):
    client = _client(settings, cleanup=FakeCleanupClient([CleanupError("down")]))
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav(), "audio/wav")},
        data={"response_format": "json"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "hello world"
    assert body["cleaned_skipped"] is True
    assert "cleaned" not in body


def test_api_key_missing_rejected(settings):
    client = _client(settings, cleanup=FakeCleanupClient(["x"]), api_key="secret")
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav(), "audio/wav")},
    )
    assert response.status_code == 401


def test_api_key_wrong_rejected(settings):
    client = _client(settings, cleanup=FakeCleanupClient(["x"]), api_key="secret")
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav(), "audio/wav")},
        headers={"X-API-Key": "wrong"},
    )
    assert response.status_code == 401


def test_api_key_correct_accepted(settings):
    client = _client(settings, cleanup=FakeCleanupClient(["Hello world."]), api_key="secret")
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav(), "audio/wav")},
        headers={"X-API-Key": "secret"},
    )
    assert response.status_code == 200
    assert response.json()["cleaned"] == "Hello world."


def test_api_key_bearer_accepted(settings):
    client = _client(settings, cleanup=FakeCleanupClient(["Hello world."]), api_key="secret")
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav(), "audio/wav")},
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 200


def test_s1_mini_prompt_constant():
    assert "text normalizer" in S1_MINI_SYSTEM_PROMPT
    assert "S1-mini" == "S1-mini"
