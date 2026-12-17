"""Tests for the two-step formatter: rules, JSON parsing, retry, fallback, API."""

import json

import pytest
from fastapi.testclient import TestClient

from app.formatter import (
    FormatterError,
    SpeechFormatter,
    format_rules,
    parse_formatted_json,
)
from app.server import create_app
from app.types import Segment, Transcription
from conftest import FakeBackend, AlwaysSpeechVAD, sine_wav


class FakeModelClient:
    """Returns scripted replies and records calls."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, raw_text, rules):
        self.calls.append(("complete", raw_text, rules))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def repair(self, raw_text, rules, bad_reply, error):
        self.calls.append(("repair", raw_text, rules, error))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class TextBackend(FakeBackend):
    def __init__(self, text):
        super().__init__("base")
        self.text = text

    def transcribe(self, audio, *, language=None, word_timestamps=False, prompt=None):
        return Transcription(
            text=self.text,
            segments=[Segment(id=0, start=0.0, end=1.0, text=self.text)],
            language=language or "en",
            duration=len(audio) / 16_000,
            backend="fake",
        )


# ------------------------------------------------------------------ rule step


def test_rules_example_number_list():
    result = format_rules("bring me groceries 1, 2, 3, 1")
    assert result == {
        "type": "list",
        "items": ["groceries 1", "groceries 2", "groceries 3", "groceries 1"],
        "text": "groceries 1, groceries 2, groceries 3, groceries 1",
    }


def test_rules_spoken_comma_and_numbers():
    result = format_rules("Bring me groceries one comma two comma three comma one.")
    assert result["type"] == "list"
    assert result["items"] == ["groceries 1", "groceries 2", "groceries 3", "groceries 1"]


def test_rules_word_list_items():
    result = format_rules("buy milk comma eggs comma bread")
    assert result["type"] == "list"
    assert result["items"] == ["milk", "eggs", "bread"]
    assert format_rules("buy milk, eggs, and bread")["items"] == ["milk", "eggs", "bread"]


def test_rules_fillers_and_punctuation():
    result = format_rules("um uh you know the meeting is at three thirty")
    assert result["type"] == "note"
    assert result["items"] == []
    assert result["text"] == "The meeting is at 3:30."


def test_rules_spoken_numbers_and_times():
    assert format_rules("set a timer for ten minutes")["text"] == "Set a timer for 10 minutes."
    assert format_rules("something at four")["text"] == "Something at 4."
    assert format_rules("room twelve is on floor 3")["text"] == "Room 12 is on floor 3."
    assert format_rules("transfer one hundred fifty dollars")["text"] == (
        "Transfer 150 dollars."
    )


def test_rules_question_and_command_types():
    assert format_rules("is the meeting at three thirty") == {
        "type": "note",
        "items": [],
        "text": "Is the meeting at 3:30?",
    }
    assert format_rules("what time is the meeting at three")["type"] == "note"
    assert format_rules("remind me to call mom at five")["text"] == (
        "Remind me to call mom at 5."
    )
    assert format_rules("remind me to call mom at five")["type"] == "command"


def test_rules_corrections():
    assert format_rules("call me at five no wait six")["text"] == "Call me at 6."
    result = format_rules("bring me groceries one comma two comma three no wait four")
    assert result["items"] == ["groceries 1", "groceries 2", "groceries 4"]


# ------------------------------------------------------------ JSON and retry


def test_parse_valid_json_and_code_fence():
    payload = {"type": "list", "items": ["a", "b"], "text": "a, b"}
    assert parse_formatted_json(json.dumps(payload)) == payload
    assert parse_formatted_json("```json\n" + json.dumps(payload) + "\n```") == payload


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[]",
        '{"type": "list", "items": ["a"]}',
        '{"type": "other", "items": [], "text": "x"}',
        '{"type": "list", "items": [], "text": "x"}',
        '{"type": "note", "items": "x", "text": "x"}',
        '{"type": "note", "items": [], "text": "x", "extra": 1}',
    ],
)
def test_parse_rejects_bad_shape(raw):
    with pytest.raises(FormatterError):
        parse_formatted_json(raw)


def test_model_invalid_json_retried_once_then_ok():
    good = {"type": "note", "items": [], "text": "The meeting is at 3:30."}
    model = FakeModelClient(["not json at all", json.dumps(good)])
    outcome = SpeechFormatter(model).format_text("the meeting is at three thirty")
    assert outcome.skipped is False
    assert outcome.formatted == good
    assert [call[0] for call in model.calls] == ["complete", "repair"]


def test_model_retry_exhausted_falls_back():
    model = FakeModelClient(['{"type": "wrong"}', "still not json"])
    outcome = SpeechFormatter(model).format_text("hello world")
    assert outcome.skipped is True
    assert outcome.formatted is None
    assert "JSON" in (outcome.error or "") or "type" in (outcome.error or "")
    assert [call[0] for call in model.calls] == ["complete", "repair"]


def test_model_unavailable_falls_back_without_retry():
    model = FakeModelClient([FormatterError("formatter model is not available: refused")])
    outcome = SpeechFormatter(model).format_text("hello world")
    assert outcome.skipped is True
    assert outcome.formatted is None
    assert len(model.calls) == 1


# ----------------------------------------------------------------- API paths


def _client_with_model(text, model, settings):
    def backend_for_model(_model):
        return TextBackend(text)

    app = create_app(
        settings,
        backend_for_model=backend_for_model,
        vad_factory=AlwaysSpeechVAD,
        formatter=SpeechFormatter(model),
    )
    return TestClient(app)


def test_api_full_request_with_fake_model(settings):
    text = "bring me groceries one comma two comma three comma one"
    good = {
        "type": "list",
        "items": ["groceries 1", "groceries 2", "groceries 3", "groceries 1"],
        "text": "groceries 1, groceries 2, groceries 3, groceries 1",
    }
    model = FakeModelClient([json.dumps(good)])
    client = _client_with_model(text, model, settings)
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav(), "audio/wav")},
        data={"response_format": "json"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == text  # raw STT text is kept
    assert body["formatted"] == good
    assert "formatted_skipped" not in body
    assert "not json" not in json.dumps(body)
    assert model.calls[0][1] == text


def test_api_fallback_keeps_plain_text(settings):
    text = "hello world"
    model = FakeModelClient([FormatterError("not running")])
    client = _client_with_model(text, model, settings)
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav(), "audio/wav")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "hello world"
    assert "formatted" not in body
    assert body["formatted_skipped"] is True


def test_api_plain_text_format_is_unchanged_with_formatter(settings):
    model = FakeModelClient(['{"type": "note", "items": [], "text": "Hello world."}'])
    client = _client_with_model("hello world", model, settings)
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav(), "audio/wav")},
        data={"response_format": "text"},
    )
    assert response.status_code == 200
    assert response.text == "hello world"
    assert model.calls == []


def test_api_verbose_json_has_formatted(settings):
    model = FakeModelClient(['{"type": "note", "items": [], "text": "Hello world."}'])
    client = _client_with_model("hello world", model, settings)
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav(), "audio/wav")},
        data={"response_format": "verbose_json"},
    )
    body = response.json()
    assert body["task"] == "transcribe"
    assert body["formatted"]["type"] == "note"
    assert body["text"] == "hello world"
