import time

import numpy as np
import pytest

from app.streaming import FRAME, Segmenter, StreamDecoder
from conftest import sine_pcm16, sine_wav


class ScriptedVAD:
    def __init__(self, probabilities):
        self._probabilities = list(probabilities)

    def probability(self, frame) -> float:
        return self._probabilities.pop(0) if self._probabilities else 0.0


def test_segmenter_closes_on_silence_and_trims_padding():
    vad = ScriptedVAD([0.0] * 3 + [0.9] * 10 + [0.0] * 20)
    segmenter = Segmenter(vad)
    utterances = []
    for _ in range(3 + 10 + 20):
        utterances += segmenter.push(np.zeros(FRAME, dtype=np.float32))

    assert len(utterances) == 1
    utterance = utterances[0]
    assert utterance.start == 0.0
    seconds = utterance.audio.size / 16_000
    assert 0.2 <= seconds <= 0.7  # speech plus 0.2 s pad, not the whole silence tail
    assert segmenter.flush() == []


def test_segmenter_flush_and_short_noise():
    vad = ScriptedVAD([0.9] * 2 + [0.0] * 10)
    segmenter = Segmenter(vad)
    events = []
    for _ in range(12):
        events += segmenter.push(np.zeros(FRAME, dtype=np.float32))
    assert events == []  # too short to count as speech
    assert segmenter.flush() == []

    vad = ScriptedVAD([0.9] * 20)
    segmenter = Segmenter(vad)
    for _ in range(20):
        assert segmenter.push(np.zeros(FRAME, dtype=np.float32)) == []
    flushed = segmenter.flush()
    assert len(flushed) == 1
    assert flushed[0].audio.size > 0


def test_websocket_partial_and_final(client):
    with client.websocket_connect("/ws/transcribe?encoding=pcm") as websocket:
        assert websocket.receive_json()["type"] == "status"
        ready = websocket.receive_json()
        assert ready["type"] == "ready"
        assert ready["sample_rate"] == 16_000
        websocket.send_bytes(sine_pcm16(1.6))
        websocket.send_json({"type": "stop"})

        events = []
        for _ in range(20):
            event = websocket.receive_json()
            events.append(event)
            if event["type"] in {"done", "error"}:
                break

    types = [event["type"] for event in events]
    assert "partial" in types
    assert "final" in types
    assert types[-1] == "done"
    final = next(event for event in events if event["type"] == "final")
    assert final["text"] == "hello world"
    assert final["segments"][0]["end"] > final["segments"][0]["start"]
    assert events[-1]["text"] == "hello world"


def test_websocket_rejects_unknown_encoding(client):
    with client.websocket_connect("/ws/transcribe?encoding=mp3") as websocket:
        event = websocket.receive_json()
    assert event["type"] == "error"
    assert "encoding" in event["message"]


def test_stream_decoder_reads_container_in_chunks():
    # The browser sends one partial container; PyAV must decode it while it grows.
    payload = sine_wav(1.0)
    decoder = StreamDecoder()
    for offset in range(0, len(payload), 4096):
        decoder.feed(payload[offset : offset + 4096])
        time.sleep(0.001)
    decoder.close_input()
    decoder.wait(timeout=30)
    assert decoder.error is None
    assert 0.8 <= decoder.samples / 16_000 <= 1.2
