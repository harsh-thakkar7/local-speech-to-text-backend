#!/usr/bin/env python3
"""Check a running server against real-world speech recordings.

Clips are downloaded once into a cache directory (public domain / free licences,
see SAMPLES). The script then:

  1. transcribes each clip through POST /v1/audio/transcriptions and checks
     known words and the detected language,
  2. re-encodes one clip to mp3, ogg, m4a and webm and transcribes each,
  3. mixes in noise at 10 dB SNR and checks the words still come out,
  4. streams two clips through /ws/transcribe and checks partial/final events.

Usage:
  python scripts/check_real_audio.py --base-url http://localhost:8000
Exit code 0 = all checks passed, 1 = at least one failed.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import wave
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "clients" / "python"))

from app.audio import decode_audio  # noqa: E402
from stt_client import STTClient  # noqa: E402

# name -> (url, expected language, required words, source note, max seconds used)
SAMPLES = {
    "jfk.wav": (
        "https://github.com/ggerganov/whisper.cpp/raw/master/samples/jfk.wav",
        "en",
        ("ask not",),
        "JFK 1961 inaugural address, public domain",
        30,
    ),
    "ljspeech.wav": (
        "https://github.com/coqui-ai/TTS/raw/dev/tests/data/ljspeech/wavs/LJ001-0001.wav",
        "en",
        ("printing",),
        "LJSpeech single speaker, public domain",
        30,
    ),
    "interview.wav": (
        "https://github.com/snakers4/silero-vad/raw/master/tests/data/test.wav",
        "en",
        ("dublin",),
        "Silero VAD test recording, real interview audio",
        30,
    ),
    "digits.wav": (
        "https://github.com/alphacep/vosk-api/raw/master/python/example/test.wav",
        "en",
        (),
        "Vosk example recording, spoken digits",
        30,
    ),
    "german.ogg": (
        "https://upload.wikimedia.org/wikipedia/commons/6/6a/De-.fi-article.ogg",
        "de",
        (),
        "Spoken German Wikipedia (free licence), real German speech",
        30,
    ),
}

NOISY = ("jfk.wav", 10.0)  # clip, SNR in dB


def download(cache: Path, name: str) -> Path:
    path = cache / name
    if path.exists() and path.stat().st_size > 1000:
        return path
    print(f"download {name} …")
    request = urllib.request.Request(SAMPLES[name][0], headers={"User-Agent": "local-stt-check/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        path.write_bytes(response.read())
    return path


def transcribe(client: STTClient, data: bytes, name: str) -> tuple[dict, float]:
    started = time.perf_counter()
    result = client.transcribe(data, filename=name)
    assert isinstance(result, dict), result
    return result, time.perf_counter() - started


def wav_bytes(audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def encode(audio: np.ndarray, codec: str, container_format: str) -> bytes:
    import av

    buffer = io.BytesIO()
    with av.open(buffer, "w", format=container_format) as container:
        stream = container.add_stream(codec, rate=16_000, layout="mono")
        frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = 16_000
        frame.pts = 0
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buffer.getvalue()


def report(ok: bool, label: str, detail: str = "") -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{(' — ' + detail) if detail else ''}")
    return ok


def streamed(client_url: str, audio: np.ndarray, language: str) -> tuple[list[dict], float]:
    from websockets.sync.client import connect

    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
    chunk = 16_000 // 10 * 2  # 100 ms of 16-bit mono
    events: list[dict] = []
    started = time.perf_counter()
    with connect(f"{client_url.replace('http', 'ws')}/ws/transcribe?encoding=pcm&language={language}") as socket:
        while True:
            event = json.loads(socket.recv())
            events.append(event)
            if event["type"] in {"ready", "error"}:
                break
        for offset in range(0, len(pcm), chunk):
            socket.send(pcm[offset : offset + chunk])
        socket.send(json.dumps({"type": "stop"}))
        for _ in range(120):
            event = json.loads(socket.recv())
            events.append(event)
            if event["type"] in {"done", "error"}:
                break
    return events, time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "stt-real-audio"))
    args = parser.parse_args()

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    client = STTClient(args.base_url)
    health = urllib.request.urlopen(f"{args.base_url}/health", timeout=10).read().decode()
    print(f"server: {health}\n")

    results: list[bool] = []

    print("Real recordings (file endpoint, automatic language detection):")
    for name, (_url, language, keywords, note, max_seconds) in SAMPLES.items():
        path = download(cache, name)
        data = path.read_bytes()
        raw_audio = decode_audio(data)
        if raw_audio.size > max_seconds * 16_000:
            data = wav_bytes(raw_audio[: max_seconds * 16_000])
            send_name = name.rsplit(".", 1)[0] + ".wav"
        else:
            send_name = name
        result, elapsed = transcribe(client, data, send_name)
        seconds = result["duration"]
        speed = f"{seconds / elapsed:.1f}x" if elapsed else "?"
        print(f"\n{name} ({seconds:.1f}s audio, {elapsed:.2f}s, {speed} realtime) — {note}")
        print(f"  text: {result['text'][:170]}")
        results.append(report(result["language"] == language,
                              f"language {result['language']!r} (wanted {language!r})"))
        lowered = result["text"].lower()
        for keyword in keywords:
            results.append(report(keyword in lowered, f"contains {keyword!r}"))
        results.append(report(len(result["text"].strip()) > 5, "text is not empty"))
        results.append(report(bool(result["segments"]), "has timestamps"))
        first = result["segments"][0] if result["segments"] else {"start": -1, "end": -1}
        results.append(report(first["end"] > first["start"] >= 0, "segment times increase"))

    print("\nFormats (same 11 s recording, re-encoded):")
    jfk = decode_audio((cache / "jfk.wav").read_bytes())
    for label, codec, container_format in (
        ("mp3", "libmp3lame", "mp3"),
        ("ogg", "libvorbis", "ogg"),
        ("m4a", "aac", "mp4"),
        ("webm", "libopus", "webm"),
    ):
        try:
            data = encode(jfk, codec, container_format)
        except Exception as exc:
            print(f"  SKIP  {label} (no {codec} encoder in this PyAV build)")
            continue
        result, elapsed = transcribe(client, data, f"jfk.{label}")
        results.append(report("ask not" in result["text"].lower(),
                              f"{label} ({len(data) / 1024:.0f} KB, {elapsed:.2f}s)",
                              result["text"][:80]))

    print("\nNoisy recording (white noise added, 10 dB SNR):")
    name, snr_db = NOISY
    clean = decode_audio((cache / name).read_bytes())
    rms = float(np.sqrt(np.mean(clean**2))) or 1e-4
    rng = np.random.default_rng(7)
    noisy = np.clip(clean + rng.normal(0.0, rms / (10 ** (snr_db / 20)), clean.size), -1.0, 1.0)
    result, _elapsed = transcribe(client, wav_bytes(noisy), "noisy.wav")
    print(f"  text: {result['text'][:170]}")
    results.append(report("country" in result["text"].lower(), f"keyword held at {snr_db} dB SNR"))

    print("\nStreaming (WebSocket, PCM chunks of 100 ms):")
    for name, language in (("jfk.wav", "en"), ("german.ogg", "de")):
        audio = decode_audio((cache / name).read_bytes())
        events, elapsed = streamed(args.base_url, audio, language)
        print(f"\n{name}: {elapsed:.2f}s for {audio.size / 16_000:.1f}s audio")
        for event in events:
            if event["type"] == "final":
                print(f"  final [{event['start']:.2f}-{event['end']:.2f}]: {event['text'][:120]}")
            elif event["type"] == "partial":
                print(f"  partial: {event['text'][:80]}")
            elif event["type"] == "error":
                print(f"  error: {event['message']}")
        finals = [event for event in events if event["type"] == "final"]
        results.append(report(bool(finals), f"{name}: final segments"))
        results.append(report(any(event["type"] == "done" for event in events), f"{name}: done event"))
        if finals:
            results.append(report(all(event["end"] > event["start"] > 0 for event in finals),
                                  f"{name}: final timestamps"))
            if language == "en":
                joined = " ".join(event["text"] for event in finals).lower()
                results.append(report("ask not" in joined, f"{name}: text content"))

    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
