"""Tiny client for the local speech-to-text server. Standard library only.

    from stt_client import STTClient

    client = STTClient("http://localhost:8000")
    print(client.transcribe_file("meeting.m4a", language="en")["text"])
    print(client.transcribe_file("meeting.m4a", response_format="srt"))
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path


class STTError(RuntimeError):
    """The server rejected the request or could not transcribe."""


class STTClient:
    def __init__(self, base_url: str = "http://localhost:8000", model: str = "whisper-1", timeout: float = 600):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def transcribe(
        self,
        audio: bytes,
        filename: str = "audio.wav",
        *,
        language: str | None = None,
        response_format: str = "json",
        timestamp_granularities: list[str] | None = None,
        prompt: str | None = None,
    ):
        """Return a dict for json/verbose_json, or a str for text/srt/vtt."""
        boundary = uuid.uuid4().hex
        fields = {
            "model": self.model,
            "response_format": response_format,
            "language": language or "",
            "prompt": prompt or "",
        }
        body = bytearray()
        for name, value in fields.items():
            if value:
                body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
        for granularity in timestamp_granularities or []:
            body += (
                f"--{boundary}\r\nContent-Disposition: form-data; "
                f"name=\"timestamp_granularities[]\"\r\n\r\n{granularity}\r\n"
            ).encode()
        body += (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        ).encode()
        body += audio + f"\r\n--{boundary}--\r\n".encode()

        request = urllib.request.Request(
            f"{self.base_url}/v1/audio/transcriptions",
            data=bytes(body),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                content_type = response.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            try:
                message = json.loads(detail)["error"]["message"]
            except Exception:
                message = detail
            raise STTError(f"{exc.code}: {message}") from exc
        return json.loads(raw) if "json" in content_type else raw.decode("utf-8")

    def transcribe_file(self, path: str | Path, **kwargs):
        path = Path(path)
        return self.transcribe(path.read_bytes(), filename=path.name, **kwargs)


def transcribe_file(path: str | Path, base_url: str = "http://localhost:8000", **kwargs):
    """One-liner: transcribe_file("clip.wav")["text"]."""
    return STTClient(base_url).transcribe_file(path, **kwargs)
