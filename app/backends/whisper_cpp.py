"""Optional backend: whisper.cpp CLI (Metal on macOS, plain CPU elsewhere)."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..audio import write_wav
from ..download import download_file
from ..types import Segment, Transcription
from .base import BackendError, TranscriptionBackend

log = logging.getLogger("stt.backend.whispercpp")

MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{name}.bin"


class WhisperCppBackend(TranscriptionBackend):
    name = "whispercpp"

    def __init__(self, settings, model_name: str):
        super().__init__(settings, model_name)
        self._binary: str | None = None
        self._model_path: Path | None = None

    def load(self) -> None:
        if self._binary:
            return
        binary = self.settings.whispercpp_bin
        found = shutil.which(binary) or (binary if Path(binary).is_file() else None)
        if not found:
            raise BackendError(
                f"whisper.cpp binary {binary!r} not found. Install it "
                "(brew install whisper-cpp) or set WHISPERCPP_BIN to the whisper-cli path."
            )
        self._binary = found
        self._model_path = self._ensure_model()
        log.info("whisper.cpp ready: %s with %s", found, self._model_path.name)

    def _ensure_model(self) -> Path:
        if self.settings.whispercpp_model:
            path = Path(self.settings.whispercpp_model).expanduser()
            if not path.exists():
                raise BackendError(f"WHISPERCPP_MODEL does not exist: {path}")
            return path
        name = self.model_name
        if name.startswith("ggml-") or name.endswith(".bin"):
            path = Path(self.settings.model_dir) / name
            if not path.exists():
                raise BackendError(f"model file not found: {path}")
            return path
        path = Path(self.settings.model_dir) / f"ggml-{name}.bin"
        if path.exists():
            return path
        if self.settings.offline:
            raise BackendError(f"model file missing at {path} and STT_OFFLINE=1")
        log.info("downloading ggml-%s.bin for whisper.cpp", name)
        try:
            return download_file(MODEL_URL.format(name=name), path, min_bytes=10_000_000)
        except Exception as exc:
            raise BackendError(f"could not download ggml-{name}.bin: {exc}") from exc

    def _transcribe(self, audio, *, language, word_timestamps, prompt) -> Transcription:
        with tempfile.TemporaryDirectory(prefix="stt-") as tmp:
            wav = Path(tmp) / "audio.wav"
            prefix = Path(tmp) / "out"
            write_wav(wav, audio)
            command = [
                self._binary, "-m", str(self._model_path), "-f", str(wav),
                "-oj", "-of", str(prefix), "-l", language or "auto",
                "-t", str(max(1, (os.cpu_count() or 2) // 2)),
            ]
            if prompt:
                command += ["--prompt", prompt]
            process = subprocess.run(command, capture_output=True, text=True, timeout=900)
            if process.returncode != 0:
                raise BackendError(
                    "whisper.cpp failed: " + (process.stderr.strip()[-500:] or "unknown error")
                )
            result_file = prefix.with_name(prefix.name + ".json")
            if not result_file.exists():
                raise BackendError("whisper.cpp produced no JSON output")
            data = json.loads(result_file.read_text())

        segments = []
        for item in data.get("transcription", []):
            offsets = item.get("offsets", {})
            segments.append(
                Segment(
                    id=len(segments),
                    start=float(offsets.get("from", 0)) / 1000.0,
                    end=float(offsets.get("to", 0)) / 1000.0,
                    text=str(item.get("text", "")).strip(),
                )
            )
        text = " ".join(s.text for s in segments if s.text).strip()
        return Transcription(
            text=text,
            segments=segments,
            language=language or "auto",
            duration=len(audio) / 16_000,
            backend=self.name,
        )
