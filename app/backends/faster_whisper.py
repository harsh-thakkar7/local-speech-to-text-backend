"""Default backend: faster-whisper (CTranslate2). CPU int8, no torch, no API key."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..types import Segment, Transcription, Word
from .base import BackendError, TranscriptionBackend

log = logging.getLogger("stt.backend.faster_whisper")


def device_and_compute(settings) -> tuple[str, str]:
    device = (settings.device or "auto").lower()
    if device == "metal":
        log.warning(
            "faster-whisper has no Metal backend; using CPU int8. "
            "For Metal use STT_BACKEND=whispercpp with a Metal build of whisper.cpp."
        )
        return "cpu", "int8"
    if device not in {"auto", "cpu", "cuda"}:
        raise BackendError(
            f"unknown STT_DEVICE={settings.device!r}; use auto, cpu, cuda or metal"
        )
    return device, settings.compute_type


class FasterWhisperBackend(TranscriptionBackend):
    name = "faster-whisper"

    def __init__(self, settings, model_name: str):
        super().__init__(settings, model_name)
        self._model = None
        self._device_used = settings.device

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise BackendError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc

        device, compute_type = device_and_compute(self.settings)
        model_dir = Path(self.settings.model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        local_only = bool(self.settings.offline)
        log.info(
            "loading model %r (device=%s, compute=%s, cache=%s%s)",
            self.model_name, device, compute_type, model_dir,
            ", offline" if local_only else "",
        )
        if not local_only:
            log.info(
                "if not cached, this downloads the model now; files are kept in %s", model_dir
            )
        kwargs = {
            "device": device,
            "compute_type": compute_type,
            "download_root": str(model_dir),
        }
        try:
            try:
                self._model = WhisperModel(self.model_name, local_files_only=local_only, **kwargs)
            except TypeError:  # older faster-whisper has no local_files_only
                self._model = WhisperModel(self.model_name, **kwargs)
        except Exception as exc:
            raise BackendError(
                f"could not load model {self.model_name!r} with faster-whisper: {exc}"
            ) from exc
        self._device_used = device
        log.info("model %r ready", self.model_name)

    @property
    def device(self) -> str:
        return self._device_used

    def _transcribe(self, audio, *, language, word_timestamps, prompt) -> Transcription:
        segments_iter, info = self._model.transcribe(
            np.asarray(audio, dtype=np.float32),
            language=language or None,
            task="transcribe",
            beam_size=1,
            word_timestamps=word_timestamps,
            initial_prompt=prompt,
            vad_filter=False,
        )
        segments: list[Segment] = []
        for item in segments_iter:
            words = [
                Word(start=float(w.start), end=float(w.end), text=w.word)
                for w in (item.words or [])
            ] if word_timestamps else []
            segments.append(
                Segment(
                    id=len(segments),
                    start=float(item.start),
                    end=float(item.end),
                    text=item.text.strip(),
                    words=words,
                )
            )
        text = " ".join(s.text for s in segments if s.text).strip()
        return Transcription(
            text=text,
            segments=segments,
            language=getattr(info, "language", None) or language,
            duration=float(getattr(info, "duration", 0.0) or len(audio) / 16_000),
            backend=self.name,
        )
