"""The one interface every model backend implements.

To add a model, subclass TranscriptionBackend, implement load() and _transcribe(),
then register the class in app/backends/__init__.py. Backends receive 16 kHz mono
float32 audio and return app.types.Transcription, so the API, streaming and clients
need no changes.

Open-weight slots and what to expect (all run offline):

| Model        | Speed on CPU | Accuracy (English)      | Licence            | Notes |
|--------------|--------------|-------------------------|--------------------|-------|
| faster-whisper (default) | ~5-8x realtime, small/base | good to very good | MIT (code) + MIT (weights) | CTranslate2, int8, timestamps |
| whisper.cpp  | ~1-3x realtime | same weights as Whisper | MIT | Metal on macOS, good in Docker |
| NVIDIA Parakeet TDT | fast on GPU, slow on CPU | best English WER in class | CC-BY-4.0 | needs NeMo + GPU for real speed, no Metal |
| Moonshine     | very fast for its size | good for short clips | MIT | English only, no word timestamps |
| Vosk          | fast, streaming-first | lower than Whisper | Apache-2.0 | real streaming, many small models |

None of them need an API key. Keep downloads in settings.model_dir.
"""

from __future__ import annotations

import abc
import threading

import numpy as np

from ..types import Transcription


class BackendError(RuntimeError):
    """Backend cannot load or run. The message goes to the client."""


class TranscriptionBackend(abc.ABC):
    """Base class: load once, then transcribe 16 kHz mono float32 audio."""

    name = "base"

    def __init__(self, settings, model_name: str):
        self.settings = settings
        self.model_name = model_name
        self._lock = threading.Lock()
        self._loaded = False

    @property
    def device(self) -> str:
        return self.settings.device

    @abc.abstractmethod
    def load(self) -> None:
        """Load weights into memory. Must be safe to call more than once."""

    @abc.abstractmethod
    def _transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str | None,
        word_timestamps: bool,
        prompt: str | None,
    ) -> Transcription:
        """Run the model on one clip. Timestamps are relative to the clip."""

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str | None = None,
        word_timestamps: bool = False,
        prompt: str | None = None,
    ) -> Transcription:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            raise BackendError("empty audio")
        # One lock per model: CTranslate2 and whisper.cpp are not reentrant.
        with self._lock:
            try:
                self.load()
                return self._transcribe(
                    audio, language=language, word_timestamps=word_timestamps, prompt=prompt
                )
            except BackendError:
                raise
            except Exception as exc:
                raise BackendError(f"{self.name} failed on this audio: {exc}") from exc
