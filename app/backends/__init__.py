"""Backend registry: one instance per (backend, model), created on first use."""

from __future__ import annotations

import logging

from .base import BackendError, TranscriptionBackend
from .canary import CANARY_MODEL, CanaryBackend
from .faster_whisper import FasterWhisperBackend
from .whisper_cpp import WhisperCppBackend

log = logging.getLogger("stt.backends")

BACKENDS: dict[str, type[TranscriptionBackend]] = {
    "faster-whisper": FasterWhisperBackend,
    "whispercpp": WhisperCppBackend,
    "canary": CanaryBackend,
}

__all__ = ["BACKENDS", "CANARY_MODEL", "BackendError", "BackendRegistry", "TranscriptionBackend"]


class BackendRegistry:
    """Lazily builds backends so a health check never downloads a model."""

    def __init__(self, settings):
        self.settings = settings
        self._backends: dict[tuple[str, str], TranscriptionBackend] = {}

    def get(self, model: str | None = None) -> TranscriptionBackend:
        backend_name, model_name = self.settings.resolve_backend_model(model)
        if (model or "").strip() and model_name != (model or "").strip():
            log.info("requested model %r is not local; using %r", model, model_name)
        key = (backend_name, model_name)
        backend = self._backends.get(key)
        if backend is None:
            backend_class = BACKENDS.get(backend_name)
            if backend_class is None:
                raise BackendError(
                    f"unknown STT_BACKEND={backend_name!r}; "
                    f"choose one of: {', '.join(sorted(BACKENDS))}"
                )
            log.info("creating backend %s for model %r", backend_name, model_name)
            backend = backend_class(self.settings, model_name)
            self._backends[key] = backend
        return backend
