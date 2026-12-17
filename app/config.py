"""Settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Names faster-whisper can download by itself.
WHISPER_SIZES = {
    "tiny", "tiny.en", "base", "base.en", "small", "small.en",
    "medium", "medium.en", "large-v1", "large-v2", "large-v3", "large-v3-turbo",
        "turbo", "distil-small.en", "distil-medium.en", "distil-large-v3",
}

# Names that mean the Canary 180M Flash model.
CANARY_NAMES = {
    "canary", "canary-180m-flash", "nvidia/canary-180m-flash",
    "istupakov/canary-180m-flash-onnx", "nvidia/canary-180m-flash-onnx", "flash",
}

def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    return default if not raw else raw.lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    backend: str = "faster-whisper"
    model: str = "small"
    device: str = "auto"
    compute_type: str = "int8"
    model_dir: Path = ROOT / "models"
    language: str | None = None
    max_upload_mb: int = 100
    offline: bool = False
    whispercpp_bin: str = "whisper-cli"
    whispercpp_model: str | None = None
    web_dir: Path = ROOT / "web"
    # Optional local formatter model (llama.cpp, no API key). Kept for comparison.
    formatter_url: str = ""
    formatter_model: str | None = None
    formatter_bin: str = "llama-server"
    formatter_autostart: bool = False
    formatter_timeout: float = 30.0
    # Simple API key for requests. Empty means no key is required.
    api_key: str = ""
    # Cleanup step. Default is S1-mini by Superwhisper (English only).
    cleanup_backend: str = "s1-mini"
    cleanup_url: str = "http://127.0.0.1:8080"
    cleanup_model_path: str | None = None
    cleanup_autostart: bool = False
    cleanup_timeout: float = 30.0

    @classmethod
    def from_env(cls) -> "Settings":
        language = _env("STT_LANGUAGE") or None
        return cls(
            backend=_env("STT_BACKEND", "faster-whisper").lower(),
            model=_env("STT_MODEL", "small"),
            device=_env("STT_DEVICE", "auto").lower(),
            compute_type=_env("STT_COMPUTE_TYPE", "int8"),
            model_dir=Path(_env("STT_MODEL_DIR") or ROOT / "models"),
            language=language,
            max_upload_mb=_env_int("STT_MAX_UPLOAD_MB", 100),
            offline=_env_bool("STT_OFFLINE", False),
            whispercpp_bin=_env("WHISPERCPP_BIN", "whisper-cli"),
            whispercpp_model=_env("WHISPERCPP_MODEL") or None,
            web_dir=Path(_env("STT_WEB_DIR") or ROOT / "web"),
            formatter_url=_env("STT_FORMATTER_URL", "http://127.0.0.1:8081"),
            formatter_model=_env("STT_FORMATTER_MODEL") or None,
            formatter_bin=_env("STT_FORMATTER_BIN", "llama-server"),
            formatter_autostart=_env_bool("STT_FORMATTER_AUTOSTART", False),
            formatter_timeout=_env_float("STT_FORMATTER_TIMEOUT", 30.0),
            api_key=_env("STT_API_KEY"),
            cleanup_backend=_env("STT_CLEANUP_BACKEND", "s1-mini").lower(),
            cleanup_url=_env("STT_CLEANUP_URL", "http://127.0.0.1:8080"),
            cleanup_model_path=_env("STT_CLEANUP_MODEL_PATH") or None,
            cleanup_autostart=_env_bool("STT_CLEANUP_AUTOSTART", False),
            cleanup_timeout=_env_float("STT_CLEANUP_TIMEOUT", 30.0),
        )

    def with_overrides(self, **kwargs) -> "Settings":
        return replace(self, **kwargs)

    def resolve_model(self, requested: str | None) -> str:
        """Pick the real local model for a request.

        Hosted API clients send names such as ``whisper-1``. Any name that is not a
        model we can load falls back to STT_MODEL, so a client only changes its base URL.
        """
        name = (requested or "").strip()
        if name in WHISPER_SIZES:
            return name
        if self.backend == "whispercpp" and (name.endswith(".bin") or name.startswith("ggml-")):
            return name
        return self.model

    def resolve_backend_model(self, requested: str | None) -> tuple[str, str]:
        """Route a per-request model name to (backend, model).

        Canary names always use the canary backend, Whisper sizes always use
        faster-whisper, and everything else uses the configured default. This
        lets one server serve both without restarts.
        """
        name = (requested or "").strip()
        lowered = name.lower()
        if lowered in CANARY_NAMES or "canary" in lowered:
            return "canary", name
        if name in WHISPER_SIZES:
            return "faster-whisper", name
        if name.endswith(".bin") or name.startswith("ggml-"):
            return "whispercpp", name
        return self.backend, self.model
