"""Silero VAD (v5 ONNX) on onnxruntime: no torch, ~2 MB model, 32 ms frames."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .download import download_file

log = logging.getLogger("stt.vad")

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512  # what the v5 ONNX graph expects at 16 kHz
CONTEXT_SAMPLES = 64  # v5 wants the last 64 samples prepended to each frame
VAD_URL = "https://github.com/snakers4/silero-vad/raw/refs/tags/v5.0/files/silero_vad.onnx"
VAD_FILENAME = "silero_vad.onnx"


class VADError(RuntimeError):
    """VAD model is missing or unusable."""


def ensure_vad_model(model_dir: Path, *, offline: bool = False) -> Path:
    """Return the local silero_vad.onnx path, downloading it on first use."""
    path = Path(model_dir) / VAD_FILENAME
    if path.exists():
        return path
    if offline:
        raise VADError(f"VAD model missing at {path} and STT_OFFLINE=1")
    log.info("VAD model not cached; fetching silero VAD v5 into %s", path.parent)
    try:
        return download_file(VAD_URL, path, min_bytes=100_000)
    except Exception as exc:
        raise VADError(f"could not download the Silero VAD model: {exc}") from exc


class SileroVAD:
    """Loads the model once; each connection gets its own state stream."""

    def __init__(self, model_path: Path):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise VADError("onnxruntime is not installed (pip install onnxruntime)") from exc
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        try:
            self._session = ort.InferenceSession(
                str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise VADError(f"could not load {model_path}: {exc}") from exc
        names = {item.name for item in self._session.get_inputs()}
        if names != {"input", "state", "sr"}:
            raise VADError(
                f"{model_path} is not the Silero VAD v5 ONNX model (inputs: {sorted(names)})"
            )
        log.info("Silero VAD ready")

    def new_stream(self) -> "VADStream":
        return VADStream(self._session)


class VADStream:
    """Per-connection VAD state. Call probability() with 512-sample frames."""

    def __init__(self, session):
        self._session = session
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)

    def probability(self, frame: np.ndarray) -> float:
        audio = np.asarray(frame, dtype=np.float32).reshape(-1)
        if audio.size != FRAME_SAMPLES:
            audio = np.pad(audio, (0, max(0, FRAME_SAMPLES - audio.size)))[:FRAME_SAMPLES]
        inputs = {
            "input": np.concatenate([self._context, audio]).reshape(1, -1),
            "state": self._state,
            "sr": np.array([SAMPLE_RATE], dtype=np.int64),
        }
        output, self._state = self._session.run(None, inputs)
        self._context = audio[-CONTEXT_SAMPLES:]
        return float(output[0][0])
