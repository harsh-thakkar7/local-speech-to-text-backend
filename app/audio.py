"""Audio decoding helpers. All models get 16 kHz mono float32 arrays."""

from __future__ import annotations

import io
import wave

import numpy as np

SAMPLE_RATE = 16_000


class AudioError(ValueError):
    """Bad or empty audio from the caller. Shown to API clients as a 400."""


def decode_audio(data: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any container PyAV understands (wav, mp3, webm, ogg, mp4, flac)."""
    if not data:
        raise AudioError("empty audio: the file has no bytes")
    try:
        import av
    except ImportError as exc:  # pragma: no cover - av comes with faster-whisper
        raise AudioError("PyAV is not installed, so this file cannot be decoded") from exc

    try:
        with av.open(io.BytesIO(data)) as container:
            if not container.streams.audio:
                raise AudioError("the file has no audio stream")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
            frames = []
            for frame in container.decode(stream):
                frames.extend(resampler.resample(frame))
            frames.extend(resampler.resample(None))
    except AudioError:
        raise
    except Exception as exc:
        raise AudioError(f"could not decode audio: {exc}") from exc

    chunks = [f.to_ndarray().reshape(-1) for f in frames if f is not None]
    if not chunks:
        raise AudioError("no audio samples could be decoded")
    audio = np.concatenate(chunks).astype(np.float32)
    if audio.size == 0:
        raise AudioError("no audio samples could be decoded")
    return audio


def pcm16_to_float32(data: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Convert raw little-endian 16-bit PCM to float32, resampling to 16 kHz if needed."""
    usable = len(data) - (len(data) % 2)
    audio = np.frombuffer(data[:usable], dtype=np.int16).astype(np.float32) / 32768.0
    if sample_rate != SAMPLE_RATE and audio.size > 1:
        count = max(1, int(round(audio.size * SAMPLE_RATE / sample_rate)))
        audio = np.interp(
            np.linspace(0, audio.size - 1, count, dtype=np.float32),
            np.arange(audio.size, dtype=np.float32),
            audio,
        ).astype(np.float32)
    return audio


def write_wav(path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write float32 audio as a 16-bit mono WAV file (whisper.cpp needs a file)."""
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
