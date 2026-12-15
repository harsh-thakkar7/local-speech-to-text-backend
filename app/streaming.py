"""Near-real-time streaming: PyAV decoding, Silero VAD gating, partial + final events.

WebSocket protocol (/ws/transcribe?encoding=pcm|webm&language=en&model=base):

  client -> server : binary audio chunks (16-bit PCM mono, or a webm/ogg/mp4 stream)
                     {"type": "stop"}  end of audio
  server -> client : {"type": "status", "state": "loading"}
                     {"type": "ready", "sample_rate": 16000, ...}
                     {"type": "partial", "text": ..., "start": ..., "end": ...}
                     {"type": "final", "text": ..., "start": ..., "end": ..., "segments": [...]}
                     {"type": "error", "message": ...}
                     {"type": "done", "text": ...}
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from .audio import SAMPLE_RATE, pcm16_to_float32
from .backends import BackendError
from .vad import FRAME_SAMPLES, VADError

log = logging.getLogger("stt.streaming")

FRAME = FRAME_SAMPLES
PRE_ROLL_S = 0.3
MIN_SPEECH_S = 0.2
MIN_SILENCE_S = 0.55
MAX_UTTERANCE_S = 20.0
PAD_S = 0.2
PARTIAL_EVERY_S = 1.2


@dataclass
class Utterance:
    audio: np.ndarray
    start: float


class Segmenter:
    """Split a 16 kHz frame stream into utterances with Silero VAD."""

    def __init__(
        self,
        vad_stream,
        *,
        threshold: float = 0.5,
        neg_threshold: float = 0.35,
        pre_roll_s: float = PRE_ROLL_S,
        min_speech_s: float = MIN_SPEECH_S,
        min_silence_s: float = MIN_SILENCE_S,
        max_utterance_s: float = MAX_UTTERANCE_S,
        pad_s: float = PAD_S,
    ):
        self._vad = vad_stream
        self._threshold = threshold
        self._neg_threshold = neg_threshold
        self._pre_roll: deque[tuple[int, np.ndarray]] = deque(
            maxlen=max(1, int(pre_roll_s * SAMPLE_RATE / FRAME))
        )
        self._min_speech = int(min_speech_s * SAMPLE_RATE)
        self._min_silence = int(min_silence_s * SAMPLE_RATE)
        self._max_utterance = int(max_utterance_s * SAMPLE_RATE)
        self._pad = int(pad_s * SAMPLE_RATE)
        self._frames: list[np.ndarray] = []
        self._pos = 0
        self._start_sample = 0
        self._last_voiced = 0
        self._silence = 0
        self._voiced = 0

    @property
    def in_speech(self) -> bool:
        return bool(self._frames)

    def push(self, frame: np.ndarray) -> list[Utterance]:
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        start_sample = self._pos
        self._pos += frame.size
        probability = float(self._vad.probability(frame))

        if not self._frames:
            if probability >= self._threshold:
                self._frames = [f for _, f in self._pre_roll] + [frame]
                self._start_sample = (
                    self._pre_roll[0][0] if self._pre_roll else start_sample
                )
                self._pre_roll.clear()
                self._last_voiced = self._pos
                self._silence = 0
                self._voiced = frame.size
            else:
                self._pre_roll.append((start_sample, frame))
            return []

        self._frames.append(frame)
        if probability >= self._neg_threshold:
            self._last_voiced = self._pos
            self._silence = 0
            if probability >= self._threshold:
                self._voiced += frame.size
        else:
            self._silence += frame.size

        if self._silence >= self._min_silence or self._pos - self._start_sample >= self._max_utterance:
            closed = self._close()
            return [closed] if closed else []
        return []

    def flush(self) -> list[Utterance]:
        closed = self._close() if self._frames else None
        return [closed] if closed else []

    def current(self) -> tuple[np.ndarray, float] | None:
        if not self._frames:
            return None
        audio = np.concatenate(self._frames)
        keep = max(0, min(self._pos, self._last_voiced + self._pad) - self._start_sample)
        return audio[:keep], self._start_sample / SAMPLE_RATE

    def _close(self) -> Utterance | None:
        audio = np.concatenate(self._frames)
        keep = max(0, min(self._pos, self._last_voiced + self._pad) - self._start_sample)
        audio = audio[:keep]
        start = self._start_sample / SAMPLE_RATE
        voiced = self._voiced
        self._frames = []
        self._silence = 0
        self._voiced = 0
        self._start_sample = self._pos
        # Ignore clicks and short noises: count real voiced samples, not the pad.
        if voiced < self._min_speech:
            return None
        return Utterance(audio=audio, start=start)


class _BlockingReader(io.RawIOBase):
    """File-like object for PyAV: read() waits for the next chunk from the socket."""

    def __init__(self):
        super().__init__()
        self._condition = threading.Condition()
        self._chunks: deque[bytes] = deque()
        self._finished = False

    def readable(self) -> bool:
        return True

    def write(self, data: bytes) -> None:
        if not data:
            return
        with self._condition:
            self._chunks.append(data)
            self._condition.notify_all()

    def close_input(self) -> None:
        with self._condition:
            self._finished = True
            self._condition.notify_all()

    def read(self, size: int = -1) -> bytes:
        with self._condition:
            while not self._chunks and not self._finished:
                self._condition.wait(timeout=1.0)
            if not self._chunks:
                return b""
            chunk = self._chunks.popleft()
            if size is not None and size > 0 and len(chunk) > size:
                self._chunks.appendleft(chunk[size:])
                return chunk[:size]
            return chunk


class StreamDecoder:
    """Decode webm/ogg/mp4 bytes from a socket to 16 kHz mono float32 frames."""

    def __init__(self):
        self._reader = _BlockingReader()
        self._out: queue.Queue = queue.Queue()
        self.samples = 0
        self.error: str | None = None
        self._thread = threading.Thread(target=self._run, name="stt-decoder", daemon=True)
        self._thread.start()

    def feed(self, data: bytes) -> None:
        self._reader.write(data)

    def close_input(self) -> None:
        self._reader.close_input()

    def wait(self, timeout: float = 30.0) -> None:
        self._thread.join(timeout)

    async def audio(self):
        """Yield decoded audio chunks as they become available."""
        while True:
            item = await asyncio.to_thread(self._out.get)
            if item is None:
                return
            yield item

    def _run(self) -> None:
        try:
            import av

            with av.open(self._reader) as container:
                if not container.streams.audio:
                    raise ValueError("the stream has no audio track")
                stream = container.streams.audio[0]
                resampler = av.AudioResampler(
                    format="flt", layout="mono", rate=SAMPLE_RATE
                )
                for packet in container.demux(stream):
                    for frame in packet.decode():
                        for resampled in resampler.resample(frame):
                            self._emit(resampled)
                for resampled in resampler.resample(None):
                    self._emit(resampled)
        except Exception as exc:  # partial container, wrong codec, ...
            self.error = f"could not decode audio stream: {exc}"
            log.warning("%s", self.error)
        finally:
            self._out.put(None)

    def _emit(self, frame) -> None:
        audio = frame.to_ndarray().reshape(-1).astype(np.float32)
        if audio.size:
            self.samples += audio.size
            self._out.put(audio)


class StreamingSession:
    """Consume audio, run VAD, transcribe utterances, send partial and final events."""

    def __init__(self, *, websocket: WebSocket, backend, vad_stream, language: str | None):
        self._ws = websocket
        self._backend = backend
        self._segmenter = Segmenter(vad_stream)
        self._language = language
        self._queue: asyncio.Queue = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()
        self._texts: list[str] = []
        self._last_partial_size = 0
        self._last_partial_at = 0.0

    async def send(self, payload: dict) -> None:
        async with self._send_lock:
            try:
                await self._ws.send_json(payload)
            except Exception:
                pass

    async def start(self) -> None:
        self._worker = asyncio.create_task(self._run(), name="stt-session")

    async def feed(self, audio: np.ndarray) -> None:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size:
            self._queue.put_nowait(audio)

    async def finish(self) -> None:
        self._queue.put_nowait(None)
        if self._worker:
            try:
                await self._worker
            except Exception as exc:  # pragma: no cover - defensive
                log.exception("streaming worker failed")
                await self.send({"type": "error", "message": f"streaming failed: {exc}"})

    async def send_done(self) -> None:
        await self.send({"type": "done", "text": " ".join(self._texts).strip()})

    async def _run(self) -> None:
        leftover = np.zeros(0, dtype=np.float32)
        while True:
            item = await self._queue.get()
            if item is None:
                break
            leftover = np.concatenate([leftover, item])
            while leftover.size >= FRAME:
                frame, leftover = leftover[:FRAME], leftover[FRAME:]
                for utterance in self._segmenter.push(frame):
                    await self._transcribe_utterance(utterance)
                await self._maybe_partial()

        if leftover.size:
            padded = np.pad(leftover, (0, FRAME - leftover.size))
            for utterance in self._segmenter.push(padded):
                await self._transcribe_utterance(utterance)
        for utterance in self._segmenter.flush():
            await self._transcribe_utterance(utterance)

    async def _maybe_partial(self) -> None:
        if not self._segmenter.in_speech:
            return
        if time.monotonic() - self._last_partial_at < 0.8:
            return
        current = self._segmenter.current()
        if not current:
            return
        audio, start = current
        if audio.size < SAMPLE_RATE * 0.4:
            return
        if audio.size - self._last_partial_size < SAMPLE_RATE * PARTIAL_EVERY_S:
            return
        try:
            result = await asyncio.to_thread(
                self._backend.transcribe, audio, language=self._language
            )
        except BackendError as exc:
            await self.send({"type": "error", "message": str(exc)})
            return
        if not result.text:
            return
        self._last_partial_size = audio.size
        self._last_partial_at = time.monotonic()
        await self.send(
            {
                "type": "partial",
                "text": result.text,
                "start": round(start, 3),
                "end": round(start + audio.size / SAMPLE_RATE, 3),
                "language": result.language,
            }
        )

    async def _transcribe_utterance(self, utterance: Utterance) -> None:
        try:
            result = await asyncio.to_thread(
                self._backend.transcribe, utterance.audio, language=self._language
            )
        except BackendError as exc:
            await self.send({"type": "error", "message": str(exc)})
            return
        self._last_partial_size = 0
        self._last_partial_at = 0.0
        if not result.text:
            return
        offset = utterance.start
        segments = [
            {
                "start": round(offset + segment.start, 3),
                "end": round(offset + segment.end, 3),
                "text": segment.text,
            }
            for segment in result.segments
        ]
        self._texts.append(result.text)
        await self.send(
            {
                "type": "final",
                "text": result.text,
                "start": round(offset, 3),
                "end": round(offset + utterance.audio.size / SAMPLE_RATE, 3),
                "segments": segments,
                "language": result.language,
            }
        )


async def _pump(decoder: StreamDecoder, session: StreamingSession) -> None:
    async for audio in decoder.audio():
        await session.feed(audio)
    if decoder.samples == 0 and decoder.error:
        await session.send({"type": "error", "message": decoder.error})


async def handle_stream(
    websocket: WebSocket,
    *,
    settings,
    get_backend,
    vad_factory,
) -> None:
    """Run one /ws/transcribe connection from accept to close."""
    await websocket.accept()
    params = websocket.query_params
    encoding = (params.get("encoding") or "pcm").strip().lower()
    if encoding not in {"pcm", "webm"}:
        await websocket.send_json(
            {"type": "error", "message": f"unknown encoding {encoding!r}; use pcm or webm"}
        )
        await websocket.close(code=1003)
        return

    language = (params.get("language") or settings.language or "").strip()
    if language.lower() in {"", "auto", "detect"}:
        language = None
    try:
        sample_rate = int(params.get("sample_rate") or SAMPLE_RATE)
    except ValueError:
        sample_rate = SAMPLE_RATE
    model = params.get("model")

    await websocket.send_json(
        {"type": "status", "state": "loading", "model": model or settings.model}
    )
    try:
        backend = await asyncio.to_thread(get_backend, model)
        await asyncio.to_thread(backend.load)
        vad = await asyncio.to_thread(vad_factory)
    except (BackendError, VADError, RuntimeError) as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
        await websocket.close(code=1011)
        return

    session = StreamingSession(
        websocket=websocket,
        backend=backend,
        vad_stream=vad.new_stream(),
        language=language,
    )
    await session.start()
    await session.send(
        {
            "type": "ready",
            "backend": backend.name,
            "model": backend.model_name,
            "device": backend.device,
            "sample_rate": SAMPLE_RATE,
            "encoding": encoding,
            "language": language or "auto",
        }
    )

    decoder: StreamDecoder | None = None
    pump: asyncio.Task | None = None
    try:
        if encoding == "webm":
            decoder = StreamDecoder()
            pump = asyncio.create_task(_pump(decoder, session))
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            data = message.get("bytes")
            if data:
                if decoder is not None:
                    decoder.feed(data)
                else:
                    await session.feed(pcm16_to_float32(data, sample_rate))
                continue
            text = message.get("text")
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                continue
            kind = payload.get("type")
            if kind in {"stop", "eos", "end"}:
                break
            if kind == "ping":
                await session.send({"type": "pong"})
    except WebSocketDisconnect:
        log.info("client disconnected from stream")
    finally:
        if decoder is not None:
            decoder.close_input()
            if pump is not None:
                await pump

    await session.finish()
    await session.send_done()
    try:
        await websocket.close()
    except Exception:
        pass
