"""Canary 180M Flash backend: NVIDIA's 182M AED model, run as ONNX on CPU.

Weights: nvidia/canary-180m-flash (CC-BY-4.0), exported to ONNX by
istupakov/canary-180m-flash-onnx and run with the onnx-asr package.
No torch, no NeMo, no API key. Files download on first use into
settings.model_dir and are never baked into the image.

Measured behaviour that shapes this code (onnxruntime, CPU):
- Fast on short pieces, but greedy decoding loops on long clips with
  pauses (same word/phrase repeated to the 1024-token cap). Shortening
  long internal pauses, splitting at <=6 s, capping generated tokens
  per chunk and stopping on a 3x token repeat fixes most loops.
- Trimming leading/trailing quiet hurts here: it makes loops worse on
  LibriSpeech. Do not trim the whole clip in _transcribe(). Empty
  chunks still get retries, now on the untrimmed chunk.
- No token timestamps (timestamps=None), so segments are the chunks and
  word timestamps, when asked for, are interpolated inside a segment.
- Languages: en, de, es, fr only. No language = English (the model default).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np

from ..types import Segment, Transcription, Word
from .base import BackendError, TranscriptionBackend

log = logging.getLogger("stt.backend.canary")

SAMPLE_RATE = 16_000
CANARY_MODEL = "nvidia/canary-180m-flash"
ONNX_REPO = "istupakov/canary-180m-flash-onnx"
CANARY_ALIASES = {
    "canary", "canary-180m-flash", CANARY_MODEL, ONNX_REPO,
    "nvidia/canary-180m-flash-onnx", "flash",
}
LANGUAGES = {"en", "de", "es", "fr"}
MAX_CHUNK_S = 6.0
MAX_TOKENS_PER_CHUNK = 160
LEAD_KEEP_S = 0.25

# Bounded accuracy round 2
VAD_SPLIT_MIN_S = 5.0
VAD_SPLIT_MAX_S = 20.0
VAD_SPLIT_LOOKBACK_S = 5.0
SILENCE_SPLIT_MIN_S = 0.5
NO_REPEAT_NGRAM = 3
REPETITION_PENALTY = 1.2
TOKENS_PER_SECOND = 12.0  # rough cap from audio length; see _max_len_for()
MAX_TOKENS_HARD = 480


def _max_len_for(audio: np.ndarray) -> int:
    """Token cap from audio length: 12 tokens/second, at least 40, at most 480."""
    seconds = len(audio) / SAMPLE_RATE if len(audio) else 0.0
    return int(min(MAX_TOKENS_HARD, max(40, int(round(seconds * TOKENS_PER_SECOND) + 20))))


def _rms_windows(audio: np.ndarray, window: int) -> np.ndarray:
    count = len(audio) // window
    if count == 0:
        return np.zeros(0, dtype=np.float32)
    frames = audio[: count * window].reshape(count, window)
    return np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)


def trim_lead_trail(audio: np.ndarray, *, keep_s: float = LEAD_KEEP_S) -> np.ndarray:
    """Cut long quiet at the start and end. At most keep_s of quiet stays.

    Speech is a sustained burst of loud 100 ms windows (3+ of 5). A short
    loud click at the start (common in old recordings) is not speech.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size < SAMPLE_RATE // 10:
        return audio
    window = SAMPLE_RATE // 10  # 100 ms
    rms = _rms_windows(audio, window)
    if rms.size == 0:
        return audio
    peak = float(rms.max())
    if peak <= 0:
        return audio
    threshold = max(0.08 * peak, 1e-4)
    loud = rms > threshold
    idx = np.flatnonzero(loud)
    if idx.size == 0:
        return audio
    first = int(idx[0])
    for i in idx:
        if loud[i : i + 5].sum() >= 3:
            first = int(i)
            break
    last = int(idx[-1])
    for i in idx[::-1]:
        if loud[max(0, i - 4) : i + 1].sum() >= 3:
            last = int(i)
            break
    keep = int(keep_s * SAMPLE_RATE)
    start = max(0, first * window - keep)
    end = min(audio.size, (last + 1) * window + keep)
    return audio[start:end]


def shorten_pauses(audio: np.ndarray, *, keep_s: float = 0.15) -> np.ndarray:
    """Shorten long internal quiet runs to keep_s. Ends are kept as-is."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    window = SAMPLE_RATE // 10
    n = len(audio) // window
    if n == 0:
        return audio
    frames = audio[: n * window].reshape(n, window)
    rms = _rms_windows(audio, window)
    peak = float(rms.max()) if rms.size else 0.0
    if peak <= 0:
        return audio
    loud = rms > max(0.08 * peak, 1e-4)
    keep = max(1, int(round(keep_s * 10)))
    out: list[np.ndarray] = []
    i = 0
    while i < n:
        if loud[i]:
            out.append(frames[i]); i += 1
        else:
            j = i
            while j < n and not loud[j]:
                j += 1
            if i > 0 and j < n:
                out.extend(frames[i : i + keep])
            else:
                out.extend(frames[i:j])
            i = j
    tail = audio[n * window:]
    if tail.size:
        out.append(tail)
    return np.concatenate(out) if out else audio


def _install_capped_decoding(asr) -> None:
    """Cap AED greedy decoding and stop 3x token repeats (onnx-asr loops)."""
    try:
        cls = type(asr.asr)
        if getattr(cls, "_stt_capped", False):
            return
        def capped(self, encoder_embeddings, encoder_mask, /, **kwargs):
            batch_size = encoder_embeddings.shape[0]
            batch_tokens = np.repeat(self._transcribe_input, batch_size, axis=0)
            max_len = int(kwargs.pop("max_len", MAX_TOKENS_PER_CHUNK))
            from onnx_asr.utils import LanguageNotSupportedError
            language = kwargs.get("language")
            if language:
                tok = self._tokens.get(f"<|{language}|>")
                if tok is None:
                    raise LanguageNotSupportedError(str(language))
                batch_tokens[:, 4] = tok
            target_language = kwargs.get("target_language") or language
            if target_language:
                tok = self._tokens.get(f"<|{target_language}|>")
                if tok is None:
                    raise LanguageNotSupportedError(str(target_language))
                batch_tokens[:, 5] = tok
            pnc = kwargs.get("pnc")
            if pnc is not None:
                if isinstance(pnc, bool):
                    pnc = "pnc" if pnc else "nopnc"
                batch_tokens[:, 6] = self._tokens[f"<|{pnc}|>"]
            prefix_len = batch_tokens.shape[1]
            shapes = {x.name: x.shape for x in self._decoder.get_inputs()}
            mems = np.empty((shapes["decoder_mems"][0], batch_size, 0, shapes["decoder_mems"][3]), dtype=np.float32)
            logprobs = np.zeros((batch_size, 0), dtype=np.float32)
            done = [False] * batch_size
            while batch_tokens.shape[1] < prefix_len + max_len:
                logits, mems = self._decode(batch_tokens, encoder_embeddings, encoder_mask, mems)
                step_logits = np.array(logits[:, -1], dtype=np.float64, copy=True)
                for b in range(batch_size):
                    if done[b]:
                        continue
                    gen = batch_tokens[b, prefix_len:].tolist()
                    if gen:
                        # Repetition penalty: tokens already used get a lower score.
                        for tok in set(gen):
                            if 0 <= tok < step_logits.shape[1]:
                                if step_logits[b, tok] > 0:
                                    step_logits[b, tok] /= REPETITION_PENALTY
                                else:
                                    step_logits[b, tok] *= REPETITION_PENALTY
                        # No-repeat 3-gram blocking: a token that would repeat
                        # a 3-gram already used is given a very low score.
                        if len(gen) >= NO_REPEAT_NGRAM - 1:
                            prefix = tuple(gen[-(NO_REPEAT_NGRAM - 1):])
                            seen_starts = range(0, len(gen) - NO_REPEAT_NGRAM + 1)
                            for s in seen_starts:
                                if tuple(gen[s:s + NO_REPEAT_NGRAM - 1]) == prefix:
                                    nxt_tok = gen[s + NO_REPEAT_NGRAM - 1]
                                    if 0 <= nxt_tok < step_logits.shape[1]:
                                        step_logits[b, nxt_tok] = -1e9
                nxt = np.argmax(step_logits, axis=-1)
                for b in range(batch_size):
                    if done[b]:
                        continue
                    gen = batch_tokens[b, prefix_len:].tolist()
                    if len(gen) >= 8:
                        for nn in (1, 2, 3):
                            if len(gen) >= 3 * nn and gen[-nn:] == gen[-2 * nn:-nn] == gen[-3 * nn:-2 * nn]:
                                done[b] = True
                    if int(nxt[b]) == self._eos_token_id:
                        done[b] = True
                if all(done):
                    break
                for b in range(batch_size):
                    if done[b]:
                        nxt[b] = self._eos_token_id
                batch_tokens = np.concatenate((batch_tokens, nxt[:, None]), axis=-1)
                logprobs = np.concatenate((logprobs, np.zeros((batch_size, 1), dtype=np.float32)), axis=-1)
            for tokens, lp in zip(batch_tokens[:, prefix_len:], logprobs, strict=True):
                yield ([i for i in tokens if not self._vocab[i].startswith("<|")], None, lp[tokens != self._eos_token_id], None)
        cls._decoding = capped
        cls._stt_capped = True
    except Exception as exc:  # never block loading on the guard
        log.info("could not install capped decoding: %s", exc)


def split_chunks(audio: np.ndarray, *, max_s: float = MAX_CHUNK_S) -> list[tuple[int, np.ndarray]]:
    """Split into <=max_s pieces, preferring a quiet moment near each cut."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    max_samples = int(max_s * SAMPLE_RATE)
    if audio.size <= max_samples:
        return [(0, audio)]
    window = SAMPLE_RATE // 10  # 100 ms scoring windows
    rms = _rms_windows(audio, window)
    chunks: list[tuple[int, np.ndarray]] = []
    start = 0
    while start < audio.size:
        remaining = audio.size - start
        if remaining <= max_samples:
            chunks.append((start, audio[start:]))
            break
        target = start + max_samples
        lo = max(start + SAMPLE_RATE, target - 2 * SAMPLE_RATE)
        hi = min(audio.size - SAMPLE_RATE // 2, target + 2 * SAMPLE_RATE)
        w_lo, w_hi = lo // window, max(lo // window + 1, hi // window)
        if w_hi > w_lo and rms.size >= w_hi:
            cut_window = w_lo + int(np.argmin(rms[w_lo:w_hi]))
            cut = int(cut_window * window)
        else:
            cut = target
        cut = max(start + SAMPLE_RATE // 2, min(cut, audio.size))
        chunks.append((start, audio[start:cut]))
        start = cut
    return chunks


def split_chunks_vad_aware(audio: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Split long audio at real silence, not every 6 seconds.

    Chunks are 5-20 seconds. A cut is only made inside a silence of at
    least 0.5 s. If no silence exists in the look-back window, the old
    quietest-window cut is used, and the cut is forced at 20 s if a
    single speech run is longer. Cuts never fall inside a loud window,
    so a word is not cut in half. Short clips stay whole.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    total_s = len(audio) / SAMPLE_RATE
    if total_s <= VAD_SPLIT_MAX_S:
        return [(0, audio)]
    window = SAMPLE_RATE // 10  # 100 ms windows
    rms = _rms_windows(audio, window)
    if rms.size == 0:
        return split_chunks(audio)
    peak = float(rms.max())
    if peak <= 0:
        return [(0, audio)]
    loud = rms > max(0.08 * peak, 1e-4)
    min_sil_windows = int(round(SILENCE_SPLIT_MIN_S * 10))
    min_chunk_w = int(round(VAD_SPLIT_MIN_S * 10))
    max_chunk_w = int(round(VAD_SPLIT_MAX_S * 10))
    lookback_w = int(round(VAD_SPLIT_LOOKBACK_S * 10))
    n_w = int(rms.size)
    chunks: list[tuple[int, np.ndarray]] = []
    start_w = 0
    while True:
        remaining_w = n_w - start_w
        if remaining_w <= max_chunk_w:
            chunks.append((start_w * window, audio[start_w * window:]))
            break
        # Last start of a silence run of >= 0.5 s before the 20 s limit
        # (look-back: allow a cut up to 5 s early), after the 5 s minimum.
        latest_w = start_w + max_chunk_w
        earliest_w = start_w + min_chunk_w
        scan_floor_w = max(earliest_w, latest_w - lookback_w)
        cut_w = None
        # Scan windows from latest to earliest in the look-back window;
        # accept the centre of the first long enough quiet run. Prefer
        # the latest such cut.
        w = latest_w
        while w >= scan_floor_w:
            if not loud[w] if w < n_w else False:
                # measure this quiet run
                a = w
                while a > 0 and not loud[a - 1]:
                    a -= 1
                b = w
                while b < n_w and not loud[b]:
                    b += 1
                if b - a >= min_sil_windows:
                    cut_w = a + (b - a) // 2
                    break
                w = a - 1
            else:
                w -= 1
        if cut_w is None:
            # No real silence: fall back to the quietest window near 20 s.
            lo_w = max(earliest_w, latest_w - lookback_w)
            hi_w = min(n_w, latest_w)
            if hi_w > lo_w:
                # Keep the cut out of a loud window when possible.
                cand = rms[lo_w:hi_w]
                order = np.argsort(cand)
                cut_w = lo_w + int(order[0])
                for idx in order:
                    cw = lo_w + int(idx)
                    if not loud[cw]:
                        cut_w = cw
                        break
            else:
                cut_w = latest_w
        cut_w = max(start_w + 1, min(cut_w, n_w))
        cut_sample = int(cut_w * window)
        chunks.append((start_w * window, audio[start_w * window:cut_sample]))
        start_w = cut_w
    return chunks


class CanaryBackend(TranscriptionBackend):
    name = "canary"

    def __init__(self, settings, model_name: str):
        super().__init__(settings, ONNX_REPO if model_name in CANARY_ALIASES else model_name)
        self._asr = None
        self._device_used = settings.device

    @property
    def model_display(self) -> str:
        return CANARY_MODEL

    @property
    def device(self) -> str:
        return self._device_used

    def load(self) -> None:
        if self._asr is not None:
            return
        try:
            import onnx_asr
        except ImportError as exc:
            raise BackendError(
                "onnx-asr is not installed. Run: pip install onnx-asr (or use the Docker image)"
            ) from exc

        model_dir = Path(self.settings.model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        # Keep the Hugging Face download cache inside our model dir.
        os.environ.setdefault("HF_HOME", str(model_dir / "hf"))
        if self.settings.offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

        device = (self.settings.device or "auto").lower()
        if device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device == "metal":
            providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        elif device in {"auto", "cpu"}:
            providers = ["CPUExecutionProvider"]
        else:
            raise BackendError(
                f"unknown STT_DEVICE={self.settings.device!r}; use auto, cpu, cuda or metal"
            )

        log.info(
            "loading %s via onnx-asr repo %s (providers=%s, cache=%s%s)",
            CANARY_MODEL, self.model_name, providers, model_dir,
            ", offline" if self.settings.offline else "",
        )
        started = time.perf_counter()
        try:
            self._asr = onnx_asr.load_model(self.model_name, providers=providers)
        except Exception as exc:
            hint = (
                "STT_OFFLINE=1 but the model is not cached; run once with network first"
                if self.settings.offline
                else "check the network and that huggingface.co is reachable"
            )
            raise BackendError(
                f"could not load Canary 180M Flash ({self.model_name}): {exc}; {hint}"
            ) from exc
        _install_capped_decoding(self._asr)
        self._device_used = device
        log.info("model %s ready in %.1fs", CANARY_MODEL, time.perf_counter() - started)

    def _recognize_once(self, audio: np.ndarray, language: str | None) -> str:
        # Token cap comes from the audio length (12 tokens/second), so a
        # long chunk can finish its sentence but cannot loop for ever.
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        kwargs: dict = {"max_len": _max_len_for(audio)}
        if language:
            kwargs["language"] = language
        text = self._asr.recognize(np.asarray(audio, dtype=np.float32), sample_rate=SAMPLE_RATE, **kwargs)
        return str(text or "").strip()

    def _recognize_chunk(self, audio: np.ndarray, language: str | None) -> str:
        """Recognize one chunk, with retries for the known empty-result cases."""
        trimmed = np.asarray(audio, dtype=np.float32).reshape(-1)
        text = self._recognize_once(trimmed, language)
        if text:
            return text
        # Retry 1: a little leading quiet sometimes wakes the decoder up.
        padded = np.concatenate([np.zeros(SAMPLE_RATE // 5, dtype=np.float32), trimmed])
        text = self._recognize_once(padded, language)
        if text:
            return text
        # Retry 2: the first seconds only (decoder can stall on some endings).
        if trimmed.size > 8 * SAMPLE_RATE:
            text = self._recognize_once(trimmed[: 8 * SAMPLE_RATE], language)
        return text

    def _segment(self, text: str, start_sample: int, size: int, word_timestamps: bool) -> Segment:
        start_s = start_sample / SAMPLE_RATE
        end_s = (start_sample + size) / SAMPLE_RATE
        words: list[Word] = []
        if word_timestamps:
            tokens = text.split()
            span = max(0.01, (end_s - start_s) / max(1, len(tokens)))
            words = [
                Word(start=start_s + i * span, end=start_s + (i + 1) * span, text=tok)
                for i, tok in enumerate(tokens)
            ]
        return Segment(id=0, start=start_s, end=end_s, text=text, words=words)

    def _transcribe(self, audio, *, language, word_timestamps, prompt) -> Transcription:
        lang = (language or "").strip().lower() or None
        if lang is not None and lang not in LANGUAGES:
            log.info("canary supports en/de/es/fr; language %r falls back to English", lang)
            lang = None
        audio = shorten_pauses(np.asarray(audio, dtype=np.float32).reshape(-1))
        if audio.size == 0:
            raise BackendError("empty audio")
        chunks = split_chunks_vad_aware(audio)
        segments: list[Segment] = []
        for start_sample, chunk in chunks:
            text = self._recognize_chunk(chunk, lang)
            if not text:
                # One rescue pass: re-split this chunk in half and retry each half.
                if chunk.size > 4 * SAMPLE_RATE:
                    half = chunk.size // 2
                    for off, piece in ((0, chunk[:half]), (half, chunk[half:])):
                        piece_text = self._recognize_chunk(piece, lang)
                        if piece_text:
                            segments.append(self._segment(piece_text, start_sample + off, piece.size, word_timestamps))
                    continue
                continue
            segments.append(self._segment(text, start_sample, chunk.size, word_timestamps))
        for idx, seg in enumerate(segments):
            seg.id = idx
        return Transcription(
            text=" ".join(s.text for s in segments).strip(),
            segments=segments,
            language=lang or "en",
            duration=len(audio) / SAMPLE_RATE,
            backend=self.name,
        )
