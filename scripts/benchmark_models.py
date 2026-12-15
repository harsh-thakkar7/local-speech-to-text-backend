#!/usr/bin/env python3
"""Compare local models on real recordings: word error rate and speed.

Downloads four public clips with known transcripts into a cache folder, loads each
model with faster-whisper (int8, CPU) and prints WER plus realtime factor.

  python scripts/benchmark_models.py small distil-large-v3 large-v3-turbo

Models are cached under ./models (or STT_MODEL_DIR) and reused.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.audio import decode_audio  # noqa: E402
from app.config import Settings  # noqa: E402

CLIPS = {
    "jfk.wav": (
        "https://github.com/ggerganov/whisper.cpp/raw/master/samples/jfk.wav",
        "And so my fellow Americans ask not what your country can do for you ask what you can do for your country",
    ),
    "ljspeech.wav": (
        "https://github.com/coqui-ai/TTS/raw/dev/tests/data/ljspeech/wavs/LJ001-0001.wav",
        "Printing in the only sense with which we are at present concerned differs from most if not from all "
        "the arts and crafts represented in the exhibition",
    ),
}

LIBRISPEECH = "https://datasets-server.huggingface.co/rows?dataset=hf-internal-testing%2Flibrispeech_asr_dummy&config=clean&split=validation&offset=0&length=2"


def words(text: str) -> list[str]:
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.lower())
    return cleaned.split()


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = words(reference), words(hypothesis)
    table = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        table[i][0] = i
    for j in range(len(hyp) + 1):
        table[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    return table[len(ref)][len(hyp)] / max(1, len(ref))


def download(cache: Path) -> dict[str, tuple[Path, str]]:
    clips: dict[str, tuple[Path, str]] = {}
    for name, (url, reference) in CLIPS.items():
        path = cache / name
        if not path.exists():
            print(f"download {name}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "local-stt-bench/1.0"})
            path.write_bytes(urllib.request.urlopen(request, timeout=120).read())
        clips[name] = (path, reference)

    index = cache / "librispeech.json"
    try:
        if not index.exists():
            index.write_text(
                urllib.request.urlopen(LIBRISPEECH, timeout=60).read().decode(),
                encoding="utf-8",
            )
        for number, row in enumerate(json.loads(index.read_text())["rows"][:2]):
            entry = row["row"]
            audio = entry["audio"]
            source = audio[0]["src"] if isinstance(audio, list) else audio["src"]
            path = cache / f"libri{number}.flac"
            if not path.exists():
                path.write_bytes(urllib.request.urlopen(source, timeout=120).read())
            clips[path.name] = (path, entry["text"])
    except Exception as exc:  # the dummy dataset can change; keep the local clips
        print(f"skip LibriSpeech clips: {exc}", flush=True)
    return clips


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=["base", "small", "distil-large-v3"])
    parser.add_argument(
        "--cache", default=str(Path.home() / ".cache" / "stt-benchmark-clips")
    )
    parser.add_argument("--model-dir", default=str(Settings.from_env().model_dir))
    args = parser.parse_args()

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    clips = download(cache)
    print(f"{len(clips)} clips, models: {', '.join(args.models)}\n")

    from faster_whisper import WhisperModel

    for name in args.models:
        print(f"== {name}", flush=True)
        try:
            started = time.perf_counter()
            model = WhisperModel(
                name, device="cpu", compute_type="int8", download_root=args.model_dir
            )
            load_time = time.perf_counter() - started
        except Exception as exc:
            print(f"  skipped: {exc}\n")
            continue

        total_audio = 0.0
        total_time = 0.0
        clip_errors: list[float] = []
        for clip_name, (path, reference) in clips.items():
            audio = decode_audio(path.read_bytes())
            began = time.perf_counter()
            segments, _info = model.transcribe(audio, language="en", beam_size=1, vad_filter=False)
            text = " ".join(segment.text.strip() for segment in segments)
            elapsed = time.perf_counter() - began
            total_audio += audio.size / 16_000
            total_time += elapsed
            score = wer(reference, text)
            clip_errors.append(score)
            print(
                f"  {clip_name:12s} {audio.size / 16_000:6.1f}s  {elapsed:5.2f}s  "
                f"WER {score * 100:5.1f}%  {text[:70]}"
            )
        wer_all = sum(clip_errors) / len(clip_errors)
        print(
            f"  summary: mean WER {wer_all * 100:.1f}%, {total_audio / total_time:.1f}x realtime, "
            f"load {load_time:.1f}s\n"
        )
        del model  # free memory before the next model loads
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
