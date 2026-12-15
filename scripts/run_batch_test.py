"""Run Canary 180M Flash on 1,000 LibriSpeech clips and measure word error rate.

Usage:
  .venv/bin/python scripts/run_batch_test.py --limit 1000
  .venv/bin/python scripts/run_batch_test.py --limit 1000 --resume

Reads the cached openslr/librispeech_asr clean/test parquet (first N rows),
sends each clip through the canary backend (same path as the HTTP server),
and writes batch-test/results.json + batch-test/summary.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))


def _expand_number(tok: str) -> list[str]:
    if tok.isdigit():
        n = int(tok)
        if n < 20: return ["zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()[n]]
        if n < 100:
            tens = "twenty thirty forty fifty sixty seventy eighty ninety".split()[n//10-2]
            return [tens] + (["one two three four five six seven eight nine".split()[n%10-1]] if n % 10 else [])
        return [tok]  # 100+ left as-is; scoring stays conservative
    return [tok]

def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = text.replace("-", " ")
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    out: list[str] = []
    for tok in text.split():
        out.extend(_expand_number(tok))
    return out


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if r == h else 1)))
        prev = cur
    return prev[-1]


def load_clips(limit: int):
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--openslr--librispeech_asr/"
        "snapshots/*/clean/test/0000.parquet")))
    if not files:
        raise SystemExit("LibriSpeech test parquet not found in HF cache; "
                         "run the download first (openslr/librispeech_asr clean/test).")
    table = pq.read_table(files[0])
    print(f"dataset rows: {table.num_rows}", flush=True)
    # Columns: id, speaker_id, chapter_id, text, audio{bytes,path}
    rows = table.slice(0, limit).to_pylist()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--resume", action="store_true", help="skip ids already in results.json")
    ap.add_argument("--out-dir", default=str(ROOT / "batch-test"))
    ap.add_argument("--backend", default="canary", choices=["canary", "small"], help="canary or faster-whisper small (baseline)")
    args = ap.parse_args()

    from app.config import Settings
    settings = Settings.from_env()
    if args.backend == "small":
        from app.backends.faster_whisper import FasterWhisperBackend
        backend = FasterWhisperBackend(settings, "small")
        backend.load()
        print("faster-whisper small loaded", flush=True)
    else:
        from app.backends.canary import CanaryBackend
        backend = CanaryBackend(settings, "nvidia/canary-180m-flash")
        backend.load()
        print("canary loaded", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"

    done_ids: dict[str, dict] = {}
    if args.resume and results_path.exists():
        try:
            for r in json.loads(results_path.read_text()):
                done_ids[str(r["id"])] = r
        except Exception:
            done_ids = {}

    rows = load_clips(args.limit)
    print(f"clips to run: {len(rows)} (already done: {len(done_ids)})", flush=True)

    import numpy as np

    results: list[dict] = list(done_ids.values())
    total_ref_words = sum(r["ref_words"] for r in results)
    total_errors = sum(r["errors"] for r in results)
    failed = sum(1 for r in results if r.get("error"))
    start = time.perf_counter()

    for i, row in enumerate(rows):
        cid = str(row["id"])
        if cid in done_ids:
            continue
        ref = row["text"] or ""
        ref_words_list = words(ref)
        t0 = time.perf_counter()
        rec: dict = {
            "id": cid,
            "speaker_id": row.get("speaker_id"),
            "ref": ref,
            "hyp": "",
            "ref_words": len(ref_words_list),
            "errors": len(ref_words_list),
            "error": None,
            "seconds": 0.0,
            "audio_seconds": 0.0,
        }
        try:
            audio = row["audio"]
            arr = audio.get("array") if isinstance(audio, dict) else None
            if arr is None:
                # Parquet stores raw FLAC bytes; decode via PyAV (bundled dep).
                import io
                import av
                raw = audio["bytes"] if isinstance(audio, dict) else None
                if raw is None:
                    raise ValueError("audio has neither array nor bytes")
                container = av.open(io.BytesIO(raw))
                frames = []
                for frame in container.decode(audio=0):
                    frames.append(frame.to_ndarray().astype(np.float32).reshape(-1) / 32768.0)
                arr_nd = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
            else:
                arr_nd = np.asarray(arr, dtype=np.float32)
            rec["audio_seconds"] = round(len(arr_nd) / 16000, 3)
            result = backend.transcribe(arr_nd, language="en", word_timestamps=False)
            rec["hyp"] = result.text or ""
            rec["errors"] = edit_distance(ref_words_list, words(rec["hyp"]))
        except Exception as exc:  # keep going; count as failed
            rec["error"] = f"{type(exc).__name__}: {exc}"
            failed += 1
        rec["seconds"] = round(time.perf_counter() - t0, 3)
        results.append(rec)
        done_ids[cid] = rec
        total_ref_words += rec["ref_words"]
        total_errors += rec["errors"]
        if rec["error"] is None:
            pass
        else:
            # failed clips already counted; errors already added above
            pass
        if (i + 1) % 25 == 0 or i == 0:
            wer = (total_errors / total_ref_words * 100) if total_ref_words else 0.0
            print(f"[{i+1}/{len(rows)}] WER {wer:.2f}%  failed {sum(1 for r in results if r.get('error'))}  "
                  f"elapsed {time.perf_counter()-start:.0f}s", flush=True)
            results_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))

    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    failed = sum(1 for r in results if r.get("error"))
    total_ref_words = sum(r["ref_words"] for r in results)
    total_errors = sum(r["errors"] for r in results)
    ran = len(results)
    wer = (total_errors / total_ref_words) if total_ref_words else None
    audio_total = sum(r.get("audio_seconds", 0) for r in results)
    infer_total = sum(r.get("seconds", 0) for r in results)
    summary = {
        "model": "small" if args.backend == "small" else "nvidia/canary-180m-flash",
        "backend": "faster-whisper" if args.backend == "small" else "canary",
        "dataset": "openslr/librispeech_asr clean/test (first 1000 rows)",
        "clips_requested": args.limit,
        "clips_ran": ran,
        "clips_failed": failed,
        "reference_words": total_ref_words,
        "total_errors": total_errors,
        "word_error_rate": round(wer, 4) if wer is not None else None,
        "word_error_rate_percent": round(wer * 100, 2) if wer is not None else None,
        "audio_seconds": round(audio_total, 1),
        "inference_seconds": round(infer_total, 1),
        "realtime_factor": round(audio_total / infer_total, 2) if infer_total else None,
        "wall_seconds": round(time.perf_counter() - start, 1),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results_file": "batch-test/results.json",
    }
    summary["results_path"] = str(out_dir / "results.json")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
