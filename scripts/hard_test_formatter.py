#!/usr/bin/env python3
"""Hard test the full pipeline (speech audio -> STT -> two-step formatter).

Each run builds 1,000 speech samples from real TTS audio with different voices and
styles, transcribes them with faster-whisper, formats the STT text with the rules
step plus the local Qwen2.5-3B-Instruct model (llama.cpp), and scores the result.

  run 1: Piper TTS, female voices (US/UK accents), mixed speeds
  run 2: Piper TTS, male voices (US/UK/non-native accents), mixed speeds + noise
  run 3: fresh unseen voices: Kokoro TTS engine + unseen Piper speakers, quiet + fast

Usage:
  python scripts/hard_test_formatter.py --run 1 --out-dir hard_test_results
  python scripts/hard_test_formatter.py --all --out-dir hard_test_results

Audio is real TTS speech (synthetic voices), not human recordings. Noise in run 2 is
synthetic background noise mixed into the speech. Text enters the formatter only via
the STT text stage.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import json
import random
import sys
import time
import wave
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.formatter import LlamaCppModelClient, SpeechFormatter  # noqa: E402

VOICES_DIR = ROOT / "models" / "voices"
KOKORO_DIR = ROOT / "models" / "kokoro"
TARGET_SR = 16_000

# ---------------------------------------------------------------- sample specs

NUMBER_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
    8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
    14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty",
}
TIMES = [
    "five", "three thirty", "seven forty five", "nine", "eleven fifteen", "six",
    "two", "four", "ten", "twelve fifteen", "eight", "one thirty",
]
LIST_NOUNS = [
    "groceries", "apples", "bananas", "bottles of water", "coffee", "batteries",
    "oranges", "chairs", "paper towels", "light bulbs", "tomatoes", "onions",
]
WORD_ITEMS = [
    "milk", "eggs", "bread", "butter", "cheese", "apples", "oranges", "bananas",
    "coffee", "tea", "rice", "pasta", "tomatoes", "onions", "carrots", "chicken",
    "fish", "soap", "toothpaste", "paper towels", "batteries", "light bulbs",
    "dog food", "cat food", "olive oil", "peanut butter", "cereal", "yogurt",
]
NAMES = ["Alex", "Jordan", "Sam", "Taylor", "Morgan", "Casey", "Riley", "Jamie"]
ACTIONS = [
    "call mom", "email the office", "pick up the package", "pay the rent",
    "water the plants", "take out the trash", "book a dentist appointment",
    "buy a birthday card", "finish the report", "walk the dog",
]
NOTES_PLAIN = [
    "the keys are on the kitchen table",
    "the dry cleaning is ready on Tuesday",
    "my passport is in the top drawer",
    "the wifi password is on the router",
    "the blue folder is on my desk",
    "the spare charger is in the car",
    "the landlord will visit on Monday morning",
    "the milk is in the back of the fridge",
    "the library books are due next week",
    "the umbrella is by the front door",
    "the paint is still wet in the hallway",
    "the red notebook belongs to my sister",
    "the pharmacy closes early on Sunday",
    "the train station is a ten minute walk away",
    "the coffee machine needs a new filter",
    "the plants need water every second day",
]
EVENTS = [
    "the meeting", "the dentist appointment", "the interview", "the phone call",
    "the delivery", "the lesson", "the train", "the bus", "the dinner",
    "the doctor appointment", "the team sync", "the flight",
]
FILLERS = ["um", "uh", "uh um", "you know", "um, uh, you know,"]


def _num_spoken(n: int, rng: random.Random) -> str:
    # Mix spelled numbers and digits so STT sees both.
    if rng.random() < 0.45:
        return str(n)
    return NUMBER_WORDS.get(n, str(n))


def make_samples(run: int, count: int = 1000, seed: int | None = None):
    """Build ``count`` (category, spoken_text, expected) samples for a run."""
    rng = random.Random(seed if seed is not None else 1000 + run)
    templates = []

    def numeric_list():
        noun = rng.choice(LIST_NOUNS)
        n = rng.randint(2, 4)
        nums = [rng.randint(1, 12) for _ in range(n)]
        if rng.random() < 0.25:
            # Repeats, like the required example "1, 2, 3, 1".
            nums[-1] = nums[0]
        verb = rng.choice(["bring me", "buy me", "get me", "order", "pick up"])
        if rng.random() < 0.75:
            spoken_nums = " comma ".join(_num_spoken(x, rng) for x in nums)
        else:
            spoken_nums = ", ".join(_num_spoken(x, rng) for x in nums)
        spoken = f"{verb} {noun} {spoken_nums}"
        items = [f"{noun} {x}" for x in nums]
        return "numeric_list", spoken, {"type": "list", "items": items}

    def word_list():
        k = rng.randint(3, 5)
        items = rng.sample(WORD_ITEMS, k)
        verb = rng.choice(["buy", "get me", "pick up", "order", "bring me"])
        if rng.random() < 0.75:
            spoken_items = " comma ".join(items)
        else:
            if rng.random() < 0.5:
                spoken_items = ", ".join(items[:-1]) + ", and " + items[-1]
            else:
                spoken_items = ", ".join(items[:-1]) + " and " + items[-1]
        spoken = f"{verb} {spoken_items}"
        return "word_list", spoken, {"type": "list", "items": items}

    def long_list():
        k = rng.randint(6, 8)
        items = rng.sample(WORD_ITEMS, k)
        verb = rng.choice(["buy", "get me", "order"])
        spoken = f"{verb} " + " comma ".join(items)
        return "long_list", spoken, {"type": "list", "items": items}

    def command():
        kind = rng.randint(1, 8)
        if kind == 1:
            spoken = f"remind me to {rng.choice(ACTIONS)} at {rng.choice(TIMES)}"
        elif kind == 2:
            spoken = f"set a timer for {_num_spoken(rng.randint(1, 20), rng)} minutes"
        elif kind == 3:
            spoken = f"text {rng.choice(NAMES)} that I will be late"
        elif kind == 4:
            spoken = f"call {rng.choice(NAMES)} at {rng.choice(TIMES)}"
        elif kind == 5:
            spoken = f"send an email to {rng.choice(NAMES)}"
        elif kind == 6:
            spoken = f"cancel my appointment at {rng.choice(TIMES)}"
        elif kind == 7:
            spoken = f"add {rng.choice(WORD_ITEMS)} to my shopping list"
        else:
            spoken = (
                f"transfer {_num_spoken(rng.randint(10, 20), rng)}"
                + ("00" if rng.random() < 0.5 else "0")
                + f" dollars to {rng.choice(NAMES)}"
            )
        return "command", spoken, {"type": "command", "items": []}

    def note_at():
        kind = rng.randint(1, 3)
        if kind == 1:
            spoken = f"{rng.choice(EVENTS)} is at {rng.choice(TIMES)}"
        elif kind == 2:
            spoken = f"{rng.choice(EVENTS)} at {rng.choice(TIMES)} in room {_num_spoken(rng.randint(1, 20), rng)}"
        else:
            spoken = f"the delivery is at {rng.choice(TIMES)} at the front desk"
        return "note_at", spoken, {"type": "note", "items": []}

    def note_plain():
        return "note_plain", rng.choice(NOTES_PLAIN), {"type": "note", "items": []}

    def filler():
        base_kind = rng.choice(["list", "command", "note"])
        filler_word = rng.choice(FILLERS)
        if base_kind == "list":
            items = rng.sample(WORD_ITEMS, rng.randint(2, 4))
            spoken = f"{filler_word} buy " + " comma ".join(items)
            return "filler", spoken, {"type": "list", "items": items}
        if base_kind == "command":
            spoken = f"{filler_word} remind me to {rng.choice(ACTIONS)} at {rng.choice(TIMES)}"
            return "filler", spoken, {"type": "command", "items": []}
        spoken = f"{filler_word} {rng.choice(NOTES_PLAIN)}"
        return "filler", spoken, {"type": "note", "items": []}

    def mixed_numbers():
        kind = rng.randint(1, 5)
        if kind == 1:
            spoken = f"room {NUMBER_WORDS[rng.randint(1, 12)]} is on floor {rng.randint(1, 5)}"
            return "mixed_numbers", spoken, {"type": "note", "items": []}
        if kind == 2:
            spoken = f"the package weighs {NUMBER_WORDS[rng.randint(1, 12)]} pounds"
            return "mixed_numbers", spoken, {"type": "note", "items": []}
        if kind == 3:
            spoken = f"add {NUMBER_WORDS[rng.randint(1, 9)]}00 dollars to the budget"
            return "mixed_numbers", spoken, {"type": "command", "items": []}
        if kind == 4:
            spoken = f"apartment {rng.randint(10, 99)} is on floor {NUMBER_WORDS[rng.randint(1, 9)]}"
            return "mixed_numbers", spoken, {"type": "note", "items": []}
        spoken = f"the code is {NUMBER_WORDS[rng.randint(1, 9)]} {NUMBER_WORDS[rng.randint(1, 9)]} {NUMBER_WORDS[rng.randint(1, 9)]}"
        return "mixed_numbers", spoken, {"type": "note", "items": []}

    def correction():
        kind = rng.randint(1, 4)
        if kind == 1:
            spoken = f"call me at {rng.choice(TIMES)} no wait {rng.choice(TIMES)}"
            return "correction", spoken, {"type": "command", "items": []}
        if kind == 2:
            spoken = f"{rng.choice(EVENTS)} is at {rng.choice(TIMES)}, sorry, {rng.choice(TIMES)}"
            return "correction", spoken, {"type": "note", "items": []}
        if kind == 3:
            n1, n2, n3 = rng.sample([1, 2, 3, 4, 5, 6, 7, 8, 9], 3)
            n4 = rng.choice([x for x in range(1, 10) if x != n3])
            spoken = (
                f"bring me groceries {NUMBER_WORDS[n1]} comma {NUMBER_WORDS[n2]}"
                f" comma {NUMBER_WORDS[n3]} no wait {NUMBER_WORDS[n4]}"
            )
            items = [f"groceries {n1}", f"groceries {n2}", f"groceries {n4}"]
            return "correction", spoken, {"type": "list", "items": items}
        items = rng.sample(WORD_ITEMS, 2)
        replacement = rng.choice([x for x in WORD_ITEMS if x not in items])
        spoken = f"buy {items[0]} comma {items[1]} no wait {replacement}"
        return "correction", spoken, {"type": "list", "items": [items[0], replacement]}

    def question():
        kind = rng.randint(1, 4)
        if kind == 1:
            spoken = f"is {rng.choice(EVENTS)} at {rng.choice(TIMES)}"
        elif kind == 2:
            spoken = f"what time is {rng.choice(EVENTS)} at {rng.choice(TIMES)}"
        elif kind == 3:
            spoken = f"where is the package at {rng.choice(TIMES)}"
        else:
            spoken = f"when is lunch at {rng.choice(TIMES)}"
        return "question", spoken, {"type": "note", "items": []}

    generators = [
        (numeric_list, 100),
        (word_list, 100),
        (long_list, 80),
        (command, 150),
        (note_at, 120),
        (note_plain, 120),
        (filler, 100),
        (mixed_numbers, 80),
        (correction, 80),
        (question, 70),
    ]
    for generator, n in generators:
        for _ in range(n):
            templates.append(generator())
    assert len(templates) == 1000
    rng.shuffle(templates)
    return templates[:count]


# ------------------------------------------------------------------ TTS helpers

class PiperEngine:
    def __init__(self):
        from piper import PiperVoice

        self._PiperVoice = PiperVoice
        self._cache = {}

    def voice(self, name: str):
        if name not in self._cache:
            self._cache[name] = self._PiperVoice.load(str(VOICES_DIR / f"{name}.onnx"))
        return self._cache[name]

    def synth(self, text: str, voice: str, *, speaker_id=None, length_scale=1.0, volume=1.0):
        from piper import SynthesisConfig

        v = self.voice(voice)
        config = SynthesisConfig(
            speaker_id=speaker_id,
            length_scale=length_scale,
            noise_scale=0.667,
            noise_w_scale=0.8,
            volume=volume,
        )
        chunks = list(v.synthesize(text, syn_config=config))
        if not chunks:
            return np.zeros(160, dtype=np.float32), 22050
        sr = chunks[0].sample_rate
        audio = np.concatenate([np.asarray(c.audio_float_array, dtype=np.float32) for c in chunks])
        return audio, sr


class KokoroEngine:
    def __init__(self):
        from kokoro_onnx import Kokoro

        self._kokoro = Kokoro(
            str(KOKORO_DIR / "kokoro-v1.0.onnx"),
            str(KOKORO_DIR / "voices-v1.0.bin"),
        )

    def synth(self, text: str, voice: str, *, speed=1.0, volume=1.0):
        samples, sr = self._kokoro.create(text, voice=voice, speed=speed, lang="en-gb" if voice.startswith(("bf_", "bm_")) else "en-us")
        audio = np.asarray(samples, dtype=np.float32) * volume
        return audio, sr


def resample(audio: np.ndarray, sr: int, target: int = TARGET_SR) -> np.ndarray:
    if sr == target or audio.size <= 1:
        return audio.astype(np.float32)
    n = max(1, int(round(audio.size * target / sr)))
    return np.interp(
        np.linspace(0, audio.size - 1, n, dtype=np.float32),
        np.arange(audio.size, dtype=np.float32),
        audio,
    ).astype(np.float32)


def add_noise(audio: np.ndarray, rng: random.Random, snr_db: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) + 1e-6
    noise_rms = rms / (10.0 ** (snr_db / 20.0))
    n = audio.size
    white = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, 1, n).astype(np.float32)
    # Low-pass part to make it sound like room/office noise, plus a faint hum.
    kernel = np.ones(64, dtype=np.float32) / 64.0
    room = np.convolve(white, kernel, mode="same")
    room = room / (np.sqrt(np.mean(room.astype(np.float64) ** 2)) + 1e-6)
    hum = np.sin(2 * np.pi * 60.0 * np.arange(n, dtype=np.float32) / TARGET_SR)
    hum = hum / (np.sqrt(np.mean(hum.astype(np.float64) ** 2)) + 1e-6)
    mix = 0.7 * room + 0.3 * hum
    mix = mix * noise_rms
    return np.clip(audio + mix.astype(np.float32), -1.0, 1.0)


VCTK_FEMALE = ["p231", "p236", "p239", "p250", "p259", "p261", "p263"]
VCTK_MALE = ["p264", "p270", "p271", "p273", "p274", "p276", "p277", "p281", "p283", "p286"]
VCTK_UNSEEN = ["p238", "p247", "p257", "p284", "p287", "p294", "p304", "p308", "p310", "p311"]
LIBRITTS_UNSEEN_IDS = ["3922", "8699", "4535", "6701", "3638", "922", "2531", "1638", "8848", "6544"]

RUN_VOICES = {
    1: [
        ("piper", "en_US-amy-medium", None),
        ("piper", "en_US-lessac-medium", None),
        ("piper", "en_US-hfc_female-medium", None),
        ("piper", "en_US-kristin-medium", None),
        ("piper", "en_GB-alba-medium", None),
        ("piper", "en_GB-jenny_dioco-medium", None),
        ("piper", "en_GB-cori-high", None),
        *[("piper", "en_GB-vctk-medium", sid) for sid in VCTK_FEMALE],
    ],
    2: [
        ("piper", "en_US-ryan-high", None),
        ("piper", "en_US-hfc_male-medium", None),
        ("piper", "en_US-joe-medium", None),
        ("piper", "en_US-bryce-medium", None),
        ("piper", "en_US-danny-low", None),
        ("piper", "en_GB-alan-medium", None),
        ("piper", "en_GB-northern_english_male-medium", None),
        ("piper", "en_US-l2arctic-medium", "PNV"),
        ("piper", "en_US-l2arctic-medium", "RRBI"),
        ("piper", "en_US-l2arctic-medium", "SVBI"),
        *[("piper", "en_GB-vctk-medium", sid) for sid in VCTK_MALE],
    ],
    3: [
        # Fresh engine (Kokoro) + unseen Piper speakers, none used in runs 1/2.
        ("kokoro", "af_heart", None),
        ("kokoro", "af_bella", None),
        ("kokoro", "af_nicole", None),
        ("kokoro", "af_sarah", None),
        ("kokoro", "af_aoede", None),
        ("kokoro", "am_michael", None),
        ("kokoro", "am_adam", None),
        ("kokoro", "am_onyx", None),
        ("kokoro", "bf_emma", None),
        ("kokoro", "bm_george", None),
        *[("piper", "en_GB-vctk-medium", sid) for sid in VCTK_UNSEEN],
        *[("piper", "en_US-libritts_r-medium", sid) for sid in LIBRITTS_UNSEEN_IDS],
    ],
}

VOICE_LABELS = {
    1: "Piper TTS female voices (US + UK accents), length_scale 0.80-1.35",
    2: "Piper TTS male voices (US + UK + non-native accents), length_scale 0.85-1.25, synthetic background noise SNR 12-20 dB",
    3: "Fresh voices: Kokoro TTS engine (30%) + unseen Piper speakers (70%), quiet (volume 0.35-0.6) and fast (length_scale 0.72-0.90 / Kokoro speed 1.25-1.50)",
}


def synthesize_sample(run: int, spoken: str, index: int, engines: dict):
    rng = random.Random(5000 * run + index)
    voices = RUN_VOICES[run]
    if run == 3 and index % 10 < 3:
        kokoro_voices = [v for v in voices if v[0] == "kokoro"]
        engine_kind, name, sid = rng.choice(kokoro_voices)
        speed = rng.uniform(1.25, 1.50)
        volume = rng.uniform(0.38, 0.58)
        if "kokoro" not in engines:
            engines["kokoro"] = KokoroEngine()
        audio, sr = engines["kokoro"].synth(spoken, name, speed=speed, volume=volume)
        voice_id = f"kokoro:{name}"
        meta = {"voice": voice_id, "speed": round(speed, 2), "volume": round(volume, 2)}
    else:
        pick_pool = voices
        if run == 3:
            pick_pool = [v for v in voices if v[0] == "piper"]
        engine_kind, name, sid = rng.choice(pick_pool)
        if run == 1:
            length_scale = rng.uniform(0.80, 1.35)
            volume = 1.0
        elif run == 2:
            length_scale = rng.uniform(0.85, 1.25)
            volume = 1.0
        else:
            length_scale = rng.uniform(0.72, 0.90)
            volume = rng.uniform(0.35, 0.58)
        if "piper" not in engines:
            engines["piper"] = PiperEngine()
        speaker_id = None
        if sid is not None:
            v = engines["piper"].voice(name)
            speaker_id = v.config.speaker_id_map[sid]
        audio, sr = engines["piper"].synth(
            spoken, name, speaker_id=speaker_id, length_scale=length_scale, volume=volume
        )
        voice_id = f"{name}:{sid}" if sid else name
        meta = {"voice": voice_id, "length_scale": round(length_scale, 2), "volume": round(volume, 2)}
    audio = resample(audio, sr, TARGET_SR)
    if run == 2:
        snr = rng.uniform(12.0, 20.0)
        audio = add_noise(audio, rng, snr)
        meta["snr_db"] = round(snr, 1)
    # Small silence padding makes short clips decode cleanly.
    audio = np.concatenate([np.zeros(1600, dtype=np.float32), audio, np.zeros(1600, dtype=np.float32)])
    return audio.astype(np.float32), meta


# --------------------------------------------------------------------- scoring

def _items_match(expected: list[str], actual: list[str]) -> tuple[bool, bool]:
    """(items exact as multiset, order correct as sequence)."""
    exact = Counter(actual) == Counter(expected)
    order = actual == expected
    return exact, order


def build_result(run, count, records_all, total_tts, total_stt, total_fmt, total_stt_errors, stt_model, workers, formatter_url):
    from app.formatter import FormatOutcome

    samples = make_samples(run, count)
    scores = {"json_valid": 0, "type_correct": 0, "items_exact": 0, "order_correct": 0, "raw_text_kept": 0}
    fallback_count = 0
    format_latencies = []
    category_stats = {}
    failures = []
    failure_types = Counter()

    for idx, rec in enumerate(records_all):
        category = rec["category"]
        spoken = rec["spoken"]
        expected = rec["expected"]
        meta = rec["meta"]
        raw = rec["stt_text"]
        od = rec["outcome"]
        outcome = FormatOutcome(
            raw_text=od["raw_text"], formatted=od["formatted"], skipped=od["skipped"],
            error=od["error"], elapsed_ms=od["elapsed_ms"],
        )
        formatted = outcome.formatted
        json_valid = formatted is not None
        type_ok = bool(json_valid and formatted.get("type") == expected["type"])
        if json_valid:
            exact, order_ok = _items_match(expected["items"], formatted.get("items", []))
        else:
            exact, order_ok = False, False
        raw_kept = outcome.raw_text == raw
        if outcome.skipped:
            fallback_count += 1
        format_latencies.append(outcome.elapsed_ms / 1000.0)

        scores["json_valid"] += int(json_valid)
        scores["type_correct"] += int(type_ok)
        scores["items_exact"] += int(exact)
        scores["order_correct"] += int(order_ok)
        scores["raw_text_kept"] += int(raw_kept)

        cat = category_stats.setdefault(
            category,
            {"samples": 0, "json_valid": 0, "type_correct": 0, "items_exact": 0, "order_correct": 0, "fallback": 0},
        )
        cat["samples"] += 1
        cat["json_valid"] += int(json_valid)
        cat["type_correct"] += int(type_ok)
        cat["items_exact"] += int(exact)
        cat["order_correct"] += int(order_ok)
        cat["fallback"] += int(outcome.skipped)

        if not (json_valid and type_ok and exact and order_ok and raw_kept):
            problems = []
            if not json_valid:
                problems.append("json_invalid/fallback")
                failure_types["fallback"] += 1
            else:
                if not type_ok:
                    problems.append("type")
                    failure_types["type"] += 1
                if not exact:
                    problems.append("items")
                    failure_types["items"] += 1
                if not order_ok and exact:
                    problems.append("order")
                    failure_types["order"] += 1
            if not raw_kept:
                problems.append("raw")
            failures.append(
                {
                    "index": idx,
                    "category": category,
                    "problems": problems,
                    "expected": expected,
                    "spoken": spoken,
                    "stt_text": raw,
                    "formatted": formatted,
                    "error": outcome.error,
                    "voice": meta.get("voice") if isinstance(meta, dict) else None,
                    "audio_meta": meta,
                }
            )

    def failure_priority(item):
        if "json_invalid/fallback" in item["problems"]:
            return 0
        if "type" in item["problems"]:
            return 1
        return 2

    worst = sorted(failures, key=failure_priority)[:25]
    result = {
        "run": run,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "audio_kind": VOICE_LABELS[run],
        "audio_source": "synthetic TTS speech audio (Piper/Kokoro neural voices); run 2 adds synthetic background noise",
        "samples": count,
        "stt": {"engine": "faster-whisper", "model": stt_model, "device": "cpu", "compute_type": "int8", "stt_errors": total_stt_errors},
        "formatter": {
            "rules": "app.formatter.format_rules",
            "model": "Qwen2.5-3B-Instruct Q4_K_M (llama.cpp, local, no API key)",
            "workers": workers,
        },
        "voices_configured": [f"{kind}:{name}" + (f":{sid}" if sid else "") for kind, name, sid in RUN_VOICES[run]],
        "scores_out_of": count,
        "scores": {key: value for key, value in scores.items()},
        "fallback_count": fallback_count,
        "avg_format_time_s": round(float(np.mean(format_latencies)), 3),
        "p50_format_time_s": round(float(np.median(format_latencies)), 3),
        "p95_format_time_s": round(float(np.percentile(format_latencies, 95)), 3),
        "formatter_wall_s": round(total_fmt, 1),
        "formatter_effective_s_per_sample": round(total_fmt / count, 3),
        "tts_wall_s": round(total_tts, 1),
        "stt_wall_s": round(total_stt, 1),
        "category_scores": category_stats,
        "failure_type_counts": dict(failure_types),
        "all_failures_count": len(failures),
        "worst_failures": worst,
    }
    return result


def restart_llama_server(url: str) -> None:
    """Kill and restart the local llama-server so each chunk starts fresh."""
    import time

    # Kill any existing server.
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            exe = os.readlink(f"/proc/{entry}/exe")
        except Exception:
            continue
        if exe.endswith("llama-server"):
            try:
                os.kill(int(entry), 15)
            except Exception:
                pass
    time.sleep(8)
    bin_path = ROOT / "models" / "llama.cpp" / "llama-b13385" / "llama-server"
    model_path = ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"
    draft_path = ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(bin_path.parent) + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
    cmd = [
        str(bin_path), "-m", str(model_path), "-md", str(draft_path), "--spec-draft-n-max", "2",
        "--host", "127.0.0.1", "--port", "8081", "-c", "8192", "-t", "4", "-np", "4",
        "-b", "2048", "-ub", "512", "--cache-reuse", "256", "--no-webui",
    ]
    logf = open(ROOT / "models" / "llama_server.log", "ab")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=logf, env=env)
    for _ in range(60):
        time.sleep(2)
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early: {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            continue
    raise RuntimeError("llama-server did not become healthy")


def score_run(run: int, count: int, out_dir: Path, *, workers: int, formatter_url: str, stt_model: str, start: int = 0, end: int | None = None, write_final: bool = True):
    from faster_whisper import WhisperModel

    out_dir.mkdir(parents=True, exist_ok=True)
    if end is None:
        end = count
    start = max(0, min(start, count))
    end = max(start, min(end, count))
    samples = make_samples(run, count)
    indices = list(range(start, end))
    engines: dict = {}

    print(f"[run {run}] synthesizing {count} speech samples...", flush=True)
    tts_started = time.time()
    audios = []
    metas = []
    for i in indices:
        category, spoken, expected = samples[i]
        audio, meta = synthesize_sample(run, spoken, i, engines)
        audios.append(audio)
        metas.append(meta)
        if (i + 1) % 200 == 0 or i == indices[-1]:
            print(f"[run {run}] tts {i + 1}/{count} ({time.time() - tts_started:.1f}s)", flush=True)
    tts_s = time.time() - tts_started

    # STT phase: real faster-whisper model on the real audio arrays.
    print(f"[run {run}] loading faster-whisper {stt_model}...", flush=True)
    model_dir = ROOT / "models" / "whisper"
    model_dir.mkdir(parents=True, exist_ok=True)
    whisper = WhisperModel(stt_model, device="cpu", compute_type="int8", download_root=str(model_dir), cpu_threads=4)
    print(f"[run {run}] transcribing {count} clips...", flush=True)
    stt_started = time.time()
    stt_texts = []
    stt_errors = 0
    for i, audio in enumerate(audios):
        try:
            segments, _info = whisper.transcribe(
                audio, language="en", task="transcribe", beam_size=1, vad_filter=False
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        except Exception as exc:  # keep going; count as an STT failure
            text = ""
            stt_errors += 1
        stt_texts.append(text)
        if (i + 1) % 200 == 0:
            print(f"[run {run}] stt {i + 1}/{count} ({time.time() - stt_started:.1f}s)", flush=True)
    stt_s = time.time() - stt_started

    # Format phase: rules + local Qwen2.5-3B model via llama-server, 4 workers.
    formatter = SpeechFormatter(LlamaCppModelClient(formatter_url, timeout=180.0))
    print(f"[run {run}] formatting {count} transcripts with {workers} workers...", flush=True)
    fmt_started = time.time()

    def format_one(j: int):
        raw = stt_texts[j]
        outcome = formatter.format_text(raw)
        return j, outcome

    outcomes = [None] * len(indices)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(format_one, j) for j in range(len(indices))]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            j, outcome = future.result()
            outcomes[j] = outcome
            if done % 100 == 0 or done == len(indices):
                print(f"[run {run}] format {done}/{len(indices)} ({time.time() - fmt_started:.1f}s)", flush=True)
    fmt_s = time.time() - fmt_started

    # Score each sample.
    scores = {
        "json_valid": 0,
        "type_correct": 0,
        "items_exact": 0,
        "order_correct": 0,
        "raw_text_kept": 0,
    }
    fallback_count = 0
    format_latencies = []
    category_stats = {}
    failures = []
    failure_types = Counter()

    records = []
    for j, i in enumerate(indices):
        category, spoken, expected = samples[i]
        outcome = outcomes[j]
        raw = stt_texts[j]
        meta = metas[j]
        formatted = outcome.formatted
        json_valid = formatted is not None
        type_ok = bool(json_valid and formatted.get("type") == expected["type"])
        if json_valid:
            exact, order_ok = _items_match(expected["items"], formatted.get("items", []))
        else:
            exact, order_ok = False, False
        raw_kept = outcome.raw_text == raw
        if outcome.skipped:
            fallback_count += 1
        format_latencies.append(outcome.elapsed_ms / 1000.0)

        scores["json_valid"] += int(json_valid)
        scores["type_correct"] += int(type_ok)
        scores["items_exact"] += int(exact)
        scores["order_correct"] += int(order_ok)
        scores["raw_text_kept"] += int(raw_kept)

        cat = category_stats.setdefault(
            category,
            {"samples": 0, "json_valid": 0, "type_correct": 0, "items_exact": 0, "order_correct": 0, "fallback": 0},
        )
        cat["samples"] += 1
        cat["json_valid"] += int(json_valid)
        cat["type_correct"] += int(type_ok)
        cat["items_exact"] += int(exact)
        cat["order_correct"] += int(order_ok)
        cat["fallback"] += int(outcome.skipped)

        records.append({
            "index": i,
            "category": category,
            "spoken": spoken,
            "expected": expected,
            "meta": meta,
            "stt_text": raw,
            "outcome": {
                "raw_text": outcome.raw_text,
                "formatted": outcome.formatted,
                "skipped": outcome.skipped,
                "error": outcome.error,
                "elapsed_ms": outcome.elapsed_ms,
            },
        })

        if not (json_valid and type_ok and exact and order_ok and raw_kept):
            problems = []
            if not json_valid:
                problems.append("json_invalid/fallback")
                failure_types["fallback"] += 1
            else:
                if not type_ok:
                    problems.append("type")
                    failure_types["type"] += 1
                if not exact:
                    problems.append("items")
                    failure_types["items"] += 1
                if not order_ok and exact:
                    problems.append("order")
                    failure_types["order"] += 1
            if not raw_kept:
                problems.append("raw")
            failures.append(
                {
                    "index": i,
                    "category": category,
                    "problems": problems,
                    "expected": expected,
                    "spoken": spoken,
                    "stt_text": raw,
                    "formatted": formatted,
                    "error": outcome.error,
                    "voice": meta.get("voice"),
                    "audio_meta": meta,
                }
            )

    # Persist this slice as a part file (for resume / aggregation).
    part_path = out_dir / f"run{run}.part_{start}_{end}.json"
    part_path.write_text(
        json.dumps(
            {
                "run": run,
                "start": start,
                "end": end,
                "count": count,
                "records": records,
                "tts_s": tts_s,
                "stt_s": stt_s,
                "fmt_s": fmt_s,
                "stt_errors": stt_errors,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print(f"[run {run}] slice {start}:{end} saved -> {part_path}", flush=True)

    if not write_final:
        return None

    # Aggregate from all part files if complete.
    all_records = {}
    total_tts = 0.0
    total_stt = 0.0
    total_fmt = 0.0
    total_stt_errors = 0
    for p in sorted(out_dir.glob(f"run{run}.part_*.json")):
        pdata = json.loads(p.read_text())
        for r in pdata.get("records", []):
            all_records[r["index"]] = r
        total_tts += pdata.get("tts_s", 0.0)
        total_stt += pdata.get("stt_s", 0.0)
        total_fmt += pdata.get("fmt_s", 0.0)
        total_stt_errors += pdata.get("stt_errors", 0)

    if len(all_records) < count:
        print(
            f"[run {run}] only {len(all_records)}/{count} samples available; "
            f"not finalizing yet",
            flush=True,
        )
        return None

    records_all = [all_records[i] for i in range(count)]
    result = build_result(
        run, count, records_all, total_tts, total_stt, total_fmt, total_stt_errors,
        stt_model, workers, formatter_url,
    )
    out_path = out_dir / f"run{run}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[run {run}] done: {result['scores']} fallback={result['fallback_count']} "
        f"failures={result['all_failures_count']} -> {out_path}",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, choices=[1, 2, 3])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--out-dir", default=str(ROOT / "hard_test_results"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--formatter-url", default="http://127.0.0.1:8081")
    parser.add_argument("--stt-model", default="base.en")
    parser.add_argument("--chunk", type=int, default=100, help="samples per invocation")
    parser.add_argument("--max-chunks", type=int, default=1, help="chunks to process this invocation")
    parser.add_argument("--start", type=int, default=None, help="override start index")
    parser.add_argument("--end", type=int, default=None, help="override end index")
    parser.add_argument("--fresh", action="store_true", help="delete state/parts and start over")
    parser.add_argument("--finalize", action="store_true", help="aggregate parts into runN.json without processing")
    args = parser.parse_args()
    runs = [1, 2, 3] if args.all else [args.run or 1]
    out_dir = Path(args.out_dir)
    for run in runs:
        if args.fresh:
            for p in out_dir.glob(f"run{run}.part_*.json"):
                p.unlink(missing_ok=True)
            (out_dir / f"run{run}.state.json").unlink(missing_ok=True)
            (out_dir / f"run{run}.json").unlink(missing_ok=True)
        if args.finalize:
            # aggregate only
            all_records = {}
            total_tts = total_stt = total_fmt = 0.0
            total_stt_errors = 0
            for p in sorted(out_dir.glob(f"run{run}.part_*.json")):
                pdata = json.loads(p.read_text())
                for r in pdata.get("records", []):
                    all_records[r["index"]] = r
                total_tts += pdata.get("tts_s", 0.0)
                total_stt += pdata.get("stt_s", 0.0)
                total_fmt += pdata.get("fmt_s", 0.0)
                total_stt_errors += pdata.get("stt_errors", 0)
            if len(all_records) < args.samples:
                print(f"[run {run}] only {len(all_records)}/{args.samples} available")
                continue
            records_all = [all_records[i] for i in range(args.samples)]
            result = build_result(
                run, args.samples, records_all, total_tts, total_stt, total_fmt,
                total_stt_errors, args.stt_model, args.workers, args.formatter_url,
            )
            out_path = out_dir / f"run{run}.json"
            out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
            print(f"[run {run}] finalized -> {out_path}")
            continue
        # process up to max_chunks chunks
        chunks_done = 0
        while chunks_done < args.max_chunks:
            # determine next slice
            if args.start is not None and args.end is not None and chunks_done == 0:
                start = args.start
                end = args.end
            else:
                # find next unprocessed index
                done_indices = set()
                for p in out_dir.glob(f"run{run}.part_*.json"):
                    try:
                        pdata = json.loads(p.read_text())
                        for r in pdata.get("records", []):
                            done_indices.add(r["index"])
                    except Exception:
                        pass
                remaining = [i for i in range(args.samples) if i not in done_indices]
                if not remaining:
                    break
                start = remaining[0]
                end = min(remaining[0] + args.chunk, args.samples)
                # align to chunk boundary? already
            score_run(
                run,
                args.samples,
                out_dir,
                workers=args.workers,
                formatter_url=args.formatter_url,
                stt_model=args.stt_model,
                start=start,
                end=end,
                write_final=False,
            )
            chunks_done += 1
            # check if complete -> finalize
            done_indices = set()
            for p in out_dir.glob(f"run{run}.part_*.json"):
                try:
                    pdata = json.loads(p.read_text())
                    for r in pdata.get("records", []):
                        done_indices.add(r["index"])
                except Exception:
                    pass
            if len(done_indices) >= args.samples:
                # finalize
                all_records = {}
                total_tts = total_stt = total_fmt = 0.0
                total_stt_errors = 0
                for p in sorted(out_dir.glob(f"run{run}.part_*.json")):
                    pdata = json.loads(p.read_text())
                    for r in pdata.get("records", []):
                        all_records[r["index"]] = r
                    total_tts += pdata.get("tts_s", 0.0)
                    total_stt += pdata.get("stt_s", 0.0)
                    total_fmt += pdata.get("fmt_s", 0.0)
                    total_stt_errors += pdata.get("stt_errors", 0)
                records_all = [all_records[i] for i in range(args.samples)]
                result = build_result(
                    run, args.samples, records_all, total_tts, total_stt, total_fmt,
                    total_stt_errors, args.stt_model, args.workers, args.formatter_url,
                )
                out_path = out_dir / f"run{run}.json"
                out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
                print(f"[run {run}] done: {result['scores']} fallback={result['fallback_count']} failures={result['all_failures_count']} -> {out_path}", flush=True)
                break


if __name__ == "__main__":
    main()
