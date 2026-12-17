"""Two-step speech-to-text formatter: deterministic rules, then an optional local LLM.

Step 1 (rules): drop filler words, fix spacing and punctuation, turn spoken numbers
and "comma" into digits and list separators, and split list items.

Step 2 (model): a small local 3B-class instruct model in Q4, served by llama.cpp.
The model is constrained to this JSON shape:

    {"type": "list" | "command" | "note", "items": ["..."], "text": "..."}

Invalid JSON or a wrong shape is retried once. If the model is not running or still
fails, the formatter returns no "formatted" value and the API sets
"formatted_skipped": true. The raw STT text is never changed.

The model is optional and is never loaded during app startup. Point the formatter at
an OpenAI-compatible local llama-server with STT_FORMATTER_URL, or let it start a
local llama-server in the background with STT_FORMATTER_MODEL and
STT_FORMATTER_AUTOSTART=1. No API key and no external network are needed.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import Settings

log = logging.getLogger("stt.formatter")

ALLOWED_TYPES = {"list", "command", "note"}
SHAPE_KEYS = {"type", "items", "text"}
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["list", "command", "note"]},
        "items": {"type": "array", "items": {"type": "string"}},
        "text": {"type": "string"},
    },
    "required": ["type", "items", "text"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You format speech transcripts. Follow the rule result. Return JSON only with "
    'shape {"type":"list"|"command"|"note","items":["..."],"text":"..."}. '
    "If the rule result is a list, keep each item exactly in the same order and set "
    "text to the items joined by ', '. If it is a command or note, items is [] and "
    "text is the cleaned sentence. Use the raw text only to fix a clear rule mistake. "
    "No extra keys."
)


class FormatterError(RuntimeError):
    """The model is unavailable or returned bad JSON twice."""


@dataclass
class FormatOutcome:
    """Result of formatting one transcript. ``formatted`` is None on fallback."""

    raw_text: str
    formatted: dict | None = None
    skipped: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0


# --------------------------------------------------------------------------- rules

FILLERS = {
    "um", "umm", "ummm", "uh", "uhh", "uhhh", "er", "erm", "ah", "ahh", "hmm",
    "hmmm", "mhm", "uh-huh", "you know", "sort of", "kind of", "basically",
}
SMALL_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
TENS_WORDS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
NUMBER_WORD_MAP = {**SMALL_WORDS, **TENS_WORDS}

NUMBER_SEQ = re.compile(
    r"\b(?:"
    + "|".join(sorted([*NUMBER_WORD_MAP, "hundred", "thousand"], key=len, reverse=True))
    + r")(?:[\s-]+(?:and[\s-]+)?(?:"
    + "|".join(sorted([*NUMBER_WORD_MAP, "hundred", "thousand", "oh"], key=len, reverse=True))
    + r"))*\b"
)

COMMAND_VERBS = {
    "bring", "buy", "get", "grab", "pick", "order", "add", "remove", "delete",
    "call", "text", "email", "send", "remind", "set", "schedule", "book", "make",
    "check", "tell", "ask", "put", "take", "find", "show", "clean", "wash", "write",
    "read", "cancel", "reschedule", "update", "turn", "open", "close", "play",
    "start", "stop", "pause", "transfer", "pay", "move", "print", "save", "google",
    "search", "remember", "note", "list", "bring", "fetch", "deliver",
}
LIST_VERB_RE = re.compile(
    r"^(?:please\s+)?(?P<verb>"
    r"pick\s+up|bring|buy|get|grab|order|add|fetch|deliver|remove|delete|pack|take"
    r")\b(?:\s+(?:me|us|him|her|them))?\s+",
    re.IGNORECASE,
)
COMMAND_RE = re.compile(
    r"^(?:please\s+|kindly\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|will\s+you\s+)?"
    r"(?P<verb>[a-z]+)\b",
    re.IGNORECASE,
)
QUESTION_START = {
    "what", "where", "when", "why", "how", "who", "which", "whose", "is", "are",
    "was", "were", "do", "does", "did", "am", "have", "has", "had",
}
NON_LIST_ITEM_VERBS = {
    "is", "are", "was", "were", "be", "been", "am", "will", "would", "can", "could",
    "should", "shall", "may", "might", "must", "have", "has", "had", "do", "does",
    "did", "need", "needs", "want", "wants", "going", "gonna", "remind", "think",
    "know", "said", "says", "told", "let", "lets",
}

PUNCT_WORDS = [
    (re.compile(r"\bquestion\s+mark\b", re.I), "?"),
    (re.compile(r"\bexclamation\s+(?:mark|point)\b", re.I), "!"),
    (re.compile(r"\bsemicolon\b", re.I), ";"),
    (re.compile(r"\bcolon\b", re.I), ":"),
    (re.compile(r"\bperiod\b", re.I), "."),
    (re.compile(r"\bcommas?\b", re.I), ","),
]


def _number_word_pattern() -> str:
    words = sorted([*NUMBER_WORD_MAP, "oh"], key=len, reverse=True)
    return "(?:" + "|".join(words) + ")"


HOUR_WORD = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
MINUTE_WORD = (
    r"(?:(?:twenty|thirty|forty|fifty)(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?"
    r"|(?:oh[\s-]+)?(?:one|two|three|four|five|six|seven|eight|nine)"
    r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
    r"|(?:oh[\s-]+)?zero|[12345]0)"
)
TIME_RE = re.compile(
    rf"\b(at|by|around|until|from)\s+({HOUR_WORD})\s+({MINUTE_WORD})\b", re.IGNORECASE
)


def _parse_number_phrase(phrase: str) -> str | None:
    """Turn a run of spoken number words into digits, a time, or a digit list."""
    words = [w for w in re.split(r"[\s-]+", phrase.strip().lower()) if w and w != "and"]
    if not words:
        return None

    # Time-like pairs such as "three thirty" or "seven forty five" or "five oh five".
    if len(words) >= 2 and words[0] in SMALL_WORDS and 1 <= SMALL_WORDS[words[0]] <= 12:
        rest = words[1:]
        minute = None
        if len(rest) == 1 and rest[0] in TENS_WORDS:
            minute = TENS_WORDS[rest[0]]
        elif len(rest) == 1 and rest[0] in SMALL_WORDS:
            minute = SMALL_WORDS[rest[0]]
        elif len(rest) == 2 and rest[0] in TENS_WORDS and rest[1] in SMALL_WORDS:
            minute = TENS_WORDS[rest[0]] + SMALL_WORDS[rest[1]]
        elif len(rest) == 2 and rest[0] == "oh" and rest[1] in SMALL_WORDS:
            minute = SMALL_WORDS[rest[1]]
        if minute is not None and 0 <= minute <= 59:
            hour = SMALL_WORDS[words[0]]
            if rest[0] in TENS_WORDS or rest[0] == "oh":
                return f"{hour}:{minute:02d}"
            # Two bare digits ("room five six") are a digit pair, not a time.
            if len(rest) == 1 and rest[0] in SMALL_WORDS:
                return f"{hour} {SMALL_WORDS[rest[0]]}"
            return f"{hour}:{minute:02d}"

    total = 0
    current = 0
    has_scale = any(word in {"hundred", "thousand"} for word in words)
    has_tens = any(word in TENS_WORDS for word in words)
    if not has_scale and not has_tens and all(word in SMALL_WORDS for word in words):
        # A bare digit sequence such as "five four nine two" (not "twenty one").
        return " ".join(str(SMALL_WORDS[word]) for word in words if word in SMALL_WORDS)
    for word in words:
        if word == "oh":
            continue
        if word in NUMBER_WORD_MAP:
            current += NUMBER_WORD_MAP[word]
        elif word == "hundred":
            current = max(1, current) * 100
        elif word == "thousand":
            total += max(1, current) * 1000
            current = 0
        else:
            return None
    return str(total + current)


def spoken_numbers_to_digits(text: str) -> str:
    """Convert spoken numbers and times to digits. Spoken "oh" stays in times only."""
    text = re.sub(r"\b(?:a|an)\s+(?=hundred\b|thousand\b)", "one ", text, flags=re.I)
    text = re.sub(r"\b(no\s+one|any\s+one)\b", lambda m: m.group(1).replace(" ", "_"), text, flags=re.I)
    text = re.sub(r"\bone\s+of\b", "one_of", text, flags=re.I)

    def time_repl(match: re.Match) -> str:
        prep, hour_word, minute_word = match.groups()
        phrase = _parse_number_phrase(f"{hour_word} {minute_word}")
        return f"{prep} {phrase}" if phrase else match.group(0)

    text = TIME_RE.sub(time_repl, text)

    def number_repl(match: re.Match) -> str:
        phrase = match.group(0)
        # Leave "one" alone in phrases where it is a pronoun or in "one of".
        parsed = _parse_number_phrase(phrase)
        return parsed if parsed is not None else phrase

    text = NUMBER_SEQ.sub(number_repl, text)
    text = re.sub(r"\b(no|any)_one\b", r"\1 one", text, flags=re.I)
    text = re.sub(r"\bone_of\b", "one of", text, flags=re.I)
    return text


def drop_fillers(text: str) -> str:
    filler_pattern = "|".join(
        re.escape(word) for word in sorted(FILLERS, key=len, reverse=True)
    )
    # Remove filler words and the commas that often surround them.
    text = re.sub(
        rf"(?:(?<=^)|(?<=[\s,]))(?:{filler_pattern})(?=$|[\s,.!?;:])",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    # "like" is a filler only between commas or right at the start before a comma.
    text = re.sub(r",\s*like\s*,\s*", ", ", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*like\s*,\s*", "", text, flags=re.IGNORECASE)
    return text


def apply_corrections(text: str) -> str:
    """Apply spoken self-corrections: keep the replacement value."""
    number_correction = re.compile(
        r"(?P<value>\d+(?::\d{2})?)\s*,?\s*"
        r"(?:no\s+wait|no|sorry|wait|actually|i\s+mean|correction)\s*,?\s*"
        r"(?P<replacement>\d+(?::\d{2})?)\b",
        re.IGNORECASE,
    )
    previous = None
    while previous != text:
        previous = text
        text = number_correction.sub(lambda m: " " + m.group("replacement"), text, count=1)

    word_correction = re.compile(
        r"\b(?P<word>[a-z0-9']+)\s*,?\s*"
        r"(?:no\s+wait|sorry|actually|i\s+mean|correction)\s*,?\s*"
        r"(?P<replacement>[a-z0-9']+)\b",
        re.IGNORECASE,
    )
    previous = None
    while previous != text:
        previous = text
        text = word_correction.sub(lambda m: m.group("replacement"), text, count=1)
    return text


def _clean_spacing(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*,\s*", ", ", text)
    text = re.sub(r"(?:,\s*){2,}", ", ", text)
    text = re.sub(r"\s+([.!?;:])", r"\1", text)
    text = re.sub(r"([.!?;:])\1+", r"\1", text)
    text = re.sub(r",\s*([.!?;:])", r"\1", text)
    text = re.sub(r"^[\s,;:]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_command(text: str) -> bool:
    plain = re.sub(r"^(?:please|kindly)\s+", "", text.strip(), flags=re.I)
    match = COMMAND_RE.match(plain)
    if not match:
        return False
    verb = match.group("verb").lower()
    first_word = plain.split(maxsplit=1)[0].lower() if plain else ""
    if first_word in QUESTION_START:
        return False
    if re.match(r"^(?:can|could|would|will)\s+you\b", plain, re.I):
        # "Can you ..." is a command only with an imperative-like action after it.
        rest = re.sub(r"^(?:can|could|would|will)\s+you\s+", "", plain, flags=re.I)
        next_word = rest.split(maxsplit=1)[0].lower() if rest else ""
        return next_word in COMMAND_VERBS or next_word in {"tell", "give", "help"}
    return verb in COMMAND_VERBS


def _looks_like_list_item(item: str) -> bool:
    words = re.findall(r"[a-z0-9']+", item.lower())
    if not words or len(words) > 5:
        return False
    return not any(word in NON_LIST_ITEM_VERBS for word in words)


def _split_list_items(cleaned: str) -> list[str] | None:
    """Return list items if the text is an enumeration, else None."""
    had_list_verb = bool(LIST_VERB_RE.match(cleaned))
    body = LIST_VERB_RE.sub("", cleaned, count=1).strip(" ,.!?")
    if not body:
        return None

    # Numeric enum: "groceries 1, 2, 3, 1" -> ["groceries 1", "groceries 2", ...].
    numeric = re.match(
        r"^(?P<prefix>[a-z][a-z0-9 ]*?)\s+(?P<nums>\d+(?:\s*,\s*\d+)+)$", body, re.I
    )
    if numeric:
        prefix = re.sub(r"\s+", " ", numeric.group("prefix")).strip().lower()
        numbers = [part.strip() for part in numeric.group("nums").split(",")]
        if prefix and len(numbers) >= 2:
            return [f"{prefix} {number}" for number in numbers]

    # STT often drops commas between spoken numbers: "groceries 5 4 9 2".
    if had_list_verb:
        spaced = re.match(
            r"^(?P<prefix>[a-z][a-z ]*?)\s+(?P<nums>\d+(?:\s+\d+)+)$", body, re.I
        )
        if spaced:
            prefix = re.sub(r"\s+", " ", spaced.group("prefix")).strip().lower()
            numbers = spaced.group("nums").split()
            if prefix and len(numbers) >= 2:
                return [f"{prefix} {number}" for number in numbers]

    if "," not in body:
        return None
    raw_items = [part.strip() for part in body.split(",") if part.strip()]
    items: list[str] = []
    for item in raw_items:
        item = re.sub(r"^and\s+", "", item, flags=re.I).strip()
        item = re.sub(r"[.!?]+$", "", item).strip()
        if not item:
            continue
        # Split a last item that STT wrote as "rice and light bulbs".
        pieces = re.split(r"\s+and\s+", item, flags=re.I)
        for piece in pieces:
            piece = piece.strip()
            if piece:
                items.append(piece.lower())
    if len(items) < 2 or len(items) > 12:
        return None
    if not all(_looks_like_list_item(item) for item in items):
        return None
    return items


def _fix_case_and_punctuation(text: str, *, is_question: bool = False) -> str:
    text = _clean_spacing(text)
    if not text:
        return ""
    text = re.sub(r"\bi\b", "I", text)
    text = text[0].upper() + text[1:]
    if not re.search(r"[.!?]$", text):
        text += "?" if is_question else "."
    return text


def format_rules(raw_text: str) -> dict:
    """Step 1: deterministic formatting. Always returns the fixed JSON shape."""
    raw = (raw_text or "").strip()
    if not raw:
        return {"type": "note", "items": [], "text": ""}

    text = raw.lower()
    # Common STT homophone slips around spoken punctuation and corrections.
    text = re.sub(r"\bcome\s+a\b", ",", text)
    text = re.sub(r"(\d+)\s*-?\s*comer\b", r"\1,", text)
    text = re.sub(r"\bno\s+weight\b", "no wait", text)
    for pattern, replacement in PUNCT_WORDS:
        text = pattern.sub(replacement, text)
    text = drop_fillers(text)
    text = spoken_numbers_to_digits(text)
    text = apply_corrections(text)
    text = _clean_spacing(text)
    # Drop sentence punctuation at the end before looking at list structure.
    text = re.sub(r"[.!?]+$", "", text).strip()

    items = _split_list_items(text)
    if items:
        return {"type": "list", "items": items, "text": ", ".join(items)}

    first_word = re.sub(r"^(?:please|kindly)\s+", "", text, flags=re.I).split(maxsplit=1)
    question = (
        raw.rstrip().endswith("?")
        or (bool(first_word) and first_word[0].lower() in QUESTION_START)
    )
    kind = "command" if _is_command(text) else "note"
    return {
        "type": kind,
        "items": [],
        "text": _fix_case_and_punctuation(text, is_question=question),
    }


# --------------------------------------------------------------------- model output


def parse_formatted_json(content: str) -> dict:
    """Parse and validate the fixed model JSON shape. Raises FormatterError."""
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise FormatterError("model did not return JSON")
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise FormatterError(f"model returned invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise FormatterError("model JSON is not an object")
    if set(data) != SHAPE_KEYS:
        raise FormatterError(f"model JSON keys must be {sorted(SHAPE_KEYS)}")
    kind = data["type"]
    if kind not in ALLOWED_TYPES:
        raise FormatterError(f"invalid type {kind!r}")
    items = data["items"]
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        raise FormatterError("items must be a list of strings")
    if kind == "list" and not items:
        raise FormatterError("a list needs at least one item")
    if not isinstance(data["text"], str):
        raise FormatterError("text must be a string")
    return {"type": kind, "items": items, "text": data["text"].strip()}


class LlamaCppModelClient:
    """HTTP client for a local llama.cpp server (OpenAI-compatible chat endpoint)."""

    def __init__(self, base_url: str, *, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(self, raw_text: str, rules: dict) -> str:
        schema = JSON_SCHEMA
        user_content = (
            f"Raw transcript: {raw_text}\n"
            f"Rule result: {json.dumps(rules, ensure_ascii=False)}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        payload = self._post(messages, schema)
        return payload

    def repair(self, raw_text: str, rules: dict, bad_reply: str, error: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Raw transcript: {raw_text}\n"
                    f"Rule result: {json.dumps(rules, ensure_ascii=False)}\n"
                    f"Your last reply was invalid ({error}): {bad_reply}\n"
                    "Reply with valid JSON only."
                ),
            },
        ]
        return self._post(messages, JSON_SCHEMA)

    def _post(self, messages: list[dict], schema: dict) -> str:
        body = {
            "messages": messages,
            "temperature": 0,
            "max_tokens": 256,
            "stream": False,
            "cache_prompt": True,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "formatted_speech", "strict": True, "schema": schema},
            },
        }
        data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, socket.timeout, OSError) as exc:
            raise FormatterError(f"formatter model is not available: {exc}") from exc
        try:
            parsed = json.loads(raw)
            return str(parsed["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise FormatterError("formatter model returned an unexpected response") from exc


class LlamaServerManager:
    """Optional lazy llama-server launcher. Never blocks app startup."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def _parts(self) -> tuple[str, int]:
        parsed = urllib.parse.urlparse(self.settings.formatter_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8081
        return host, port

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.settings.formatter_url}/health", timeout=0.4) as resp:
                return resp.status == 200
        except Exception:
            return False

    def ensure_started(self) -> None:
        if not self.settings.formatter_autostart or not self.settings.formatter_model:
            return
        with self._lock:
            if self._process is not None or self._healthy():
                return
            binary = shutil.which(self.settings.formatter_bin) or self.settings.formatter_bin
            if not Path(binary).is_file():
                log.warning("llama.cpp server binary not found: %s", binary)
                return
            model = Path(self.settings.formatter_model).expanduser()
            if not model.exists():
                log.warning("formatter model file not found: %s", model)
                return
            host, port = self._parts()
            command = [
                binary, "-m", str(model), "--host", host, "--port", str(port),
                "-c", "8192", "-t", str(max(1, (os.cpu_count() or 2))),
                "-np", "1", "--no-webui",
            ]
            env = os.environ.copy()
            bin_dir = str(Path(binary).resolve().parent)
            env["LD_LIBRARY_PATH"] = bin_dir + (
                ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
            )
            log.info("starting llama-server for formatter: %s", " ".join(command))
            self._process = subprocess.Popen(
                command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env
            )

    def start_in_background(self) -> None:
        if not self.settings.formatter_autostart or not self.settings.formatter_model:
            return
        self._thread = threading.Thread(
            target=self.ensure_started, name="stt-formatter-start", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


class SpeechFormatter:
    """Rules first, then the local model. Falls back to no formatted value."""

    def __init__(self, model_client=None):
        self.model_client = model_client

    def format_text(self, raw_text: str) -> FormatOutcome:
        started = time.perf_counter()
        if not (raw_text or "").strip():
            return FormatOutcome(raw_text=raw_text or "", skipped=True, error="empty text")
        rules = format_rules(raw_text)
        if self.model_client is None:
            return FormatOutcome(
                raw_text=raw_text,
                skipped=True,
                error="formatter model is not configured",
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
        try:
            content = self.model_client.complete(raw_text, rules)
            try:
                formatted = parse_formatted_json(content)
            except FormatterError as first_error:
                # Retry once with the validation error.
                repair = getattr(self.model_client, "repair", None)
                if repair is None:
                    raise
                content = repair(raw_text, rules, content, str(first_error))
                formatted = parse_formatted_json(content)
        except FormatterError as exc:
            log.warning("formatter fallback: %s", exc)
            return FormatOutcome(
                raw_text=raw_text,
                skipped=True,
                error=str(exc),
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
        return FormatOutcome(
            raw_text=raw_text,
            formatted=formatted,
            skipped=False,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )


def build_formatter(settings: Settings) -> SpeechFormatter:
    """Create the formatter without loading the model. Fast and optional."""
    manager = None
    client = None
    if settings.formatter_url:
        client = LlamaCppModelClient(settings.formatter_url, timeout=settings.formatter_timeout)
        if settings.formatter_autostart and settings.formatter_model:
            manager = LlamaServerManager(settings)
            manager.start_in_background()
    formatter = SpeechFormatter(client)
    formatter.server_manager = manager  # type: ignore[attr-defined]
    return formatter
