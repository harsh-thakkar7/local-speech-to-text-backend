"""Cleanup step using the S1-mini model by Superwhisper.

S1-mini is a small text normalizer (about 0.6B params, Qwen3 base) that cleans
a raw speech-to-text transcript. It is not a chat model: it needs the exact
fixed system prompt from its model card and a user message made of a control line,
a newline, and the raw transcript. Changing the prompt or the control line gives
bad output, so both are copied verbatim here.

The model is English only. It runs through a local llama.cpp server
(OpenAI-compatible /v1/chat/completions), like the optional Qwen formatter.
It is optional: if the server is down or times out, the caller keeps the raw
transcript and reports the skip.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass

from .config import Settings
from .formatter import FormatterError

# Licence: Apache-2.0 with one added term. Keep the model name "S1-mini" by
# "Superwhisper" exactly, and keep the LICENSE and NOTICE files in the repo.
# Do not rename the model in code or docs.
S1_MINI_NAME = "S1-mini"
S1_MINI_PUBLISHER = "Superwhisper"

# Exact system prompt from the S1-mini model card. Do not change the wording.
S1_MINI_SYSTEM_PROMPT = (
    "You are a text normalizer for speech-to-text transcripts. The input begins "
    "with a control line specifying the styling, structure, and context settings; "
    "clean the transcript to match those settings and output only the cleaned text."
)

# Control line. All three axes are trained; send all three in this format.
S1_MINI_CONTROL_LINE = "[Styling: semi-formal] [Structure: prose] [Context: general]"


@dataclass
class CleanupOutcome:
    raw_text: str
    cleaned: str | None = None
    skipped: bool = False
    error: str | None = None


class S1MiniClient:
    """HTTP client for a local llama.cpp server serving S1-mini."""

    def __init__(self, base_url: str, *, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(self, raw_text: str) -> str:
        user_content = f"{S1_MINI_CONTROL_LINE}\n{raw_text}"
        messages = [
            {"role": "system", "content": S1_MINI_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        body = {
            "messages": messages,
            "temperature": 0,
            "max_tokens": 512,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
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
            raise CleanupError(f"cleanup model is not available: {exc}") from exc
        try:
            parsed = json.loads(raw)
            content = parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise CleanupError("cleanup model returned an unexpected response") from exc
        text = str(content)
        # Remove any thinking block just in case.
        import re
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        return text.strip()


class CleanupError(RuntimeError):
    """The cleanup model is unavailable or returned bad output."""


def build_cleanup_client(settings: Settings):
    """Create the cleanup client without loading the model. Fast and optional."""
    backend = getattr(settings, "cleanup_backend", "s1-mini")
    if backend != "s1-mini":
        return None
    url = getattr(settings, "cleanup_url", "")
    if not url:
        return None
    return S1MiniClient(url, timeout=getattr(settings, "cleanup_timeout", 30.0))

