"""Model downloads with progress logs. Models are cached, never shipped in the image."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

log = logging.getLogger("stt.download")


def download_file(url: str, dest: Path, *, min_bytes: int = 1024) -> Path:
    """Download url to dest and log progress every 5 MB."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "local-stt/0.1"})
    log.info("downloading %s", dest.name)
    try:
        with urllib.request.urlopen(request, timeout=120) as response, open(part, "wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            log.info("  size: %s", f"{total / 1e6:.1f} MB" if total else "unknown")
            done = 0
            next_log = 5_000_000
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if done >= next_log:
                    percent = f" ({done * 100 / total:.0f}%)" if total else ""
                    log.info("  %s: %.1f MB%s", dest.name, done / 1e6, percent)
                    next_log += 5_000_000
    except Exception:
        part.unlink(missing_ok=True)
        raise
    if done < min_bytes:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"download of {url} was too small ({done} bytes)")
    part.replace(dest)
    log.info("saved %s (%.1f MB)", dest, done / 1e6)
    return dest
