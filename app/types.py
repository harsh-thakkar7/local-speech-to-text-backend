"""Small result types and subtitle formatting."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcription:
    text: str
    segments: list[Segment]
    language: str | None = None
    duration: float = 0.0
    backend: str = ""

    def as_dict(self, *, words: bool = False) -> dict:
        data = {
            "text": self.text,
            "segments": [
                {"id": s.id, "start": round(s.start, 3), "end": round(s.end, 3), "text": s.text}
                for s in self.segments
            ],
            "language": self.language,
            "duration": round(self.duration, 3),
        }
        if words:
            data["words"] = [
                {"word": w.text, "start": round(w.start, 3), "end": round(w.end, 3)}
                for s in self.segments
                for w in s.words
            ]
        return data


def timestamp(seconds: float, separator: str = ",") -> str:
    """Format seconds as HH:MM:SS,mmm (SRT) or HH:MM:SS.mmm (VTT)."""
    milliseconds = int(round(max(0.0, seconds) * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{milliseconds:03d}"


def to_srt(segments: list[Segment]) -> str:
    blocks = [
        f"{i}\n{timestamp(s.start)} --> {timestamp(s.end)}\n{s.text}"
        for i, s in enumerate(segments, start=1)
    ]
    return "\n\n".join(blocks) + "\n" if blocks else ""


def to_vtt(segments: list[Segment]) -> str:
    blocks = [
        f"{timestamp(s.start, '.')} --> {timestamp(s.end, '.')}\n{s.text}"
        for s in segments
    ]
    return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n" if blocks else "WEBVTT\n"
