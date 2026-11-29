"""Word timings → cues → `.srt` / `.vtt` subtitles.

Subtitles are built from the raw transcript's word timings, even when clean-up runs:
clean-up rewrites text across word boundaries, so the cleaned text can't be aligned.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

SENTENCE_ENDS = (".", "?", "!", "…")
MAX_GAP = 1.0  # seconds of silence that end a cue
MAX_CUE_SECONDS = 6.0
MAX_LINE_CHARS = 42
MAX_LINES = 2


@dataclass(frozen=True)
class WordTiming:
    """A word of the raw transcript with its start and end time, in seconds."""

    word: str
    start: float
    end: float

    def shifted(self, offset: float) -> WordTiming:
        return WordTiming(self.word, self.start + offset, self.end + offset)

    def to_json(self) -> dict:
        return {"word": self.word, "start": self.start, "end": self.end}

    @classmethod
    def from_json(cls, d: dict) -> WordTiming:
        return cls(d["word"], float(d["start"]), float(d["end"]))


@dataclass(frozen=True)
class Cue:
    """One subtitle entry: a short run of consecutive words shown together."""

    start: float
    end: float
    lines: tuple[str, ...]


def chunk_offsets(chunk_lengths: Sequence[float]) -> list[float]:
    """Where each chunk starts in the recording: the sum of the lengths of the chunks before it."""
    offsets, total = [], 0.0
    for length in chunk_lengths:
        offsets.append(total)
        total += length
    return offsets


def to_recording_time(
    words_per_chunk: Sequence[Sequence[WordTiming]], chunk_lengths: Sequence[float]
) -> list[list[WordTiming]]:
    """Shift each chunk's word timings (relative to the chunk) to be relative to the recording."""
    return [
        [w.shifted(offset) for w in words]
        for words, offset in zip(words_per_chunk, chunk_offsets(chunk_lengths), strict=True)
    ]


def _wrap(words: Sequence[str]) -> list[str]:
    """Greedy wrap into lines of at most MAX_LINE_CHARS (a longer single word gets its own line)."""
    lines: list[str] = []
    for word in words:
        if lines and len(lines[-1]) + 1 + len(word) <= MAX_LINE_CHARS:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def build_cues(words: Sequence[WordTiming]) -> list[Cue]:
    """Group consecutive words into cues.

    A new cue starts after a word ending a sentence, after a pause of MAX_GAP or more,
    and whenever adding the next word would make the cue longer than MAX_CUE_SECONDS or
    too long to fit on MAX_LINES lines of MAX_LINE_CHARS.
    """
    cues: list[Cue] = []
    current: list[WordTiming] = []

    def flush() -> None:
        if current:
            cues.append(Cue(current[0].start, current[-1].end, tuple(_wrap([w.word for w in current]))))
            current.clear()

    for w in words:
        w = WordTiming(w.word.strip(), w.start, w.end)
        if not w.word:
            continue
        if current and (
            w.start - current[-1].end >= MAX_GAP
            or w.end - current[0].start > MAX_CUE_SECONDS
            or len(_wrap([x.word for x in current] + [w.word])) > MAX_LINES
        ):
            flush()
        current.append(w)
        if w.word.endswith(SENTENCE_ENDS):
            flush()
    flush()
    return cues


def _timestamp(seconds: float, separator: str) -> str:
    ms = max(0, round(seconds * 1000))
    h, rest = divmod(ms, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{separator}{ms:03d}"


def to_srt(cues: Sequence[Cue]) -> str:
    return "\n".join(
        f"{n}\n{_timestamp(c.start, ',')} --> {_timestamp(c.end, ',')}\n" + "\n".join(c.lines) + "\n"
        for n, c in enumerate(cues, 1)
    )


def to_vtt(cues: Sequence[Cue]) -> str:
    body = "\n".join(
        f"{_timestamp(c.start, '.')} --> {_timestamp(c.end, '.')}\n" + "\n".join(c.lines) + "\n"
        for c in cues
    )
    return "WEBVTT\n\n" + body
