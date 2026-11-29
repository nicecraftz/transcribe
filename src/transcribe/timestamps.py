"""`[mm:ss]` markers in the transcript sent to the notes model, so the notes can cite times.

Word timings belong to the raw transcript, but notes are usually made from the cleaned
transcript, which clean-up has rewritten. So each cleaned paragraph is placed by fuzzy-
matching its opening words against its chunk's raw word timings; when no match is good
enough, its time is estimated from its position within the chunk.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher

from .subtitles import SENTENCE_ENDS, WordTiming

OPENING_WORDS = 8  # how many words of a paragraph are matched against the raw words
MIN_MATCH = 0.6  # similarity needed to trust a match
RAW_BLOCK_SECONDS = 60.0  # with --raw, a new marked block starts at the first sentence end after this

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [t.casefold() for t in _TOKEN.findall(text)]


def marker(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"[{h}:{m:02d}:{s:02d}]" if h else f"[{m}:{s:02d}]"


def paragraph_times(cleaned: str, words: Sequence[WordTiming]) -> list[tuple[str, float | None]]:
    """Split a cleaned chunk into paragraphs, each with the time (in the recording) where it starts.

    The time is None only when the chunk has no word timings at all.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    if not words:
        return [(p, None) for p in paragraphs]

    raw = [_tokens(w.word) for w in words]
    flat: list[str] = []
    owner: list[int] = []  # flat token → index into `words`
    for i, toks in enumerate(raw):
        flat.extend(toks)
        owner.extend([i] * len(toks))
    span_start, span_end = words[0].start, words[-1].end

    result: list[tuple[str, float | None]] = []
    cursor, previous = 0, span_start
    position = 0
    for paragraph in paragraphs:
        opening = _tokens(paragraph)[:OPENING_WORDS]
        position = cleaned.find(paragraph, position)
        estimate = span_start + (max(position, 0) / max(len(cleaned), 1)) * (span_end - span_start)
        best, best_at = 0.0, None
        if opening:
            candidates = set(opening[:3])
            for j in range(cursor, len(flat)):
                if flat[j] not in candidates:
                    continue
                ratio = SequenceMatcher(None, opening, flat[j:j + len(opening) + 2], autojunk=False).ratio()
                if ratio > best:
                    best, best_at = ratio, j
        if best_at is not None and best >= MIN_MATCH:
            # Start at the first matching token, not where the window happens to begin.
            first = next((k for k in range(best_at, min(best_at + 3, len(flat))) if flat[k] == opening[0]),
                         best_at)
            time = words[owner[first]].start
            cursor = first + 1
        else:
            time = estimate
        time = max(time, previous)
        result.append((paragraph, time))
        previous = time
    return result


def mark_cleaned(chunks: Sequence[tuple[str, Sequence[WordTiming]]]) -> str:
    """The cleaned transcript, each paragraph prefixed with its `[mm:ss]` marker."""
    out = []
    for cleaned, words in chunks:
        for paragraph, time in paragraph_times(cleaned, words):
            out.append(paragraph if time is None else f"{marker(time)} {paragraph}")
    return "\n\n".join(out)


def mark_raw(words: Sequence[WordTiming]) -> str:
    """The raw transcript rebuilt from its word timings in blocks of about a minute, each with a marker.

    The raw text has no paragraphs, so blocks end at the first sentence end after RAW_BLOCK_SECONDS.
    """
    blocks: list[str] = []
    current: list[WordTiming] = []
    for w in words:
        current.append(w)
        if w.end - current[0].start >= RAW_BLOCK_SECONDS and w.word.strip().endswith(SENTENCE_ENDS):
            blocks.append(f"{marker(current[0].start)} " + " ".join(x.word.strip() for x in current))
            current = []
    if current:
        blocks.append(f"{marker(current[0].start)} " + " ".join(x.word.strip() for x in current))
    return "\n\n".join(blocks)
