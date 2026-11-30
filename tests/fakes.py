"""A fake OpenRouter client with the same surface as the `openai.OpenAI` methods the tool uses.

It returns canned text and records every call, so tests can check exactly what was (and
wasn't) sent without network access or spending money.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2 as httpx
import openai

DEFAULT_COSTS = {"transcription": 0.001, "cleanup": 0.0002, "notes": 0.0005}


def chunk_index(path: str | Path) -> int:
    """`.../chunk_002.mp3` → 2."""
    m = re.search(r"(\d+)\.\w+$", str(path))
    if not m:
        raise ValueError(f"not a chunk file: {path}")
    return int(m.group(1))


def default_transcript(index: int) -> str:
    return f"raw words of chunk {index}"


def fake_words(text: str) -> list[SimpleNamespace]:
    """Word timings relative to the chunk: one word every 0.3 s, each lasting 0.25 s."""
    return [SimpleNamespace(word=w, start=round(0.3 * n, 3), end=round(0.3 * n + 0.25, 3))
            for n, w in enumerate(text.split())]


def default_cleanup(text: str) -> str:
    return f"Cleaned: {text}"


def default_notes(text: str) -> str:
    return "# Notes\n\n## Summary\nA summary."


@dataclass
class Call:
    kind: str  # "transcription" | "cleanup" | "notes"
    model: str
    kwargs: dict[str, Any]
    chunk: int | None = None  # transcription only
    system: str | None = None  # chat only
    user: str | None = None  # chat only


@dataclass
class FakeClient:
    """Pass functions to change what each call returns; raise from them to simulate a failure."""

    transcript: Callable[[int], str] = default_transcript
    cleanup: Callable[[str], str] = default_cleanup
    notes: Callable[[str], str] = default_notes
    word_timings: bool = True  # False: the model returns text only, like one without word timings
    reasoning_mandatory: bool = False  # True: refuses requests that turn reasoning off, like OpenRouter does
    notes_reasoning: str = ""  # streamed as `delta.reasoning` before the notes, like a reasoning model
    notes_finish_reason: str = "stop"  # "length": the notes stop at the model's output limit
    # How the clean-up calls end, in the order they are made; "stop" once the list runs out
    cleanup_finish_reasons: list[str] = field(default_factory=list)
    # USD reported in `usage.cost` for each kind of call; None leaves the cost out of the response
    costs: dict[str, float | None] = field(default_factory=lambda: dict(DEFAULT_COSTS))
    calls: list[Call] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._transcribe))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))

    # --- what the tests look at -------------------------------------------------
    def of(self, kind: str) -> list[Call]:
        return [c for c in self.calls if c.kind == kind]

    def chunks_transcribed(self) -> list[int]:
        return [c.chunk for c in self.of("transcription")]

    # --- the SDK surface ----------------------------------------------------------
    def _transcribe(self, *, model: str, file, **kwargs):
        index = chunk_index(file.name)
        file.read()  # like the SDK, consume the upload
        self.calls.append(Call("transcription", model, kwargs, chunk=index))
        text = self.transcript(index)
        usage = self._usage("transcription")
        if not self.word_timings:
            return SimpleNamespace(text=text, usage=usage)
        return SimpleNamespace(text=text, words=fake_words(text), usage=usage)

    def _usage(self, kind: str) -> SimpleNamespace:
        cost = self.costs.get(kind)
        return SimpleNamespace(seconds=3) if cost is None else SimpleNamespace(seconds=3, cost=cost)

    def _chat(self, *, model: str, messages: list[dict], **kwargs):
        system, user = messages[0]["content"], messages[1]["content"]
        is_cleanup = "Chunk to correct:\n" in user  # the user message isn't overridable
        kind = "cleanup" if is_cleanup else "notes"
        self.calls.append(Call(kind, model, kwargs, system=system, user=user))
        if self.reasoning_mandatory and reasoning_off(self.calls[-1]):
            request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
            raise openai.BadRequestError(
                "Error code: 400 - Reasoning is mandatory for this endpoint and cannot be disabled.",
                response=httpx.Response(400, request=request), body=None,
            )
        if is_cleanup:
            chunk_text = user.split("Chunk to correct:\n", 1)[1]
            content = self.cleanup(chunk_text)
        else:
            content = self.notes(user)
        if kwargs.get("stream"):
            return self._stream(content, "" if is_cleanup else self.notes_reasoning, self._usage(kind),
                                self.notes_finish_reason)
        if is_cleanup:
            finish = self.cleanup_finish_reasons.pop(0) if self.cleanup_finish_reasons else "stop"
        else:
            finish = self.notes_finish_reason
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
            usage=self._usage(kind),
        )

    @staticmethod
    def _stream(content: str, reasoning: str, usage: SimpleNamespace, finish_reason: str = "stop"):
        """Chunks like OpenRouter streams them: reasoning, then the text, an empty delta with the
        finish reason, and the usage on its own."""
        def delta(finish_reason: str | None = None, **fields) -> SimpleNamespace:
            choice = SimpleNamespace(delta=SimpleNamespace(**fields), finish_reason=finish_reason)
            return SimpleNamespace(choices=[choice], usage=None)

        for piece in re.findall(r"\S*\s*", reasoning):
            if piece:
                yield delta(content=None, reasoning=piece)
        for piece in re.findall(r"\S*\s*", content):
            if piece:
                yield delta(content=piece)
        yield delta(content="", finish_reason=finish_reason)
        yield SimpleNamespace(choices=[], usage=usage)


def reasoning_off(call: Call) -> bool:
    return (call.kwargs.get("extra_body") or {}).get("reasoning") == {"enabled": False}


def fail_on(indexes: set[int], then: Callable[[int], str] = default_transcript) -> Callable[[int], str]:
    """A transcript function that raises for the given chunk indexes."""

    def transcript(index: int) -> str:
        if index in indexes:
            raise RuntimeError(f"simulated failure on chunk {index}")
        return then(index)

    return transcript
