"""OpenRouter calls: audio transcription and the LLM used for clean-up and notes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from openai import BadRequestError, OpenAI

from . import prompts
from .subtitles import WordTiming

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def make_client(api_key: str) -> OpenAI:
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        max_retries=6,  # the SDK retries 429/5xx with backoff
        timeout=600,
        default_headers={"X-Title": "transcribe"},
    )


@dataclass
class Transcription:
    text: str
    words: list[WordTiming] | None  # relative to the uploaded file; None if the model gave none
    cost: float | None = None  # USD, as reported by OpenRouter; None if not reported


@dataclass
class ChatResult:
    text: str
    cost: float | None = None


def _field(obj, name: str):
    if obj is None:
        return None
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _cost(response) -> float | None:
    """OpenRouter adds `usage.cost` (USD) to responses; the SDK keeps it as an undeclared extra field."""
    cost = _field(_field(response, "usage"), "cost")
    try:
        return None if cost is None else float(cost)
    except (TypeError, ValueError):
        return None


def transcribe(
    client: OpenAI, audio: Path, model: str, language: str | None, prompt: str | None
) -> Transcription:
    kwargs = {}
    if language:
        kwargs["language"] = language
    if prompt:
        kwargs["prompt"] = prompt
    with audio.open("rb") as f:
        result = client.audio.transcriptions.create(
            model=model, file=f, response_format="verbose_json", timestamp_granularities=["word"], **kwargs
        )
    if isinstance(result, str):
        return Transcription(result.strip(), None)
    words = _field(result, "words")
    if words is not None:
        words = [
            WordTiming(str(_field(w, "word")), float(_field(w, "start")), float(_field(w, "end")))
            for w in words
        ]
    return Transcription((_field(result, "text") or "").strip(), words, _cost(result))


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


REASONING_OFF = {"reasoning": {"enabled": False}}

# Models that refused to have reasoning turned off in this run, so later calls don't try again.
_reasoning_required: set[str] = set()


def _reasoning_is_mandatory(error: BadRequestError) -> bool:
    message = str(error).lower()
    return "reasoning" in message and ("mandatory" in message or "cannot be disabled" in message)


def _chat(client: OpenAI, model: str, system: str, user: str, reasoning: bool = True) -> ChatResult:
    """`reasoning=False` asks OpenRouter to turn the model's reasoning off; models that can't are
    called again with their default."""
    def create(extra_body: dict | None):
        return client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2,
            extra_body=extra_body,
        )

    if reasoning or model in _reasoning_required:
        resp = create(None)
    else:
        try:
            resp = create(REASONING_OFF)
        except BadRequestError as e:
            if not _reasoning_is_mandatory(e):
                raise
            _reasoning_required.add(model)
            resp = create(None)
    if not resp.choices:
        raise RuntimeError(f"Empty response from model {model}")
    content = resp.choices[0].message.content or ""
    return ChatResult(_THINK_RE.sub("", content).strip(), _cost(resp))


def correct(
    client: OpenAI, model: str, text: str, previous_tail: str, system: str, reasoning: bool = False
) -> ChatResult:
    """`system`: the clean-up system prompt, built-in or the user's (see `Settings.cleanup_system`).

    `reasoning`: leave the model's reasoning on. Off by default: for clean-up it is many times slower
    and costlier, and makes the model rewrite more than it should.
    """
    return _chat(client, model, system, prompts.correction_user(text, previous_tail), reasoning)


def make_notes(
    client: OpenAI, model: str, text: str, title: str, system: str, timestamps: bool = False
) -> ChatResult:
    """`system`: the notes system prompt, built-in or the user's (see `Settings.notes_system`).

    `timestamps`: the text carries [mm:ss] markers, and the notes should cite them.
    """
    if timestamps:
        system += "\n" + prompts.NOTES_TIMESTAMPS
    return _chat(client, model, system, prompts.notes_user(text, title))
