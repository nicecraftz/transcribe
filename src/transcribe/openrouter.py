"""OpenRouter calls: audio transcription and the LLM used for clean-up and notes."""

from __future__ import annotations

import re
from pathlib import Path

from openai import OpenAI

from . import prompts

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def make_client(api_key: str) -> OpenAI:
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        max_retries=6,  # the SDK retries 429/5xx with backoff
        timeout=600,
        default_headers={"X-Title": "transcribe"},
    )


def transcribe(client: OpenAI, audio: Path, model: str, language: str | None, prompt: str | None) -> str:
    kwargs = {}
    if language:
        kwargs["language"] = language
    if prompt:
        kwargs["prompt"] = prompt
    with audio.open("rb") as f:
        result = client.audio.transcriptions.create(model=model, file=f, **kwargs)
    text = result if isinstance(result, str) else getattr(result, "text", "")
    return (text or "").strip()


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _chat(client: OpenAI, model: str, system: str, user: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2,
    )
    if not resp.choices:
        raise RuntimeError(f"Empty response from model {model}")
    content = resp.choices[0].message.content or ""
    return _THINK_RE.sub("", content).strip()


def correct(client: OpenAI, model: str, text: str, previous_tail: str, language_rule: str) -> str:
    return _chat(
        client, model,
        prompts.correction_system(language_rule),
        prompts.correction_user(text, previous_tail),
    )


def make_notes(client: OpenAI, model: str, text: str, title: str, language_rule: str) -> str:
    return _chat(
        client, model,
        prompts.notes_system(language_rule),
        prompts.notes_user(text, title),
    )
