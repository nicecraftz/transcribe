"""Pipeline: audio → chunks → transcription → clean-up → (optional) notes.

Every step saves its result in `<output>/<name>/.work/`, so if something is
interrupted (rate limit, network) running the command again resumes where it
stopped without paying for the transcription twice. It also means you can run
once without `--notes` and later add `--notes`: only the notes get generated.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI
from rich.console import Console

from . import audio, openrouter

LANGUAGE_NAMES = {
    "ar": "Arabic", "de": "German", "en": "English", "es": "Spanish", "fr": "French",
    "hi": "Hindi", "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
    "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "sv": "Swedish", "tr": "Turkish",
    "uk": "Ukrainian", "zh": "Chinese",
}


@dataclass
class Settings:
    transcribe_model: str
    llm_model: str
    language: str | None
    prompt: str | None
    chunk_minutes: float
    raw_only: bool
    make_notes: bool
    force: bool
    keep_audio: bool

    @property
    def language_rule(self) -> str:
        """Instruction telling the LLM to answer in the transcript's own language."""
        rule = "Write in the same language as the transcript."
        if self.language:
            name = LANGUAGE_NAMES.get(self.language, self.language)
            rule += f" (The recording is expected to be in {name}.)"
        return rule


def _cached(path: Path, compute) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    text = compute()
    path.write_text(text, encoding="utf-8")
    return text


def _final_file(out_dir: Path, s: Settings) -> Path:
    if s.make_notes:
        return out_dir / "notes.md"
    if s.raw_only:
        return out_dir / "transcript_raw.md"
    return out_dir / "transcript.md"


def _transcribe(client: OpenAI, src: Path, work: Path, s: Settings, console: Console) -> list[str]:
    done = work / "transcription.done"
    if done.exists():
        parts = [p.read_text(encoding="utf-8") for p in sorted(work.glob("raw_*.txt"))]
        console.print(f"  [dim]transcription cached ({len(parts)} chunks)[/dim]")
        return parts

    minutes = audio.duration_seconds(src) / 60
    chunks = audio.split_audio(src, work / "audio", s.chunk_minutes)
    console.print(f"  duration {minutes:.1f} min → {len(chunks)} chunk(s)")

    parts = []
    for i, chunk in enumerate(chunks):
        console.print(f"  [cyan]transcribing[/cyan] chunk {i + 1}/{len(chunks)}")
        parts.append(_cached(
            work / f"raw_{i:03d}.txt",
            lambda c=chunk: openrouter.transcribe(client, c, s.transcribe_model, s.language, s.prompt),
        ))
    done.touch()
    if not s.keep_audio:
        shutil.rmtree(work / "audio", ignore_errors=True)
    return parts


def process_recording(
    client: OpenAI, src: Path, out_dir: Path, s: Settings, console: Console
) -> Path:
    if _final_file(out_dir, s).exists() and not s.force:
        console.print("  [dim]already processed, skipping (use --force to redo)[/dim]")
        return out_dir

    work = out_dir / ".work"
    if s.force and work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    # 1. transcription
    raw_parts = _transcribe(client, src, work, s, console)
    raw_text = "\n\n".join(p for p in raw_parts if p)
    (out_dir / "transcript_raw.md").write_text(f"# {src.stem}\n\n{raw_text}\n", encoding="utf-8")

    if not raw_text.strip():
        console.print("  [yellow]empty transcript: no speech detected[/yellow]")
        return out_dir

    # 2. clean-up, one chunk at a time with a bit of context from the previous one
    text = raw_text
    if not s.raw_only:
        corrected_parts = []
        tail = ""
        for i, part in enumerate(raw_parts):
            if not part:
                continue
            console.print(f"  [magenta]cleaning up[/magenta] chunk {i + 1}/{len(raw_parts)}")
            fixed = _cached(
                work / f"corrected_{i:03d}.txt",
                lambda p=part, t=tail: openrouter.correct(client, s.llm_model, p, t, s.language_rule),
            )
            corrected_parts.append(fixed)
            tail = fixed[-600:]
        text = "\n\n".join(corrected_parts)
        (out_dir / "transcript.md").write_text(f"# {src.stem}\n\n{text}\n", encoding="utf-8")

    # 3. notes (opt-in)
    if s.make_notes:
        console.print("  [green]generating notes[/green]")
        notes = openrouter.make_notes(client, s.llm_model, text, src.name, s.language_rule)
        (out_dir / "notes.md").write_text(notes + "\n", encoding="utf-8")

    return out_dir
