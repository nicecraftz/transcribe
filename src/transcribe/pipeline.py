"""Pipeline: audio → chunks → transcription → clean-up → (optional) notes.

Every step saves its result in `<output>/<name>/.work/`, so if something is
interrupted (rate limit, network) running the command again resumes where it
stopped without paying for the transcription twice. It also means you can run
once without `--notes` and later add `--notes`: only the notes get generated.

`.work/manifest.json` records the settings each step's cached result was made with.
When a setting changes, that step and every step after it are redone; earlier steps
stay cached.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

from openai import OpenAI
from rich.console import Console
from rich.markup import escape

from . import audio, openrouter, prompts, subtitles, timestamps
from .costs import Costs
from .parallel import run_parallel
from .progress import ChunkProgress, Spinner, Timings, clock

LANGUAGE_NAMES = {
    "ar": "Arabic", "de": "German", "en": "English", "es": "Spanish", "fr": "French",
    "hi": "Hindi", "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
    "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "sv": "Swedish", "tr": "Turkish",
    "uk": "Ukrainian", "zh": "Chinese",
}


class Step(IntEnum):
    """The cached steps, in pipeline order. Redoing a step redoes every step after it."""

    TRANSCRIPTION = 0
    CLEANUP = 1
    NOTES = 2

    @property
    def key(self) -> str:
        return ("transcription", "cleanup", "notes")[self]

    @property
    def label(self) -> str:
        return ("transcription", "clean-up", "notes")[self]


@dataclass
class Settings:
    transcribe_model: str
    llm_model: str
    language: str | None
    prompt: str | None
    chunk_minutes: float
    raw_only: bool
    make_notes: bool
    keep_audio: bool
    redo: Step | None = None  # --redo STEP (--force is --redo transcription)
    jobs: int = 1  # chunks transcribed (and cleaned up) at the same time
    cleanup_reasoning: bool = False  # leave the model's reasoning on for clean-up
    # The user's replacements for the system prompts (see prompts.load_overrides), by step
    prompt_overrides: dict[str, str] = field(default_factory=dict)

    @property
    def language_rule(self) -> str:
        """Instruction telling the LLM to answer in the transcript's own language."""
        rule = "Write in the same language as the transcript."
        if self.language:
            name = LANGUAGE_NAMES.get(self.language, self.language)
            rule += f" (The recording is expected to be in {name}.)"
        return rule

    def cleanup_system(self) -> str:
        if (template := self.prompt_overrides.get("cleanup")) is not None:
            return prompts.fill(template, self.language_rule)
        return prompts.correction_system(self.language_rule)

    def notes_system(self) -> str:
        if (template := self.prompt_overrides.get("notes")) is not None:
            return prompts.fill(template, self.language_rule)
        return prompts.notes_system(self.language_rule)

    def enabled(self, step: Step) -> bool:
        if step is Step.CLEANUP:
            return not self.raw_only
        if step is Step.NOTES:
            return self.make_notes
        return True


# --- settings fingerprints ---------------------------------------------------------

def _digest(*texts: str) -> str:
    return hashlib.sha256("\x00".join(texts).encode()).hexdigest()[:16]


def fingerprints(s: Settings) -> dict[Step, dict[str, str | None]]:
    """Everything that goes into each step's result, other than the output of earlier steps."""
    return {
        Step.TRANSCRIPTION: {
            "model": s.transcribe_model,
            "language": s.language,
            "prompt": s.prompt,
            "chunk minutes": repr(s.chunk_minutes),
        },
        Step.CLEANUP: {
            "model": s.llm_model,
            "reasoning": "on" if s.cleanup_reasoning else "off",
            "prompt": _digest(
                s.cleanup_system(),
                prompts.correction_user("{text}", ""),
                prompts.correction_user("{text}", "{previous}"),
            ),
        },
        Step.NOTES: {
            "model": s.llm_model,
            "prompt": _digest(
                s.notes_system(), prompts.notes_user("{text}", "{title}"),
                prompts.NOTES_TIMESTAMPS,
            ),
            "source": "raw transcript" if s.raw_only else "cleaned transcript",
        },
    }


def _read_manifest(work: Path) -> dict[str, dict] | None:
    try:
        return json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file and a rename, so `path` is either complete or absent."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_manifest(work: Path, manifest: dict[str, dict]) -> None:
    write_atomic(work / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")


# --- deciding what a run does -----------------------------------------------------

@dataclass
class Plan:
    """What processing a recording will do. Computing it never writes anything."""

    skip: bool
    redo_from: Step | None = None  # cached results from this step onward are discarded
    reason: str | None = None


def _final_file(out_dir: Path, s: Settings) -> Path:
    if s.make_notes:
        return out_dir / "notes.md"
    if s.raw_only:
        return out_dir / "transcript_raw.md"
    return out_dir / "transcript.md"


def plan_recording(out_dir: Path, s: Settings) -> Plan:
    plan = _plan_from_settings(out_dir, s)
    if s.redo is not None and (plan.redo_from is None or s.redo < plan.redo_from):
        return Plan(skip=False, redo_from=s.redo, reason=f"--redo {s.redo.key}")
    return plan


def _plan_from_settings(out_dir: Path, s: Settings) -> Plan:
    manifest = _read_manifest(out_dir / ".work")
    if manifest is None:
        # No manifest: a fresh recording, or a work folder from before manifests existed,
        # whose cached results are trusted as they are (see `_adopt_legacy`).
        return Plan(skip=_final_file(out_dir, s).exists())

    current = fingerprints(s)
    missing = False
    for step in Step:
        if not s.enabled(step):
            continue
        stored = manifest.get(step.key)
        if stored is None:
            missing = True
            continue
        changed = [k for k in current[step] if stored.get(k) != current[step][k]]
        if changed:
            return Plan(
                skip=False, redo_from=step,
                reason=f"{step.label} settings changed ({', '.join(changed)})",
            )
    return Plan(skip=_final_file(out_dir, s).exists() and not missing)


def _invalidate(work: Path, step: Step, s: Settings) -> None:
    """Delete the results of `step` and of every step after it: cached in `work`, and the files made
    next to it by the steps this run will make again. Otherwise a redo that fails would leave the old
    files, which `plan_recording` would then take for the new ones. The files of steps this run
    leaves out are kept: nothing would replace them."""
    outputs = {
        Step.TRANSCRIPTION: ["transcript_raw.md", "transcript.srt", "transcript.vtt"],
        Step.CLEANUP: ["transcript.md"],
        Step.NOTES: ["notes.md"],
    }
    for later, names in outputs.items():
        if later >= step and s.enabled(later):
            for name in names:
                (work.parent / name).unlink(missing_ok=True)
    if step is Step.TRANSCRIPTION:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        return
    patterns = ["notes.md*"]
    if step is Step.CLEANUP:
        patterns.append("corrected_*")
    for pattern in patterns:
        for f in work.glob(pattern):
            f.unlink()


def _adopt_legacy(work: Path, out_dir: Path, s: Settings) -> dict[str, dict]:
    """Record a manifest for a work folder made before manifests existed.

    Its cached results are trusted as they are and recorded as made with the current
    settings. Notes were not cached back then, so an existing `notes.md` becomes the cache.
    """
    current = fingerprints(s)
    manifest: dict[str, dict] = {}
    if (work / "transcription.done").exists():
        manifest[Step.TRANSCRIPTION.key] = current[Step.TRANSCRIPTION]
        if any(work.glob("corrected_*.txt")):
            manifest[Step.CLEANUP.key] = current[Step.CLEANUP]
        notes = out_dir / "notes.md"
        if s.make_notes and notes.exists():
            write_atomic(work / "notes.md", notes.read_text(encoding="utf-8").rstrip("\n"))
            manifest[Step.NOTES.key] = current[Step.NOTES]
    return manifest


# --- the steps ----------------------------------------------------------------------

def _cached(path: Path, compute) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    text = compute()
    write_atomic(path, text)
    return text


def _transcribe(
    client: OpenAI, src: Path, work: Path, s: Settings, console: Console, costs: Costs, timings: Timings
) -> list[str]:
    done = work / "transcription.done"
    if done.exists():
        parts = [p.read_text(encoding="utf-8") for p in sorted(work.glob("raw_*.txt"))]
        console.print(f"  [dim]transcription cached ({len(parts)} chunks)[/dim]")
        return parts
    with timings.step(Step.TRANSCRIPTION.label):
        parts = _transcribe_chunks(client, src, work, s, console, costs)
    done.touch()  # before the chunks go, so a split is never redone for a finished transcription
    if not s.keep_audio:
        shutil.rmtree(work / "chunks", ignore_errors=True)
    return parts


def _transcribe_chunks(
    client: OpenAI, src: Path, work: Path, s: Settings, console: Console, costs: Costs
) -> list[str]:
    # Versions before the split became atomic used `audio/`, which may hold a partial split.
    shutil.rmtree(work / "audio", ignore_errors=True)
    minutes = audio.duration_seconds(src) / 60
    with Spinner(console, "splitting audio", log=False):
        chunks = audio.split_audio(src, work / "chunks", s.chunk_minutes)
    console.print(f"  duration {minutes:.1f} min → {len(chunks)} chunk(s)")

    # Measured, not i × chunk length: real chunk lengths drift by a few milliseconds.
    offsets = subtitles.chunk_offsets([audio.duration_seconds(c) for c in chunks])

    def cache_file(i: int) -> Path:
        return work / f"raw_{i:03d}.txt"

    todo = [i for i in range(len(chunks)) if not cache_file(i).exists()]
    if len(todo) < len(chunks):
        console.print(f"  [dim]{len(chunks) - len(todo)} chunk(s) already transcribed[/dim]")

    def transcribe_chunk(i: int) -> str:
        result = openrouter.transcribe(client, chunks[i], s.transcribe_model, s.language, s.prompt)
        costs.add(result.cost)
        if result.words is not None:
            # Written before the text: a chunk counts as cached once its text exists.
            words = [w.shifted(offsets[i]).to_json() for w in result.words]
            write_atomic(_words_file(work, i), json.dumps(words))
        write_atomic(cache_file(i), result.text)
        return result.text

    if todo:
        with ChunkProgress(
            console, "transcribing", len(chunks), cached=len(chunks) - len(todo), jobs=s.jobs
        ) as bar:
            run_parallel(
                [lambda i=i: transcribe_chunk(i) for i in todo],
                s.jobs,
                on_done=lambda n: bar.advance(
                    f"  [cyan]transcribed[/cyan] chunk {todo[n] + 1}/{len(chunks)}"
                ),
            )
        console.print(f"  [cyan]✓ transcribed[/cyan] {_chunks(len(todo))} in {clock(bar.elapsed)}")
    return [cache_file(i).read_text(encoding="utf-8") for i in range(len(chunks))]


def _words_file(work: Path, i: int) -> Path:
    return work / f"words_{i:03d}.json"


def load_word_timings(work: Path, n_chunks: int) -> list[list[subtitles.WordTiming] | None]:
    """Each chunk's word timings, relative to the recording, or None where none were cached."""
    result: list[list[subtitles.WordTiming] | None] = []
    for i in range(n_chunks):
        try:
            data = json.loads(_words_file(work, i).read_text(encoding="utf-8"))
        except FileNotFoundError:
            result.append(None)
            continue
        result.append([subtitles.WordTiming.from_json(d) for d in data])
    return result


def _write_subtitles(work: Path, out_dir: Path, raw_parts: list[str], console: Console) -> None:
    timings = load_word_timings(work, len(raw_parts))
    missing = sum(1 for text, words in zip(raw_parts, timings, strict=True) if text.strip() and words is None)
    if missing:
        console.print(
            f"  [yellow]subtitles skipped: {missing} chunk(s) have no word timings (the model didn't "
            "return them, or an older version transcribed them). --redo transcription re-transcribes."
            "[/yellow]"
        )
        return
    words = [w for chunk in timings if chunk for w in chunk]
    if not words:
        return
    cues = subtitles.build_cues(words)
    write_atomic(out_dir / "transcript.srt", subtitles.to_srt(cues))
    write_atomic(out_dir / "transcript.vtt", subtitles.to_vtt(cues))


def _notes_input(
    work: Path, raw_parts: list[str], cleaned_by_chunk: dict[int, str], text: str, s: Settings
) -> tuple[str, bool]:
    """The transcript to make notes from, with [mm:ss] markers when every chunk has word timings."""
    timings = load_word_timings(work, len(raw_parts))
    if any(part.strip() and words is None for part, words in zip(raw_parts, timings, strict=True)):
        return text, False
    if s.raw_only:
        return timestamps.mark_raw([w for words in timings if words for w in words]), True
    return timestamps.mark_cleaned(
        [(cleaned, timings[i] or []) for i, cleaned in sorted(cleaned_by_chunk.items())]
    ), True


def _redo_message(plan: Plan, s: Settings) -> str:
    steps = [step.label for step in Step if step >= plan.redo_from and s.enabled(step)]
    listed = " and ".join(steps) if len(steps) < 3 else ", ".join(steps[:-1]) + " and " + steps[-1]
    return f"  [yellow]{plan.reason}: redoing {listed}[/yellow]"


def _priced(costs: Costs, result: openrouter.ChatResult) -> str:
    costs.add(result.cost)
    for _ in range(result.interrupted):  # billed for what they generated, at a cost never reported
        costs.add(None)
    return result.text


# Clean-up should only correct the text. Removing fillers and false starts shrinks it a
# little; much more than that means the model summarized or cut content.
MIN_CLEANUP_RATIO = 0.75
MIN_CHECKED_CHARS = 500  # below this, the ratio says nothing


def cleanup_ratio(raw: str, cleaned: str) -> float | None:
    """Length of the cleaned chunk relative to the raw chunk, or None if the chunk is too short to judge."""
    raw_len = len(raw.strip())
    if raw_len < MIN_CHECKED_CHARS:
        return None
    return len(cleaned.strip()) / raw_len


def _too_short(raw: str, cleaned: str) -> bool:
    ratio = cleanup_ratio(raw, cleaned)
    return ratio is not None and ratio < MIN_CLEANUP_RATIO


CONTEXT_CHARS = 600  # how much of the previous chunk's raw text each clean-up call sees


def _clean_up(
    client: OpenAI, raw_parts: list[str], work: Path, s: Settings, console: Console, costs: Costs,
    recording: str, timings: Timings,
) -> dict[int, str]:
    """Clean up every non-empty chunk, up to `s.jobs` at a time, and return them by chunk index.

    Each chunk's context is the end of the previous chunk's *raw* text, so no chunk waits for
    another, and the result doesn't depend on how many jobs ran. A suspiciously short result
    is retried once; one that stays short is kept, with a warning (repeated on cached runs).
    """
    indexes = [i for i, part in enumerate(raw_parts) if part]
    context, previous = {}, ""
    for i in indexes:
        context[i] = previous[-CONTEXT_CHARS:]
        previous = raw_parts[i]

    def cache_file(i: int) -> Path:
        return work / f"corrected_{i:03d}.txt"

    todo = [i for i in indexes if not cache_file(i).exists()]
    if not todo:
        console.print(f"  [dim]clean-up cached ({len(indexes)} chunks)[/dim]")
    elif len(todo) < len(indexes):
        console.print(f"  [dim]{len(indexes) - len(todo)} chunk(s) already cleaned up[/dim]")

    def clean_up_chunk(i: int) -> str:
        def attempt() -> openrouter.ChatResult:
            result = openrouter.correct(
                client, s.llm_model, raw_parts[i], context[i], s.cleanup_system(), s.cleanup_reasoning,
            )
            _priced(costs, result)
            return result

        results = [attempt()]
        if results[0].cut_off or _too_short(raw_parts[i], results[0].text):
            results.append(attempt())
        # A text cut off partway has lost its end: never keep one.
        whole = [r.text for r in results if not r.cut_off]
        if not whole:
            causes = " and then ".join(dict.fromkeys(r.why_cut_off(s.llm_model) for r in results))
            at_limit = any(r.finish_reason == "length" for r in results)
            advice = ("Try a shorter --chunk-minutes, or a model with a longer output." if at_limit
                      else "Run again to retry, or use another model.")
            raise RuntimeError(
                f"the clean-up of chunk {i + 1}/{len(raw_parts)} was cut off {causes}, twice. {advice}"
            )
        cleaned = max(whole, key=lambda t: len(t.strip()))
        write_atomic(cache_file(i), cleaned)
        return cleaned

    if todo:
        with (
            timings.step(Step.CLEANUP.label),
            # Over all the chunks, like the per-chunk lines: silent ones have nothing to clean up.
            ChunkProgress(
                console, "cleaning up", len(raw_parts), cached=len(raw_parts) - len(todo), jobs=s.jobs
            ) as bar,
        ):
            run_parallel(
                [lambda i=i: clean_up_chunk(i) for i in todo],
                s.jobs,
                on_done=lambda n: bar.advance(
                    f"  [magenta]cleaned up[/magenta] chunk {todo[n] + 1}/{len(raw_parts)}"
                ),
            )
        console.print(f"  [magenta]✓ cleaned up[/magenta] {_chunks(len(todo))} in {clock(bar.elapsed)}")
    cleaned = {i: cache_file(i).read_text(encoding="utf-8") for i in indexes}
    for i in indexes:
        if _too_short(raw_parts[i], cleaned[i]):
            console.print(
                f"  [yellow]⚠ {escape(recording)} chunk {i + 1}/{len(raw_parts)}: clean-up kept "
                f"{cleanup_ratio(raw_parts[i], cleaned[i]):.0%} of the text — check transcript.md[/yellow]"
            )
    return cleaned


def _chunks(n: int) -> str:
    return f"{n} chunk{'s' if n != 1 else ''}"


def _make_notes(
    client: OpenAI, text: str, title: str, timed: bool, s: Settings, console: Console, costs: Costs,
    work: Path,
) -> str:
    """One streamed call, shown as a spinner that says whether the model is thinking or writing.

    Notes cut off partway (at the model's output limit, say) are an error, so they are never cached
    as if whole: what arrived is kept in `notes.md.partial`, and a new run makes them again.
    """
    # Where the current attempt's time went, by what the model was doing ("waiting" until its
    # first words), and since when it has been doing it. `began`: when the attempt began, later than
    # 0 after a stream was cut off and retried.
    spent: dict[str, float] = {}
    doing_now, since, began = "waiting", 0.0, 0.0
    retries = 0

    partial = work / "notes.md.partial"
    partial.unlink(missing_ok=True)  # from an earlier run, whose notes were cut off: out of date now

    spinner = Spinner(console, "[green]generating notes[/green]")
    spinner.status = "waiting for the model"
    with spinner:
        def on_progress(doing: str, chars: int) -> None:
            nonlocal doing_now, since, began, retries
            now = spinner.elapsed
            if doing == "retrying":  # the stream was cut off: wait a moment, then start over
                retries += 1
                spinner.status = f"retrying ({retries})"
                return
            if doing == "restarting":  # the answer starts over, now
                spent.clear()
                doing_now, since, began = "waiting", now, now
                spinner.status = "waiting for the model"
                return
            if doing != doing_now:
                spent[doing_now] = spent.get(doing_now, 0.0) + now - since
                doing_now, since = doing, now
            # About 4 characters per token: enough to see that the answer keeps coming.
            spinner.status = f"{doing}… ~{_thousands(chars / 4)} tokens"

        try:
            result = openrouter.make_notes(
                client, s.llm_model, text, title, s.notes_system(), timestamps=timed, on_progress=on_progress,
            )
        except openrouter.StreamFailed as e:
            for _ in range(e.interrupted):  # billed for what they generated, at a cost never reported
                costs.add(None)
            raise
        notes = _priced(costs, result)
        elapsed = spinner.elapsed

    if result.cut_off:
        why = f"the notes were cut off {result.why_cut_off(s.llm_model)}"
        at_limit = result.finish_reason == "length"
        if not notes:
            raise RuntimeError(
                f"{why} before the model had written any. "
                + ("It was still thinking: use a model with a longer output, or one that thinks less."
                   if at_limit else "Run again to retry, or use another model.")
            )
        write_atomic(partial, notes)
        raise RuntimeError(f"{why}; what arrived is in {partial}. Run again to retry, or use "
                           + ("a model with a longer output." if at_limit else "another model."))

    if not notes:
        raise RuntimeError(f"{s.llm_model} answered with empty notes")
    # Where the time went; the parts add up to the total. Not worth a breakdown when it was all writing.
    spent[doing_now] = spent.get(doing_now, 0.0) + elapsed - since
    shown = [(name, spent[name]) for name in ("waiting", "thinking", "writing")
             if name in spent and (name != "waiting" or clock(spent[name]) != "0:00")]
    parts = [", ".join(f"{name} {clock(t)}" for name, t in shown)] if len(shown) > 1 else []
    if retries:
        parts.append(f"{retries} retr{'y' if retries == 1 else 'ies'}, {clock(began)} lost")
    split = f" ({'; '.join(parts)})" if parts else ""
    console.print(f"  [green]✓ notes[/green] in {clock(elapsed)}{split}")
    return notes


def _thousands(n: float) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else f"{n:.0f}"


def process_recording(
    client: OpenAI, src: Path, out_dir: Path, s: Settings, console: Console, costs: Costs | None = None,
    timings: Timings | None = None,
) -> Path:
    """Process one recording. The cost of every API call made is added to `costs`, and how long
    each step that did work took to `timings`."""
    costs = costs if costs is not None else Costs()
    timings = timings if timings is not None else Timings()
    plan = plan_recording(out_dir, s)
    work = out_dir / ".work"
    if plan.skip:
        if work.is_dir() and _read_manifest(work) is None:
            _write_manifest(work, _adopt_legacy(work, out_dir, s))
        console.print("  [dim]already processed, skipping (use --redo STEP to redo)[/dim]")
        return out_dir

    work.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest(work)
    if manifest is None:
        manifest = _adopt_legacy(work, out_dir, s)
    if plan.redo_from is not None:
        console.print(_redo_message(plan, s))
        _invalidate(work, plan.redo_from, s)
        manifest = {k: v for k, v in manifest.items() if Step[k.upper()] < plan.redo_from}
    # From here on, every cached result in `work` is made with the current settings.
    current = fingerprints(s)
    for step in Step:
        if s.enabled(step):
            manifest[step.key] = current[step]
    _write_manifest(work, manifest)

    # 1. transcription
    raw_parts = _transcribe(client, src, work, s, console, costs, timings)
    raw_text = "\n\n".join(p for p in raw_parts if p)
    write_atomic(out_dir / "transcript_raw.md", f"# {src.stem}\n\n{raw_text}\n")
    _write_subtitles(work, out_dir, raw_parts, console)

    if not raw_text.strip():
        console.print("  [yellow]empty transcript: no speech detected[/yellow]")
        return out_dir

    # 2. clean-up, chunks in parallel, each with the end of the previous raw chunk as context
    text = raw_text
    cleaned_by_chunk: dict[int, str] = {}
    if not s.raw_only:
        cleaned_by_chunk = _clean_up(client, raw_parts, work, s, console, costs, src.stem, timings)
        text = "\n\n".join(cleaned_by_chunk[i] for i in sorted(cleaned_by_chunk))
        write_atomic(out_dir / "transcript.md", f"# {src.stem}\n\n{text}\n")

    # 3. notes (opt-in)
    if s.make_notes:
        notes_text, timed = _notes_input(work, raw_parts, cleaned_by_chunk, text, s)

        def make_notes() -> str:
            with timings.step(Step.NOTES.label):
                return _make_notes(client, notes_text, src.name, timed, s, console, costs, work)

        notes = _cached(work / "notes.md", make_notes)
        write_atomic(out_dir / "notes.md", notes + "\n")

    return out_dir


def output_folders(recordings: list[Path], src_dir: Path, out_root: Path) -> dict[Path, Path]:
    """Map each recording to its own output folder.

    A recording's folder is named after the file without its extension (`lesson.mp3` →
    `lesson/`). When several recordings in the same folder share that name (`lesson.mp3`
    and `lesson.mp4`), each of them keeps its extension instead (`lesson.mp3/`,
    `lesson.mp4/`), so they never share an output or a cache. Names are compared ignoring
    case, because the default filesystems on macOS and Windows do.
    """
    def key(rec: Path, name: str) -> tuple[Path, str]:
        return rec.relative_to(src_dir).parent, name.casefold()

    stems: dict[tuple[Path, str], int] = {}
    for rec in recordings:
        stems[key(rec, rec.stem)] = stems.get(key(rec, rec.stem), 0) + 1

    folders: dict[Path, Path] = {}
    taken: dict[tuple[Path, str], Path] = {}
    for rec in recordings:
        name = rec.name if stems[key(rec, rec.stem)] > 1 else rec.stem
        if (other := taken.get(key(rec, name))) is not None:
            raise SystemExit(
                f"{other.relative_to(src_dir)} and {rec.relative_to(src_dir)} would share the output "
                f"folder '{name}'. Rename one of them."
            )
        taken[key(rec, name)] = rec
        folders[rec] = out_root / rec.relative_to(src_dir).parent / name
    return folders
