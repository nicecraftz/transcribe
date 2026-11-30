"""CLI: transcribe every recording in a folder using OpenRouter."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.markup import escape

from . import audio, openrouter, prompts
from .costs import Costs
from .pipeline import Settings, Step, output_folders, plan_recording, process_recording
from .progress import Timings, clock, report_retries

DEFAULT_TRANSCRIBE_MODEL = "microsoft/mai-transcribe-2"
DEFAULT_LLM_MODEL = "tencent/hy4-flash"
DEFAULT_JOBS = 4


def _default_jobs() -> int | None:
    value = os.getenv("TRANSCRIBE_JOBS")
    if value is None:
        return DEFAULT_JOBS
    try:
        return int(value)
    except ValueError:
        return None  # reported as an error after parsing


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def config_dir() -> Path:
    """User-level config folder: $XDG_CONFIG_HOME/transcribe (default ~/.config/transcribe)."""
    base = os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "transcribe"


def config_file() -> Path:
    return config_dir() / ".env"


def prompts_dir() -> Path:
    """Where users put files that replace the built-in prompts (see prompts.OVERRIDE_FILES)."""
    return config_dir() / "prompts"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="transcribe",
        description="Transcribe the recordings in a folder, clean up the text and optionally generate notes.",
    )
    p.add_argument("folder", type=Path, help="folder containing the recordings")
    p.add_argument("-o", "--output", type=Path,
                   help="output folder (default: <folder>/transcripts)")
    p.add_argument("-r", "--recursive", action="store_true", help="also search subfolders")
    p.add_argument("-l", "--language", default=os.getenv("TRANSCRIBE_LANGUAGE", "auto"),
                   help="ISO-639-1 language code of the audio, e.g. en, it (default: auto-detect)")
    p.add_argument("-p", "--prompt",
                   help="hint for the transcription model: topic, technical terms, proper names")
    p.add_argument("-n", "--notes", action="store_true",
                   help="also generate structured Markdown notes (notes.md)")
    p.add_argument("--raw", action="store_true",
                   help="skip the LLM clean-up pass and keep only the raw transcript")
    p.add_argument("--chunk-minutes", type=float, default=10.0,
                   help="length of the chunks the audio is split into (default: 10)")
    p.add_argument("--transcribe-model",
                   default=os.getenv("TRANSCRIBE_MODEL", DEFAULT_TRANSCRIBE_MODEL),
                   help=f"speech-to-text model (default: {DEFAULT_TRANSCRIBE_MODEL})")
    p.add_argument("--llm-model", default=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
                   help=f"model for clean-up and notes (default: {DEFAULT_LLM_MODEL})")
    p.add_argument("--cleanup-reasoning", action="store_true", default=_env_flag("CLEANUP_REASONING"),
                   help="leave the model's reasoning on for clean-up (default: off, which is much "
                        "faster and cheaper; or CLEANUP_REASONING=on)")
    p.add_argument("--redo", choices=[step.key for step in Step], metavar="STEP",
                   help="redo STEP and the steps after it for every recording, keeping earlier steps "
                        "cached: transcription, cleanup or notes")
    p.add_argument("--force", action="store_true",
                   help="redo everything, even for recordings that are already done "
                        "(the same as --redo transcription)")
    p.add_argument("-j", "--jobs", type=int, default=_default_jobs(),
                   help=f"chunks transcribed at the same time (default: {DEFAULT_JOBS}, or TRANSCRIBE_JOBS)")
    p.add_argument("--dry-run", action="store_true",
                   help="list what a run would do (recordings, durations, chunks, skips) "
                        "without calling the API or writing anything")
    p.add_argument("--keep-audio", action="store_true",
                   help="don't delete the temporary audio chunks")
    args = p.parse_args(argv)
    if args.jobs is None or args.jobs < 1:
        p.error("--jobs (or TRANSCRIBE_JOBS) must be a whole number of at least 1")
    if args.redo and args.force:
        p.error("--redo and --force can't be used together (--force is --redo transcription)")
    if args.redo == Step.CLEANUP.key and args.raw:
        p.error("--redo cleanup has nothing to redo with --raw, which skips the clean-up")
    if args.redo == Step.NOTES.key and not args.notes:
        p.error("--redo notes needs --notes")
    return args


def _dry_run(
    recordings: list[Path], folders: dict[Path, Path], src_dir: Path, settings: Settings, console: Console
) -> None:
    """Show what a run would do, using the same decisions as a real run. Calls no API, writes nothing."""
    console.print(f"[bold]Dry run:[/bold] {len(recordings)} recording(s) in {escape(str(src_dir))}"
                  " (nothing is sent or written)\n")
    chunk_length = audio.chunk_seconds(settings.chunk_minutes)
    to_process = to_skip = chunks_total = 0
    seconds_total = 0.0
    for rec in recordings:
        rel = rec.relative_to(src_dir)
        plan = plan_recording(folders[rec], settings)
        try:
            seconds = audio.duration_seconds(rec)
        except (subprocess.CalledProcessError, ValueError):
            console.print(f"  {escape(str(rel))}  [red]can't read duration[/red]")
            continue
        chunks = max(1, math.ceil(seconds / chunk_length)) if chunk_length > 0 else 1
        seconds_total += seconds
        if plan.skip:
            to_skip += 1
            status = "[dim]skip: already processed[/dim]"
        else:
            to_process += 1
            chunks_total += chunks
            status = "[green]process[/green]"
            if plan.redo_from is not None and (folders[rec] / ".work").is_dir():
                status = f"[yellow]redo from {plan.redo_from.label}[/yellow] ({plan.reason})"
        console.print(f"  {escape(str(rel))}  {clock(seconds)}  ~{chunks} chunk(s)  {status}")
    console.print(
        f"\n{len(recordings)} recording(s): {to_process} to process, {to_skip} to skip · "
        f"{seconds_total / 60:.1f} min of audio · ~{chunks_total} chunk(s) to process"
    )


def main(argv: list[str] | None = None) -> None:
    # Already-set environment variables win, then ./.env, then the user config file.
    load_dotenv(find_dotenv(usecwd=True))
    load_dotenv(config_file())
    args = _parse_args(argv)
    console = Console()

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key and not args.dry_run:
        sys.exit(
            "OPENROUTER_API_KEY is not set. Get a key at https://openrouter.ai/keys and either export it\n"
            f"or save it in {config_file()}:\n\n"
            f"  mkdir -p {config_file().parent}\n"
            f"  echo 'OPENROUTER_API_KEY=sk-or-v1-...' > {config_file()}"
        )

    src_dir = args.folder.expanduser().resolve()
    if not src_dir.is_dir():
        sys.exit(f"Folder not found: {src_dir}")
    out_root = args.output.expanduser().resolve() if args.output else src_dir / "transcripts"

    audio.check_ffmpeg()
    recordings = audio.find_recordings(src_dir, args.recursive, exclude=out_root)
    if not recordings:
        sys.exit(f"No recordings found in {src_dir}")
    folders = output_folders(recordings, src_dir, out_root)

    used, overrides, empty = prompts.load_overrides(prompts_dir())
    for path in empty:
        console.print(f"[yellow]{escape(str(path))} is empty: using the built-in prompt instead[/yellow]")
    for step, path in used.items():
        console.print(f"using custom {'clean-up' if step == 'cleanup' else step} prompt: {path}")

    settings = Settings(
        transcribe_model=args.transcribe_model,
        llm_model=args.llm_model,
        language=None if args.language == "auto" else args.language,
        prompt=args.prompt,
        chunk_minutes=args.chunk_minutes,
        raw_only=args.raw,
        make_notes=args.notes,
        redo=Step.TRANSCRIPTION if args.force else Step[args.redo.upper()] if args.redo else None,
        keep_audio=args.keep_audio,
        jobs=args.jobs,
        cleanup_reasoning=args.cleanup_reasoning,
        prompt_overrides=overrides,
    )
    if args.dry_run:
        _dry_run(recordings, folders, src_dir, settings, console)
        return
    client = openrouter.make_client(api_key)

    console.print(f"[bold]{len(recordings)} recording(s)[/bold] in {escape(str(src_dir))}")
    console.print(f"transcription: {settings.transcribe_model}  ·  llm: {settings.llm_model}"
                  f"  ·  notes: {'on' if settings.make_notes else 'off'}")
    console.print(f"output: {escape(str(out_root))}\n")

    started = time.monotonic()
    with report_retries(console):
        failed, total = _process_all(client, recordings, folders, src_dir, settings, console)

    console.print(f"total cost {total.describe()}")
    console.print(f"total time {clock(time.monotonic() - started)}")

    if failed:
        console.print(f"[red]{len(failed)} file(s) failed:[/red] " + escape(", ".join(map(str, failed))))
        console.print("Run the command again to retry: completed steps are not repeated.")
        sys.exit(1)
    console.print("[bold green]Done.[/bold green]")


def _process_all(
    client: OpenAI, recordings: list[Path], folders: dict[Path, Path], src_dir: Path, settings: Settings,
    console: Console,
) -> tuple[list[Path], Costs]:
    """Process every recording, carrying on past the ones that fail. Returns those and the run's cost."""
    failed = []
    total = Costs()
    for n, rec in enumerate(recordings, 1):
        rel = rec.relative_to(src_dir)
        console.print(f"[bold]({n}/{len(recordings)}) {escape(str(rel))}[/bold]")
        costs, timings = Costs(), Timings()
        try:
            out = process_recording(client, rec, folders[rec], settings, console, costs, timings)
            if costs.calls:
                console.print(f"  cost {costs.describe()}")
            if timings.seconds:
                console.print(f"  time {timings.describe()}")
            console.print(f"  [green]✓[/green] {escape(str(out))}\n")
        except KeyboardInterrupt:
            if settings.redo is not None:
                console.print("\n[yellow]Interrupted. To resume, run the same command again "
                              "without --redo/--force (with it, finished work would be redone).[/yellow]")
            else:
                console.print("\n[yellow]Interrupted. Run the same command again to resume.[/yellow]")
            sys.exit(130)
        except Exception as e:  # one broken file shouldn't stop the others
            if costs.calls:
                console.print(f"  cost {costs.describe()}")
            if timings.seconds:
                console.print(f"  time {timings.describe()}")
            # Error text and file names are printed as they are, not read as rich markup: ffmpeg's
            # messages, for one, open with tags like `[in#0 @ 0x…]`.
            console.print(f"  [red]✗ error:[/red] {escape(str(e))}\n")
            failed.append(rel)
        finally:
            total.add_all(costs)  # calls made before a failure were still billed
    return failed, total
