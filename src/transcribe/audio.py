"""Finding recordings and splitting them into chunks with ffmpeg."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus",
    ".webm", ".wma", ".aiff", ".aif", ".amr",
    # video: only the audio track is extracted
    ".mp4", ".mov", ".mkv", ".m4v", ".avi",
}


def find_recordings(directory: Path, recursive: bool, exclude: Path | None = None) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    files = []
    for p in sorted(directory.glob(pattern)):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        if p.name.startswith("."):
            continue
        if exclude is not None and exclude in p.parents:
            continue
        files.append(p)
    return files


def check_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise SystemExit(
                f"'{tool}' not found. Install ffmpeg first "
                "(macOS: brew install ffmpeg · Debian/Ubuntu: sudo apt install ffmpeg · "
                "Windows: winget install ffmpeg)"
            )


def duration_seconds(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, errors="replace", check=True,
    ).stdout.strip()
    return float(out) if out and out != "N/A" else 0.0


def chunk_seconds(chunk_minutes: float) -> int:
    """The chunk length ffmpeg is asked for, in whole seconds."""
    return int(chunk_minutes * 60)


# Silence detection, for cutting chunks between words rather than in the middle of one.
SILENCE_NOISE_DB = -30  # quieter than this counts as silence
SILENCE_MIN_SECONDS = 0.3
SEARCH_WINDOW_MAX_SECONDS = 30.0
SEARCH_WINDOW_FRACTION = 0.1  # of the chunk length


def detect_silences(path: Path) -> list[tuple[float, float]]:
    """(start, end) of every silence in the recording, from ffmpeg's silencedetect filter."""
    stderr = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
         "-af", f"silencedetect=noise={SILENCE_NOISE_DB}dB:d={SILENCE_MIN_SECONDS}",
         "-f", "null", "-"],
        capture_output=True, text=True, errors="replace", check=True,
    ).stderr
    silences: list[tuple[float, float]] = []
    start: float | None = None
    for kind, value in re.findall(r"silence_(start|end): (-?[\d.]+)", stderr):
        if kind == "start":
            start = max(0.0, float(value))
        elif start is not None:
            silences.append((start, float(value)))
            start = None
    if start is not None:  # silent until the end of the file
        silences.append((start, float("inf")))
    return silences


def search_window(chunk_length: float) -> float:
    return min(SEARCH_WINDOW_MAX_SECONDS, SEARCH_WINDOW_FRACTION * chunk_length)


def cut_times(
    duration: float, silences: Sequence[tuple[float, float]], chunk_length: float, window: float
) -> list[float]:
    """Where to cut the recording into chunks.

    Each target cut is one chunk length after the previous actual cut. The cut moves back
    to the middle of the silence closest to the target within `[target - window, target]`
    (only the part of a silence inside that window counts), or stays at the target if
    there is none. Looking back only means no chunk is ever longer than `chunk_length`.
    """
    if chunk_length <= 0:
        return []
    cuts: list[float] = []
    previous = 0.0
    while previous + chunk_length < duration:
        target = previous + chunk_length
        low = max(previous, target - window)
        best: float | None = None
        for start, end in silences:
            start, end = max(start, low), min(end, target)
            if start > end:
                continue
            middle = (start + end) / 2
            if best is None or target - middle < target - best:
                best = middle
        cut = best if best is not None and best > previous else target
        cuts.append(cut)
        previous = cut
    return cuts


def split_audio(path: Path, chunk_dir: Path, chunk_minutes: float) -> list[Path]:
    """Convert to 16 kHz mono mp3 (~0.5 MB/min) and split into chunks in `chunk_dir`.

    Chunks stay under OpenRouter's 25 MB multipart upload limit and under
    providers' 60 s request timeout. Cuts fall on silences where possible (see `cut_times`).

    The split is written to a temporary folder that is renamed to `chunk_dir` only once
    ffmpeg has finished, so an existing `chunk_dir` always holds a complete split and an
    interrupted one is redone from scratch.
    """
    if chunk_dir.is_dir():
        return sorted(chunk_dir.glob("chunk_*.mp3"))

    length = chunk_seconds(chunk_minutes)
    cuts = cut_times(duration_seconds(path), detect_silences(path), length, search_window(length))
    segmenting = (["-segment_times", ",".join(f"{t:.3f}" for t in cuts)] if cuts
                  else ["-segment_time", str(length)])

    tmp_dir = chunk_dir.with_name(chunk_dir.name + ".tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    # ffmpeg's messages are captured, not left to the terminal, where they would garble the
    # spinner shown meanwhile; they are part of the error when it fails.
    done = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k",
         "-f", "segment", *segmenting, "-reset_timestamps", "1",
         str(tmp_dir / "chunk_%03d.mp3")],
        capture_output=True, text=True, errors="replace",
    )
    if done.returncode != 0:
        # The cause is often a line or two before ffmpeg's closing "Conversion failed!".
        detail = " / ".join(done.stderr.strip().splitlines()[-3:]) or f"exit code {done.returncode}"
        raise RuntimeError(f"ffmpeg could not split {path.name}: {detail}")
    if not any(tmp_dir.glob("chunk_*.mp3")):
        raise RuntimeError(f"ffmpeg produced no audio chunks for {path.name}")
    tmp_dir.rename(chunk_dir)
    return sorted(chunk_dir.glob("chunk_*.mp3"))
