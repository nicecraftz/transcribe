"""Finding recordings and splitting them into chunks with ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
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
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out) if out and out != "N/A" else 0.0


def split_audio(path: Path, work_dir: Path, chunk_minutes: float) -> list[Path]:
    """Convert to 16 kHz mono mp3 (~0.5 MB/min) and split into chunks.

    Chunks stay under OpenRouter's 25 MB multipart upload limit and under
    providers' 60 s request timeout.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(work_dir.glob("chunk_*.mp3"))
    if existing:
        return existing

    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k",
         "-f", "segment", "-segment_time", str(int(chunk_minutes * 60)),
         "-reset_timestamps", "1",
         str(work_dir / "chunk_%03d.mp3")],
        check=True,
    )
    chunks = sorted(work_dir.glob("chunk_*.mp3"))
    if not chunks:
        raise RuntimeError(f"ffmpeg produced no audio chunks for {path.name}")
    return chunks
