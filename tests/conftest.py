from __future__ import annotations

import socket
import subprocess
from pathlib import Path

import pytest
from fakes import FakeClient

import transcribe
from transcribe import openrouter

# 0.05 min = 3 s chunks, so the 7 s test recording splits into 3 chunks (3 s, 3 s, 1 s).
TEST_CHUNK_MINUTES = "0.05"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Keep the developer's .env files and config out of the tests."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("COLUMNS", "200")  # rich wraps output at 80 columns when it isn't a terminal
    for var in ("TRANSCRIBE_MODEL", "LLM_MODEL", "TRANSCRIBE_LANGUAGE", "CLEANUP_REASONING"):
        monkeypatch.delenv(var, raising=False)
    # Which models refused to turn reasoning off is remembered for the run: start each test clean.
    monkeypatch.setattr(openrouter, "_reasoning_required", set())


def make_audio(path: Path, seconds: float = 7.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", str(path)],
        check=True,
    )
    return path


@pytest.fixture(scope="session")
def sample_audio(tmp_path_factory) -> Path:
    return make_audio(tmp_path_factory.mktemp("audio") / "sample.mp3")


@pytest.fixture
def recordings(tmp_path, sample_audio) -> Path:
    """An input folder with one 7 s recording, `lecture.mp3`."""
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "lecture.mp3").write_bytes(sample_audio.read_bytes())
    return folder


@pytest.fixture
def run(monkeypatch, recordings):
    """Run the CLI against the `recordings` folder with a fake client. Returns the exit code."""

    def _run(client: FakeClient, *args: str) -> int:
        monkeypatch.setattr(openrouter, "make_client", lambda api_key: client)
        try:
            transcribe.main([str(recordings), "--chunk-minutes", TEST_CHUNK_MINUTES, *args])
        except SystemExit as e:
            return e.code if isinstance(e.code, int) else 1
        return 0

    return _run


@pytest.fixture
def out(recordings) -> Path:
    """The output folder of `lecture.mp3`."""
    return recordings / "transcripts" / "lecture"
