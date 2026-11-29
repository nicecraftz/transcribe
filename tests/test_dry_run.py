import subprocess

import pytest
from fakes import FakeClient

import transcribe
from transcribe import audio, openrouter


def snapshot(folder):
    return sorted((str(p.relative_to(folder)), p.stat().st_mtime_ns) for p in folder.rglob("*"))


@pytest.fixture
def no_client(monkeypatch):
    def refuse(api_key):
        raise AssertionError("--dry-run must not create an API client")

    monkeypatch.setattr(openrouter, "make_client", refuse)


def dry_run(recordings, *args):
    transcribe.main([str(recordings), "--dry-run", *args])


def test_dry_run_works_without_an_api_key_and_calls_nothing(recordings, monkeypatch, no_client, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY")

    dry_run(recordings, "--chunk-minutes", "0.05")

    out = capsys.readouterr().out
    assert "lecture.mp3  0:07  ~3 chunk(s)  process" in out
    assert "1 recording(s): 1 to process, 0 to skip · 0.1 min of audio · ~3 chunk(s) to process" in out


def test_dry_run_writes_nothing(recordings, no_client):
    before = snapshot(recordings)

    dry_run(recordings)

    assert snapshot(recordings) == before
    assert not (recordings / "transcripts").exists()


def test_dry_run_leaves_existing_output_untouched(run, recordings, out, monkeypatch, capsys):
    assert run(FakeClient()) == 0
    before = snapshot(recordings)
    capsys.readouterr()
    monkeypatch.setattr(openrouter, "make_client", lambda key: pytest.fail("no client in a dry run"))

    dry_run(recordings, "--chunk-minutes", "0.05")
    assert "skip: already processed" in capsys.readouterr().out

    dry_run(recordings, "--chunk-minutes", "0.05", "--force")
    assert "redo from transcription" in capsys.readouterr().out

    dry_run(recordings, "--chunk-minutes", "0.05", "--llm-model", "other/llm")
    assert "redo from clean-up (clean-up settings changed (model))" in capsys.readouterr().out

    assert snapshot(recordings) == before


def test_chunk_estimate_and_totals(recordings, sample_audio, monkeypatch, no_client, capsys):
    (recordings / "long.mp3").write_bytes(sample_audio.read_bytes())
    durations = {"lecture.mp3": 25 * 60.0, "long.mp3": 61 * 60 + 5.0}
    monkeypatch.setattr(audio, "duration_seconds", lambda path: durations[path.name])

    dry_run(recordings, "--chunk-minutes", "10")

    out = capsys.readouterr().out
    assert "lecture.mp3  25:00  ~3 chunk(s)" in out
    assert "long.mp3  1:01:05  ~7 chunk(s)" in out
    assert "2 to process, 0 to skip · 86.1 min of audio · ~10 chunk(s) to process" in out


def test_an_unreadable_recording_is_reported_and_the_dry_run_carries_on(
    recordings, sample_audio, monkeypatch, no_client, capsys
):
    (recordings / "broken.mp3").write_bytes(b"not audio")
    real = audio.duration_seconds

    def duration(path):
        if path.name == "broken.mp3":
            raise subprocess.CalledProcessError(1, "ffprobe")
        return real(path)

    monkeypatch.setattr(audio, "duration_seconds", duration)

    dry_run(recordings)

    out = capsys.readouterr().out
    assert "broken.mp3  can't read duration" in out
    assert "lecture.mp3  0:07" in out
