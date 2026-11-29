"""Interrupted runs must never leave a partial result that a later run reuses as complete."""

import subprocess
from pathlib import Path

from fakes import FakeClient

from transcribe import audio


def test_interrupted_split_is_redone_and_no_audio_is_lost(run, out, monkeypatch):
    real_run = subprocess.run

    def ffmpeg_cut_off(cmd, **kwargs):
        result = real_run(cmd, **kwargs)
        if "segment" in cmd:  # keep only the first chunk, as if ffmpeg was killed partway
            out_pattern = Path(cmd[-1])
            for extra in sorted(out_pattern.parent.glob("chunk_*.mp3"))[1:]:
                extra.unlink()
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(audio.subprocess, "run", ffmpeg_cut_off)
    assert run(FakeClient()) == 130
    monkeypatch.setattr(audio.subprocess, "run", real_run)

    client = FakeClient()
    assert run(client) == 0

    assert sorted(client.chunks_transcribed()) == [0, 1, 2]


def test_partial_split_left_by_an_older_version_is_not_reused(run, out):
    legacy = out / ".work" / "audio"
    legacy.mkdir(parents=True)
    (legacy / "chunk_000.mp3").write_bytes(b"half a chunk")

    client = FakeClient()
    assert run(client) == 0

    assert sorted(client.chunks_transcribed()) == [0, 1, 2]


def test_cache_file_interrupted_mid_write_is_not_treated_as_cached(run, out, monkeypatch):
    real_write = Path.write_text

    def cut_off_write(self, data, *args, **kwargs):
        if self.name.startswith("raw_001"):
            real_write(self, data[: len(data) // 2], *args, **kwargs)
            raise KeyboardInterrupt
        return real_write(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", cut_off_write)
    assert run(FakeClient(), "--jobs", "1") == 130
    monkeypatch.setattr(Path, "write_text", real_write)

    client = FakeClient()
    assert run(client) == 0

    assert sorted(client.chunks_transcribed()) == [1, 2]
    assert "raw words of chunk 1\n" in (out / "transcript_raw.md").read_text()
