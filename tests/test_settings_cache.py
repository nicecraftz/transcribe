"""The cache knows which settings produced it, and redoes only what a settings change affects."""

import json

import pytest
from fakes import FakeClient

from transcribe import prompts


@pytest.mark.parametrize("change", [
    ["--transcribe-model", "other/stt"],
    ["--language", "it"],
    ["--prompt", "thermodynamics"],
    ["--chunk-minutes", "0.1"],  # 6 s chunks: 2 instead of 3
])
def test_changing_a_transcription_setting_redoes_everything(run, change, capsys):
    assert run(FakeClient(), "--notes") == 0

    client = FakeClient()
    assert run(client, "--notes", *change) == 0

    assert client.of("transcription")
    assert len(client.of("cleanup")) == len(client.of("transcription"))
    assert len(client.of("notes")) == 1
    assert "transcription settings changed" in capsys.readouterr().out


def test_changing_the_llm_model_redoes_cleanup_and_notes_but_not_transcription(run, capsys):
    assert run(FakeClient(), "--notes") == 0

    client = FakeClient()
    assert run(client, "--notes", "--llm-model", "other/llm") == 0

    assert client.of("transcription") == []
    assert len(client.of("cleanup")) == 3
    assert len(client.of("notes")) == 1
    assert "clean-up settings changed (model): redoing clean-up and notes" in capsys.readouterr().out


def test_changing_the_cleanup_prompt_redoes_cleanup_and_notes(run, monkeypatch):
    assert run(FakeClient(), "--notes") == 0
    original = prompts.correction_system
    monkeypatch.setattr(prompts, "correction_system", lambda rule: original(rule) + "\nBe terse.")

    client = FakeClient()
    assert run(client, "--notes") == 0

    assert [c.kind for c in client.calls] == ["cleanup"] * 3 + ["notes"]


def test_changing_only_the_notes_prompt_redoes_only_the_notes(run, monkeypatch, capsys):
    assert run(FakeClient(), "--notes") == 0
    original = prompts.notes_system
    monkeypatch.setattr(prompts, "notes_system", lambda rule: original(rule) + "\nAdd a quiz.")

    client = FakeClient()
    assert run(client, "--notes") == 0

    assert [c.kind for c in client.calls] == ["notes"]
    assert "notes settings changed (prompt): redoing notes" in capsys.readouterr().out


def test_unchanged_settings_change_nothing(run):
    assert run(FakeClient(), "--notes") == 0

    client = FakeClient()
    assert run(client, "--notes") == 0

    assert client.calls == []


def test_a_raw_run_ignores_cleanup_settings(run):
    assert run(FakeClient()) == 0

    client = FakeClient()
    assert run(client, "--raw", "--llm-model", "other/llm") == 0

    assert client.calls == []


def test_a_cleanup_redo_while_notes_are_off_invalidates_the_old_notes(run):
    assert run(FakeClient(), "--notes") == 0
    assert run(FakeClient(), "--llm-model", "other/llm") == 0

    client = FakeClient()
    assert run(client, "--notes", "--llm-model", "other/llm") == 0

    assert [c.kind for c in client.calls] == ["notes"]


def test_a_work_folder_without_a_manifest_is_trusted_as_it_is(run, out):
    assert run(FakeClient(), "--notes") == 0
    (out / ".work" / "manifest.json").unlink()
    (out / ".work" / "notes.md").unlink()  # older versions didn't cache notes

    client = FakeClient()
    assert run(client, "--notes") == 0

    assert client.calls == []
    manifest = json.loads((out / ".work" / "manifest.json").read_text())
    assert set(manifest) == {"transcription", "cleanup", "notes"}

    later = FakeClient()
    assert run(later, "--notes", "--llm-model", "other/llm") == 0
    assert [c.kind for c in later.calls] == ["cleanup"] * 3 + ["notes"]


def test_force_still_redoes_everything(run):
    assert run(FakeClient()) == 0

    client = FakeClient()
    assert run(client, "--force") == 0

    assert len(client.of("transcription")) == 3
