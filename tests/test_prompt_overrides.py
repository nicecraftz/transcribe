import os
from pathlib import Path

import pytest
from fakes import FakeClient

from transcribe import prompts

RULE = "Write in the same language as the transcript."


@pytest.fixture
def prompts_folder() -> Path:
    folder = Path(os.environ["XDG_CONFIG_HOME"]) / "transcribe" / "prompts"
    folder.mkdir(parents=True)
    return folder


def test_a_cleanup_prompt_file_replaces_the_built_in_one(run, prompts_folder, capsys):
    (prompts_folder / "cleanup.md").write_text("Fix typos only. {language_rule}")
    client = FakeClient()

    assert run(client, "--language", "it") == 0

    assert client.of("cleanup")[0].system == (
        f"Fix typos only. {RULE} (The recording is expected to be in Italian.)"
    )
    assert f"using custom clean-up prompt: {prompts_folder / 'cleanup.md'}" in capsys.readouterr().out


def test_a_notes_prompt_file_replaces_the_built_in_one(run, prompts_folder):
    (prompts_folder / "notes.md").write_text("Make a mind map.")
    client = FakeClient(word_timings=False)

    assert run(client, "--notes") == 0

    assert client.of("notes")[0].system == "Make a mind map."
    assert client.of("cleanup")[0].system == prompts.correction_system(RULE)


def test_without_override_files_the_built_in_prompts_are_sent_unchanged(run, prompts_folder):
    client = FakeClient(word_timings=False)

    assert run(client, "--notes") == 0

    assert client.of("cleanup")[0].system == prompts.correction_system(RULE)
    assert client.of("notes")[0].system == prompts.notes_system(RULE)


def test_other_braces_in_a_prompt_file_pass_through(run, prompts_folder):
    (prompts_folder / "cleanup.md").write_text('Answer like {"text": ...} and keep {braces}. {language_rule}')
    client = FakeClient()

    assert run(client) == 0

    assert client.of("cleanup")[0].system.startswith('Answer like {"text": ...} and keep {braces}. Write in')


def test_an_empty_prompt_file_falls_back_with_a_warning(run, prompts_folder, capsys):
    (prompts_folder / "cleanup.md").write_text("  \n")
    client = FakeClient()

    assert run(client) == 0

    assert client.of("cleanup")[0].system == prompts.correction_system(RULE)
    # Whitespace collapsed: rich wraps the line when the temporary folder's path is long.
    output = " ".join(capsys.readouterr().out.split())
    assert "cleanup.md is empty: using the built-in prompt instead" in output


def test_editing_a_prompt_file_redoes_only_the_affected_steps(run, prompts_folder):
    assert run(FakeClient(), "--notes") == 0

    (prompts_folder / "notes.md").write_text("Make a mind map.")
    notes_only = FakeClient()
    assert run(notes_only, "--notes") == 0
    assert [c.kind for c in notes_only.calls] == ["notes"]

    (prompts_folder / "cleanup.md").write_text("Fix typos only.")
    cleanup_and_notes = FakeClient()
    assert run(cleanup_and_notes, "--notes") == 0
    assert [c.kind for c in cleanup_and_notes.calls] == ["cleanup"] * 3 + ["notes"]

    unchanged = FakeClient()
    assert run(unchanged, "--notes") == 0
    assert unchanged.calls == []
