import pytest
from fakes import FakeClient


def test_redo_notes_regenerates_only_the_notes(run, out):
    assert run(FakeClient(), "--notes") == 0
    client = FakeClient(notes=lambda text: "# New notes")

    assert run(client, "--notes", "--redo", "notes") == 0

    assert [c.kind for c in client.calls] == ["notes"]
    assert (out / "notes.md").read_text() == "# New notes\n"


@pytest.mark.parametrize(("notes", "expected"), [
    ([], ["cleanup"] * 3),
    (["--notes"], ["cleanup"] * 3 + ["notes"]),
])
def test_redo_cleanup_keeps_the_transcription(run, notes, expected):
    assert run(FakeClient(), "--notes") == 0
    client = FakeClient()

    assert run(client, "--redo", "cleanup", *notes) == 0

    assert [c.kind for c in client.calls] == expected


def test_redo_transcription_redoes_everything(run):
    assert run(FakeClient(), "--notes") == 0
    client = FakeClient()

    assert run(client, "--notes", "--redo", "transcription") == 0

    assert [c.kind for c in client.calls] == ["transcription"] * 3 + ["cleanup"] * 3 + ["notes"]


def test_redo_on_a_recording_never_processed_just_processes_it(run):
    client = FakeClient()

    assert run(client, "--redo", "cleanup") == 0

    assert [c.kind for c in client.calls] == ["transcription"] * 3 + ["cleanup"] * 3


def test_an_earlier_settings_change_wins_over_a_later_redo(run):
    assert run(FakeClient(), "--notes") == 0
    client = FakeClient()

    assert run(client, "--notes", "--redo", "notes", "--llm-model", "other/llm") == 0

    assert [c.kind for c in client.calls] == ["cleanup"] * 3 + ["notes"]


@pytest.mark.parametrize("args", [
    ["--redo", "bogus"],
    ["--redo", "cleanup", "--raw"],
    ["--redo", "notes"],
    ["--redo", "notes", "--notes", "--force"],
])
def test_invalid_redo_combinations_stop_before_any_call(run, args, capsys):
    client = FakeClient()

    assert run(client, *args) != 0

    assert client.calls == []
    if "bogus" in args:
        assert "transcription, cleanup, notes" in capsys.readouterr().err


def test_interrupt_during_a_redo_says_to_resume_without_it(run, capsys):
    assert run(FakeClient()) == 0

    def interrupted(text):
        raise KeyboardInterrupt

    assert run(FakeClient(cleanup=interrupted), "--redo", "cleanup") == 130

    assert "without --redo" in capsys.readouterr().out
