"""Clean-up asks the model to turn its reasoning off, unless --cleanup-reasoning is given."""

from fakes import FakeClient, reasoning_off


def test_clean_up_turns_reasoning_off_by_default(run):
    client = FakeClient()

    assert run(client, "--notes") == 0

    assert client.of("cleanup") and all(reasoning_off(c) for c in client.of("cleanup"))
    assert not any(reasoning_off(c) for c in client.of("notes"))


def test_cleanup_reasoning_leaves_the_model_default(run):
    client = FakeClient()

    assert run(client, "--cleanup-reasoning") == 0

    assert client.of("cleanup") and not any(reasoning_off(c) for c in client.of("cleanup"))


def test_cleanup_reasoning_can_be_set_in_the_environment(run, monkeypatch):
    monkeypatch.setenv("CLEANUP_REASONING", "on")
    client = FakeClient()

    assert run(client) == 0

    assert not any(reasoning_off(c) for c in client.of("cleanup"))


def test_a_model_that_must_reason_is_asked_only_once_and_still_cleans_up(run, out):
    client = FakeClient(reasoning_mandatory=True)

    assert run(client, "--jobs", "1") == 0

    cleanups = client.of("cleanup")
    assert [reasoning_off(c) for c in cleanups] == [True] + [False] * (len(cleanups) - 1)
    assert "Cleaned: raw words of chunk 2" in (out / "transcript.md").read_text()


def test_changing_the_setting_redoes_clean_up_but_not_transcription(run):
    assert run(FakeClient()) == 0

    client = FakeClient()
    assert run(client, "--cleanup-reasoning") == 0

    assert client.of("transcription") == []
    assert len(client.of("cleanup")) == 3
