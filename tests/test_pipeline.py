from fakes import FakeClient, fail_on


def test_fresh_run_transcribes_cleans_and_writes_outputs(run, out):
    client = FakeClient()

    assert run(client) == 0

    assert sorted(client.chunks_transcribed()) == [0, 1, 2]
    assert len(client.of("cleanup")) == 3
    assert client.of("notes") == []
    raw = (out / "transcript_raw.md").read_text()
    assert raw == "# lecture\n\nraw words of chunk 0\n\nraw words of chunk 1\n\nraw words of chunk 2\n"
    cleaned = (out / "transcript.md").read_text()
    assert "Cleaned: raw words of chunk 0" in cleaned
    assert cleaned.index("chunk 0") < cleaned.index("chunk 1") < cleaned.index("chunk 2")
    assert not (out / "notes.md").exists()


def test_resumed_run_does_not_transcribe_finished_chunks_again(run, out):
    failing = FakeClient(transcript=fail_on({1}))
    assert run(failing, "--jobs", "1") == 1
    assert failing.chunks_transcribed() == [0, 1]

    client = FakeClient()
    assert run(client) == 0

    assert sorted(client.chunks_transcribed()) == [1, 2]
    assert "raw words of chunk 0" in (out / "transcript_raw.md").read_text()


def test_already_processed_recording_is_skipped(run):
    assert run(FakeClient()) == 0

    client = FakeClient()
    assert run(client) == 0

    assert client.calls == []


def test_adding_notes_later_only_generates_the_notes(run, out):
    assert run(FakeClient()) == 0

    client = FakeClient()
    assert run(client, "--notes") == 0

    assert [c.kind for c in client.calls] == ["notes"]
    assert "Cleaned: raw words of chunk 2" in client.of("notes")[0].user
    assert (out / "notes.md").read_text().startswith("# Notes")


def test_empty_transcript_stops_before_clean_up(run, out):
    client = FakeClient(transcript=lambda i: "")

    assert run(client, "--notes") == 0

    assert len(client.of("transcription")) == 3
    assert client.of("cleanup") == [] and client.of("notes") == []
    assert (out / "transcript_raw.md").exists()
    assert not (out / "transcript.md").exists()


def test_cleanup_gets_the_end_of_the_previous_raw_chunk_as_context(run):
    client = FakeClient()

    assert run(client, "--jobs", "1") == 0

    first, second = client.of("cleanup")[:2]
    assert "previous chunk" not in first.user
    assert '"…raw words of chunk 0"' in second.user
    assert "Cleaned:" not in second.user


def test_raw_skips_clean_up(run, out):
    client = FakeClient()

    assert run(client, "--raw") == 0

    assert client.of("cleanup") == []
    assert (out / "transcript_raw.md").exists()
    assert not (out / "transcript.md").exists()
