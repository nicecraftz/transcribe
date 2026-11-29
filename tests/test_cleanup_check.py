import pytest
from fakes import FakeClient

from transcribe.pipeline import cleanup_ratio

LONG = "word " * 120  # 600 characters: long enough to be checked


def keep(fraction):
    return lambda text: text.strip()[: int(len(text.strip()) * fraction)]


def in_turn(*cleanups):
    """A clean-up function that answers with each of `cleanups` in turn, then repeats the last."""
    calls = iter(cleanups)
    last = [cleanups[-1]]

    def cleanup(text):
        fn = next(calls, last[0])
        return fn(text)

    return cleanup


def long_transcript(index):
    return f"chunk {index} " + LONG


def test_the_ratio_is_exempt_for_short_chunks():
    assert cleanup_ratio("short", "") is None
    assert cleanup_ratio("x" * 600, "x" * 300) == pytest.approx(0.5)


def test_a_short_clean_up_is_retried_once_and_the_longer_result_kept(run, out, capsys):
    client = FakeClient(transcript=long_transcript, cleanup=in_turn(keep(0.5), keep(0.95)))

    assert run(client, "--jobs", "1", "--chunk-minutes", "1") == 0  # one chunk

    assert len(client.of("cleanup")) == 2
    raw = (out / ".work" / "raw_000.txt").read_text()
    cleaned = (out / ".work" / "corrected_000.txt").read_text()
    assert cleanup_ratio(raw, cleaned) > 0.9
    assert "⚠" not in capsys.readouterr().out


def test_a_clean_up_that_stays_short_is_kept_with_a_warning(run, capsys):
    client = FakeClient(transcript=long_transcript, cleanup=in_turn(keep(0.4), keep(0.5)))

    assert run(client, "--chunk-minutes", "1") == 0

    assert len(client.of("cleanup")) == 2
    out = capsys.readouterr().out
    assert "⚠ lecture chunk 1/1: clean-up kept 50% of the text — check transcript.md" in out


def test_short_chunks_are_never_retried(run, capsys):
    client = FakeClient(cleanup=keep(0.1))  # default transcripts are a few words long

    assert run(client) == 0

    assert len(client.of("cleanup")) == 3
    assert "⚠" not in capsys.readouterr().out


def test_a_clean_up_above_the_threshold_is_accepted(run, capsys):
    client = FakeClient(transcript=long_transcript, cleanup=keep(0.8))

    assert run(client, "--chunk-minutes", "1") == 0

    assert len(client.of("cleanup")) == 1
    assert "⚠" not in capsys.readouterr().out


def test_the_warning_is_repeated_for_a_cached_short_clean_up(run, capsys):
    assert run(FakeClient(transcript=long_transcript, cleanup=keep(0.5)), "--chunk-minutes", "1") == 0
    capsys.readouterr()

    client = FakeClient()
    assert run(client, "--chunk-minutes", "1", "--notes") == 0

    assert client.of("cleanup") == []
    assert "⚠ lecture chunk 1/1: clean-up kept 50%" in capsys.readouterr().out
