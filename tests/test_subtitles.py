import json

import pytest
from fakes import FakeClient

from transcribe import openrouter
from transcribe.subtitles import WordTiming, build_cues, chunk_offsets, to_recording_time, to_srt, to_vtt


def w(word: str, start: float, end: float | None = None) -> WordTiming:
    return WordTiming(word, start, start + 0.3 if end is None else end)


# --- chunk offsets ------------------------------------------------------------------

def test_word_timings_are_shifted_by_the_measured_chunk_offsets():
    shifted = to_recording_time([[w("a", 1.0)], [w("b", 1.5)]], [29.988, 30.024])

    assert shifted[0][0].start == 1.0
    assert shifted[1][0].start == pytest.approx(31.488)


def test_offsets_add_up_the_lengths_of_the_previous_chunks():
    assert chunk_offsets([29.988, 30.024, 29.988]) == pytest.approx([0, 29.988, 60.012])


# --- cues -----------------------------------------------------------------------------

def test_a_sentence_end_closes_the_cue():
    words = ["Hello", "there.", "Next?", "Yes!", "Then…", "x"]
    cues = build_cues([w(word, i * 0.4) for i, word in enumerate(words)])

    assert [c.lines for c in cues] == [("Hello there.",), ("Next?",), ("Yes!",), ("Then…",), ("x",)]


def test_a_pause_of_a_second_or_more_closes_the_cue():
    cues = build_cues([w("one", 0, 0.5), w("two", 1.25, 1.75), w("three", 2.75, 3.0)])  # gaps 0.75, 1.0

    assert [c.lines for c in cues] == [("one two",), ("three",)]


def test_a_cue_lasts_at_most_six_seconds():
    words = [w(f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(20)]

    cues = build_cues(words)

    assert all(c.end - c.start <= 6.0 for c in cues)
    assert sum(len(" ".join(c.lines).split()) for c in cues) == 20


def test_a_cue_wraps_onto_at_most_two_lines_of_42_characters():
    words = [w("abcdefghi", i * 0.1, i * 0.1 + 0.05) for i in range(30)]  # 9 chars each, 3 s total

    cues = build_cues(words)

    assert all(len(c.lines) <= 2 and all(len(line) <= 42 for line in c.lines) for c in cues)
    assert all(len("".join(c.lines)) <= 84 for c in cues)
    assert cues[0].lines == ("abcdefghi abcdefghi abcdefghi abcdefghi",) * 2


def test_a_cue_runs_from_its_first_word_start_to_its_last_word_end():
    [cue] = build_cues([w("a", 1.25, 1.5), w("b.", 1.6, 2.75)])

    assert (cue.start, cue.end) == (1.25, 2.75)


# --- formats ------------------------------------------------------------------------------

def test_srt_and_vtt_format_times_past_an_hour():
    cues = build_cues([w("Hi.", 3725.5, 3726.0), w("Bye.", 3727.0, 3727.25)])

    assert to_srt(cues) == (
        "1\n01:02:05,500 --> 01:02:06,000\nHi.\n\n"
        "2\n01:02:07,000 --> 01:02:07,250\nBye.\n"
    )
    assert to_vtt(cues) == (
        "WEBVTT\n\n"
        "01:02:05.500 --> 01:02:06.000\nHi.\n\n"
        "01:02:07.000 --> 01:02:07.250\nBye.\n"
    )


# --- the transcription call -------------------------------------------------------------

def test_transcription_asks_for_word_timings(run):
    client = FakeClient()

    assert run(client) == 0

    call = client.of("transcription")[0]
    assert call.kwargs["response_format"] == "verbose_json"
    assert call.kwargs["timestamp_granularities"] == ["word"]


def test_a_plain_text_response_has_no_word_timings(tmp_path):
    class Plain:
        class audio:
            class transcriptions:
                @staticmethod
                def create(**kwargs):
                    return "just text "

    chunk = tmp_path / "chunk_000.mp3"
    chunk.write_bytes(b"")

    result = openrouter.transcribe(Plain(), chunk, "m", None, None)

    assert (result.text, result.words) == ("just text", None)


# --- the pipeline ---------------------------------------------------------------------------

@pytest.mark.parametrize("flags", [[], ["--raw"], ["--notes"]])
def test_subtitles_are_written_for_every_recording(run, out, flags):
    assert run(FakeClient(), *flags) == 0

    srt = (out / "transcript.srt").read_text()
    vtt = (out / "transcript.vtt").read_text()
    assert srt.startswith("1\n00:00:00,000 --> ")
    assert vtt.startswith("WEBVTT\n\n00:00:00.000 --> ")
    assert "raw words of chunk 2" in srt.replace("\n", " ")


def test_word_timings_are_cached_relative_to_the_recording(run, out):
    assert run(FakeClient()) == 0

    first = json.loads((out / ".work" / "words_000.json").read_text())
    second = json.loads((out / ".work" / "words_001.json").read_text())
    assert first[0]["start"] == 0.0
    assert second[0]["start"] == pytest.approx(3.0, abs=0.05)  # chunk 0 is ~3 s long

    client = FakeClient()
    assert run(client, "--notes") == 0
    assert client.of("transcription") == []


def test_without_word_timings_subtitles_are_skipped_and_the_rest_is_written(run, out, capsys):
    assert run(FakeClient(word_timings=False), "--notes") == 0

    assert not (out / "transcript.srt").exists() and not (out / "transcript.vtt").exists()
    assert (out / "transcript_raw.md").exists() and (out / "transcript.md").exists()
    assert (out / "notes.md").exists()
    assert "subtitles skipped" in capsys.readouterr().out


def test_a_cache_from_before_word_timings_is_not_transcribed_again(run, out, capsys):
    assert run(FakeClient()) == 0
    for f in [*(out / ".work").glob("words_*.json"), out / "transcript.srt", out / "transcript.vtt"]:
        f.unlink()

    client = FakeClient()
    assert run(client, "--notes") == 0

    assert client.of("transcription") == []
    assert not (out / "transcript.srt").exists()
    assert "subtitles skipped" in capsys.readouterr().out


def test_chunks_without_speech_do_not_count_as_missing_timings(run, out):
    client = FakeClient(transcript=lambda i: "" if i == 1 else f"words of chunk {i}.")

    assert run(client) == 0

    assert (out / "transcript.srt").exists()


def test_no_speech_at_all_writes_no_subtitles(run, out):
    assert run(FakeClient(transcript=lambda i: "")) == 0

    assert not (out / "transcript.srt").exists()
