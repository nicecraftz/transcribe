import re

import pytest
from fakes import FakeClient

from transcribe import prompts
from transcribe.subtitles import WordTiming
from transcribe.timestamps import mark_cleaned, mark_raw, marker, paragraph_times


def timed(text: str, start: float, step: float = 0.5) -> list[WordTiming]:
    return [WordTiming(word, start + n * step, start + n * step + 0.4) for n, word in enumerate(text.split())]


RAW = ("um so today we talk about entropy and the second law. "
       "uh the first thing is that energy is conserved in a closed system.")


def test_a_cleaned_paragraph_gets_the_time_of_its_opening_words_in_the_raw_transcript():
    words = timed(RAW, start=30.0)  # "the first thing" starts at word 12 → 36.0 s
    cleaned = ("So today we talk about entropy and the second law.\n\n"
               "The first thing is that energy is conserved.")

    [(first, t1), (second, t2)] = paragraph_times(cleaned, words)

    assert t1 == pytest.approx(30.5)  # "so" (word 1), after the dropped "um"
    assert t2 == pytest.approx(30.0 + 12 * 0.5)


def test_a_paragraph_with_no_good_match_gets_a_proportional_estimate():
    words = timed(RAW, start=60.0)
    cleaned = "Completely different words here.\n\n" + "x " * 40

    [(_, t1), (_, t2)] = paragraph_times(cleaned, words)

    span_start, span_end = words[0].start, words[-1].end
    assert t1 == pytest.approx(span_start)
    assert span_start < t2 < span_end


def test_times_never_go_backwards():
    words = timed(RAW, start=0.0)
    cleaned = "The first thing is that energy is conserved.\n\nSo today we talk about entropy."

    times = [t for _, t in paragraph_times(cleaned, words)]

    assert times == sorted(times)


def test_markers_format_minutes_and_hours():
    assert marker(31.5) == "[0:31]"
    assert marker(754.0) == "[12:34]"
    assert marker(3725.5) == "[1:02:05]"


def test_mark_cleaned_prefixes_every_paragraph():
    text = mark_cleaned([("So today we talk about entropy.", timed(RAW, 3725.0))])

    assert text == "[1:02:05] So today we talk about entropy."


def test_mark_raw_uses_word_timings_in_blocks_of_about_a_minute():
    words = timed("one two three. " * 50, start=0.0, step=1.0)  # 150 words, one per second

    blocks = mark_raw(words).split("\n\n")

    assert blocks[0].startswith("[0:00] one two three.")
    # the first block closes at the first sentence end after 60 s: "three." ending at 62.4 s
    assert blocks[1].startswith("[1:03] one")
    assert all(re.match(r"\[\d+:\d\d\] ", b) for b in blocks)


# --- the pipeline -------------------------------------------------------------------------

def test_notes_get_a_marked_transcript_and_are_asked_to_cite_times(run, out):
    client = FakeClient()

    assert run(client, "--notes") == 0

    call = client.of("notes")[0]
    assert "[0:00] Cleaned: raw words of chunk 0" in call.user
    assert re.search(r"\[0:0[23]\] Cleaned: raw words of chunk 1", call.user)
    assert prompts.NOTES_TIMESTAMPS.strip() in call.system
    assert "[0:0" not in (out / "transcript.md").read_text()
    assert "[0:0" not in (out / "transcript_raw.md").read_text()


def test_raw_notes_use_the_word_timings_directly(run):
    client = FakeClient()

    assert run(client, "--notes", "--raw") == 0

    assert "[0:00] raw words of chunk 0" in client.of("notes")[0].user


def test_without_word_timings_notes_are_made_as_before(run):
    client = FakeClient(word_timings=False)

    assert run(client, "--notes") == 0

    call = client.of("notes")[0]
    assert "[0:" not in call.user
    assert prompts.NOTES_TIMESTAMPS.strip() not in call.system
    assert call.user.endswith("Cleaned: raw words of chunk 0\n\nCleaned: raw words of chunk 1\n\n"
                              "Cleaned: raw words of chunk 2")
