"""--jobs N: chunks of a recording are transcribed concurrently."""

import threading
import time

import pytest
from fakes import FakeClient, default_transcript

ONE_SECOND_CHUNKS = ["--chunk-minutes", "0.02"]  # int(1.2) = 1 s → 7 or 8 chunks, depending on ffmpeg


class Concurrency:
    def __init__(self, delay=lambda i: 0.05, fail=()):
        self.delay, self.fail = delay, set(fail)
        self.lock = threading.Lock()
        self.now = self.peak = 0

    def __call__(self, index: int) -> str:
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)
        try:
            time.sleep(self.delay(index))
            if index in self.fail:
                raise RuntimeError(f"simulated failure on chunk {index}")
            return default_transcript(index)
        finally:
            with self.lock:
                self.now -= 1


def test_at_most_n_chunks_are_in_flight(run):
    tracker = Concurrency()

    assert run(FakeClient(transcript=tracker), *ONE_SECOND_CHUNKS, "--jobs", "3", "--raw") == 0

    assert tracker.peak == 3


def test_transcript_is_in_chunk_order_whatever_order_chunks_finish_in(run, out):
    tracker = Concurrency(delay=lambda i: (7 - i) * 0.02)
    client = FakeClient(transcript=tracker)

    assert run(client, *ONE_SECOND_CHUNKS, "--jobs", "7", "--raw") == 0

    raw = (out / "transcript_raw.md").read_text()
    positions = [raw.index(f"chunk {i}\n") for i in range(7)]
    assert positions == sorted(positions)


def test_a_failed_chunk_keeps_the_finished_ones_and_starts_no_new_ones(run, out):
    tracker = Concurrency(delay=lambda i: 0.0 if i == 2 else 0.2, fail={2})
    failing = FakeClient(transcript=tracker)

    assert run(failing, *ONE_SECOND_CHUNKS, "--jobs", "3", "--raw") == 1

    assert sorted(failing.chunks_transcribed()) == [0, 1, 2]
    assert not (out / ".work" / "transcription.done").exists()

    client = FakeClient()
    assert run(client, *ONE_SECOND_CHUNKS, "--jobs", "3", "--raw") == 0
    resumed = sorted(client.chunks_transcribed())
    assert resumed[:2] == [2, 3] and 0 not in resumed and 1 not in resumed
    assert (out / ".work" / "transcription.done").exists()


def test_one_job_transcribes_in_order_like_before(run):
    client = FakeClient()

    assert run(client, *ONE_SECOND_CHUNKS, "--jobs", "1", "--raw") == 0

    calls = client.chunks_transcribed()
    assert len(calls) >= 7 and calls == list(range(len(calls)))


@pytest.mark.parametrize("jobs", ["0", "-2"])
def test_fewer_than_one_job_is_rejected(run, jobs):
    client = FakeClient()

    assert run(client, "--jobs", jobs) != 0

    assert client.calls == []


def test_transcribe_jobs_sets_the_default_and_the_flag_overrides_it(run, monkeypatch):
    monkeypatch.setenv("TRANSCRIBE_JOBS", "2")
    tracker = Concurrency()
    assert run(FakeClient(transcript=tracker), *ONE_SECOND_CHUNKS, "--raw") == 0
    assert tracker.peak == 2

    monkeypatch.setenv("TRANSCRIBE_JOBS", "nope")
    assert run(FakeClient(), "--raw") != 0

    tracker = Concurrency()
    assert run(FakeClient(transcript=tracker), *ONE_SECOND_CHUNKS, "--raw", "--jobs", "1", "--redo",
               "transcription") == 0
    assert tracker.peak == 1
