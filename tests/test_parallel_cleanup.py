"""--jobs N also runs clean-up concurrently: each chunk's context is the previous chunk's raw ending."""

import json
import re
import threading
import time

from fakes import FakeClient, default_cleanup

ONE_SECOND_CHUNKS = ["--chunk-minutes", "0.02"]  # 7 or 8 chunks, depending on ffmpeg


def index_of(chunk_text: str) -> int:
    return int(re.search(r"chunk (\d+)", chunk_text).group(1))


class Concurrency:
    def __init__(self, delay=lambda i: 0.05, fail=()):
        self.delay, self.fail = delay, set(fail)
        self.lock = threading.Lock()
        self.now = self.peak = 0

    def __call__(self, chunk_text: str) -> str:
        i = index_of(chunk_text)
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)
        try:
            time.sleep(self.delay(i))
            if i in self.fail:
                raise RuntimeError(f"simulated clean-up failure on chunk {i}")
            return default_cleanup(chunk_text)
        finally:
            with self.lock:
                self.now -= 1


def cleanup_prompts(client: FakeClient) -> list[str]:
    return sorted(c.user for c in client.of("cleanup"))


def test_the_context_is_the_same_whatever_the_number_of_jobs(run):
    one, many = FakeClient(), FakeClient()

    assert run(one, *ONE_SECOND_CHUNKS, "--jobs", "1") == 0
    assert run(many, *ONE_SECOND_CHUNKS, "--jobs", "4", "--force") == 0

    assert cleanup_prompts(one) == cleanup_prompts(many)


def test_at_most_n_clean_ups_are_in_flight(run):
    tracker = Concurrency()

    assert run(FakeClient(cleanup=tracker), *ONE_SECOND_CHUNKS, "--jobs", "3") == 0

    assert tracker.peak == 3


def test_cleaned_transcript_is_in_chunk_order_whatever_order_chunks_finish_in(run, out):
    tracker = Concurrency(delay=lambda i: (7 - i) * 0.02)

    assert run(FakeClient(cleanup=tracker), *ONE_SECOND_CHUNKS, "--jobs", "7") == 0

    text = (out / "transcript.md").read_text()
    positions = [text.index(f"Cleaned: raw words of chunk {i}\n") for i in range(7)]
    assert positions == sorted(positions)


def test_an_interrupted_clean_up_redoes_only_the_chunks_not_cached(run, out):
    tracker = Concurrency(delay=lambda i: 0.0 if i == 2 else 0.2, fail={2})
    failing = FakeClient(cleanup=tracker)

    assert run(failing, *ONE_SECOND_CHUNKS, "--jobs", "3") == 1

    cleaned_before = {index_of(c.user.split("Chunk to correct:\n")[1]) for c in failing.of("cleanup")}
    assert cleaned_before == {0, 1, 2}  # 2 failed: no new chunks were started
    assert not (out / "transcript.md").exists()

    client = FakeClient()
    assert run(client, *ONE_SECOND_CHUNKS, "--jobs", "3") == 0

    assert client.of("transcription") == []
    redone = {index_of(c.user.split("Chunk to correct:\n")[1]) for c in client.of("cleanup")}
    assert 0 not in redone and 1 not in redone and 2 in redone


def test_clean_ups_made_with_the_old_context_are_redone_but_not_the_transcription(run, out):
    assert run(FakeClient()) == 0
    manifest_path = out / ".work" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cleanup"]["prompt"] = "made with the cleaned-ending context"
    manifest_path.write_text(json.dumps(manifest))

    client = FakeClient()
    assert run(client) == 0

    assert client.of("transcription") == []
    assert len(client.of("cleanup")) > 0
