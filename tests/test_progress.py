"""What a run shows while it works: chunk progress, the streamed notes, step times and retries."""

from __future__ import annotations

import io
import logging
import re
import threading
from types import SimpleNamespace

import httpx2 as httpx
import openai
import pytest
from fakes import FakeClient
from rich.console import Console

from transcribe import openrouter, pipeline
from transcribe.pipeline import Settings, process_recording
from transcribe.progress import ChunkProgress, Timings, _wait, report_retries


def settings(**overrides) -> Settings:
    values = dict(
        transcribe_model="t", llm_model="m", language=None, prompt=None, chunk_minutes=0.05,
        raw_only=False, make_notes=True, keep_audio=False,
    )
    return Settings(**(values | overrides))


def terminal() -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    return Console(file=buffer, force_terminal=True, color_system=None, width=200), buffer


# --- the notes are streamed ------------------------------------------------------------

def test_the_notes_request_is_streamed_and_put_back_together(run, out):
    client = FakeClient(notes=lambda user: "# Notes\n\n## Summary\nA longer summary, in several words.")
    assert run(client, "--notes") == 0
    assert client.of("notes")[0].kwargs["stream"] is True
    assert (out / "notes.md").read_text() == "# Notes\n\n## Summary\nA longer summary, in several words.\n"


def test_clean_up_is_not_streamed(run):
    client = FakeClient()
    assert run(client, "--notes") == 0
    assert all("stream" not in call.kwargs for call in client.of("cleanup"))


def test_streamed_reasoning_is_reported_but_left_out_of_the_notes(run, out):
    client = FakeClient(notes_reasoning="Let me think about the structure first.")
    assert run(client, "--notes") == 0
    assert "think" not in (out / "notes.md").read_text()


def test_progress_says_thinking_then_writing():
    client = FakeClient(notes_reasoning="one two three", notes=lambda user: "# Notes text")
    seen: list[tuple[str, int]] = []
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: seen.append(a))
    assert result.text == "# Notes text"
    assert result.cost == 0.0005  # from the usage on the stream's last chunk
    assert [doing for doing, _ in seen] == ["thinking"] * 3 + ["writing"] * 3
    assert seen[2] == ("thinking", len("one two three"))
    assert seen[-1] == ("writing", len("# Notes text"))


def test_think_tags_in_the_text_count_as_thinking_and_are_removed():
    client = FakeClient(notes=lambda user: "<think>planning the notes</think>\n# Notes")
    seen: list[tuple[str, int]] = []
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: seen.append(a))
    assert result.text == "# Notes"
    doing = [d for d, _ in seen]
    assert doing[0] == "thinking" and doing[-1] == "writing"
    assert doing == sorted(doing)  # all the thinking comes before any writing
    assert seen[-1] == ("writing", len("\n# Notes"))


def test_a_stream_with_no_answer_is_retried_and_then_an_error(run, capsys, no_retry_delay):
    client = FakeClient()
    client._stream = lambda *args: iter([])
    assert run(client, "--notes") == 1
    assert len(client.of("notes")) == 1 + openrouter.STREAM_RETRIES
    assert "Empty response from model" in capsys.readouterr().out


def test_a_stream_closed_before_any_words_is_retried(no_retry_delay):
    """Like OpenRouter's first chunk, which only says who is speaking, and then nothing."""
    client = FakeClient()
    stream = client._stream

    def _stream(*args):
        if len(client.of("notes")) == 1:
            delta = SimpleNamespace(role="assistant", content="")
            role_only = SimpleNamespace(delta=delta, finish_reason=None)
            yield SimpleNamespace(choices=[role_only], usage=None)
            return
        yield from stream(*args)

    client._stream = _stream
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.text == "# Notes\n\n## Summary\nA summary."
    assert result.interrupted == 1


def test_empty_notes_are_an_error_and_not_cached(run, out, capsys):
    assert run(FakeClient(notes=lambda user: "  "), "--notes") == 1
    assert "answered with empty notes" in capsys.readouterr().out
    assert not (out / ".work" / "notes.md").exists()


def test_the_notes_line_says_how_long_the_model_thought(run, capsys):
    assert run(FakeClient(notes_reasoning="hmm"), "--notes") == 0
    assert re.search(r"✓ notes in \d+:\d\d \(thinking \d+:\d\d, writing \d+:\d\d\)", capsys.readouterr().out)


def test_the_notes_line_has_no_split_without_reasoning(run, capsys):
    assert run(FakeClient(), "--notes") == 0
    assert re.search(r"✓ notes in \d+:\d\d\n", capsys.readouterr().out)


def test_an_unclosed_think_block_is_removed_when_the_answer_was_cut_off():
    client = FakeClient(notes=lambda user: "<think>planning the", notes_finish_reason="length")
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.text == ""


def test_an_unclosed_think_block_is_kept_when_the_answer_finished():
    client = FakeClient(notes=lambda user: "<think># Notes")
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.text == "<think># Notes"


def test_leading_whitespace_before_a_closed_think_block_keeps_the_answer():
    client = FakeClient(notes=lambda user: "\n<think>plan</think>\n# Notes body")
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.text == "# Notes body"


def test_an_answer_that_ends_cleanly_while_still_thinking_is_retried(no_retry_delay):
    client = FakeClient()
    stream = client._stream

    def _stream(content, reasoning, usage, finish_reason="stop"):
        first = len(client.of("notes")) == 1
        for chunk in stream("<think>still going" if first else content, reasoning, usage, finish_reason):
            for choice in chunk.choices:
                choice.finish_reason = None if first else choice.finish_reason
            yield chunk

    client._stream = _stream
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.text == "# Notes\n\n## Summary\nA summary."
    assert result.interrupted == 1


def test_the_notes_time_counts_writing_that_comes_before_thinking(monkeypatch, tmp_path, sample_audio):
    """Every switch counts: the parts add up to the whole."""
    times = iter([1.0, 5.0, 20.0, 30.0])  # when each event comes, then the end
    monkeypatch.setattr(pipeline.Spinner, "elapsed", property(lambda self: next(times)))

    def make_notes(client, model, text, title, system, timestamps=False, on_progress=None):
        for doing in ("writing", "thinking", "writing"):
            on_progress(doing, 10)
        return openrouter.ChatResult("# Notes", 0.0, "stop")

    monkeypatch.setattr(pipeline.openrouter, "make_notes", make_notes)
    console = Console(file=(buffer := io.StringIO()), width=200)
    work = tmp_path / ".work"
    work.mkdir()
    pipeline._make_notes(None, "text", "t", False, settings(), console, pipeline.Costs(), work)
    assert "✓ notes in 0:30 (waiting 0:01, thinking 0:15, writing 0:14)" in buffer.getvalue()


# --- a streamed answer cut off partway ---------------------------------------------------

def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=httpx.Request("POST", "https://openrouter.test"))


@pytest.fixture
def no_retry_delay(monkeypatch):
    monkeypatch.setattr(openrouter, "STREAM_RETRY_DELAY", 0)


def failing_first(client: FakeClient, failures: int, fail):
    """Make the first `failures` streams yield a little and then call `fail`."""
    stream, attempts = client._stream, []

    def _stream(*args):
        attempts.append(1)
        if len(attempts) > failures:
            yield from stream(*args)
            return
        yield from list(stream(*args))[:2]
        fail()

    client._stream = _stream
    return attempts


def test_a_stream_cut_off_partway_is_retried_and_reported(run, out, capsys, no_retry_delay):
    client = FakeClient()
    failing_first(client, 1, lambda: (_ for _ in ()).throw(connection_error()))
    assert run(client, "--notes") == 0
    assert len(client.of("notes")) == 2
    assert (out / "notes.md").read_text() == "# Notes\n\n## Summary\nA summary.\n"
    output = capsys.readouterr().out
    assert "↻ stream cut off: retry 1/2 in 0.0 s" in output
    # The interrupted call was billed, but its cost was never reported.
    assert re.search(r"cost ≥ \$\d\.\d{4} \(1 call without cost info\)", output)


def test_a_stream_that_keeps_failing_fails_the_recording(run, out, capsys, no_retry_delay):
    client = FakeClient()
    failing_first(client, 99, lambda: (_ for _ in ()).throw(connection_error()))
    assert run(client, "--notes") == 1
    assert len(client.of("notes")) == 1 + openrouter.STREAM_RETRIES
    assert not (out / "notes.md").exists()
    output = capsys.readouterr().out
    assert "Connection error" in output
    # Every one of those streams was billed, at a cost never reported.
    assert re.search(r"cost ≥ \$\d\.\d{4} \(3 calls without cost info\)", output)


def test_an_error_reported_partway_through_the_stream_is_retried(no_retry_delay):
    """OpenRouter sends a provider's failure as a chunk with an `error`; the SDK raises a bare APIError."""
    request = httpx.Request("POST", "https://openrouter.test")
    client = FakeClient()
    failing_first(client, 1, lambda: (_ for _ in ()).throw(
        openai.APIError("Provider disconnected", request=request, body=None)
    ))
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.text == "# Notes\n\n## Summary\nA summary."
    assert result.interrupted == 1


def test_an_error_about_the_request_itself_is_not_retried(no_retry_delay):
    request = httpx.Request("POST", "https://openrouter.test")
    client = FakeClient()
    failing_first(client, 99, lambda: (_ for _ in ()).throw(
        openai.APIError("Insufficient credits", request=request, body={"code": 402, "message": "no"})
    ))
    with pytest.raises(openrouter.StreamFailed, match="Insufficient credits"):
        openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert len(client.of("notes")) == 1


def test_a_connection_lost_after_the_answer_finished_keeps_the_answer(no_retry_delay):
    client = FakeClient()
    stream = client._stream

    def _stream(*args):
        yield from list(stream(*args))[:-1]  # everything but the usage
        raise connection_error()

    client._stream = _stream
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.text == "# Notes\n\n## Summary\nA summary."
    assert (result.interrupted, result.cost) == (0, None)
    assert len(client.of("notes")) == 1


def test_an_error_finish_is_retried(no_retry_delay):
    client = FakeClient()
    stream = client._stream

    def _stream(content, reasoning, usage, finish_reason="stop"):
        first = len(client.of("notes")) == 1
        return stream(content, reasoning, usage, "error" if first else finish_reason)

    client._stream = _stream
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.interrupted == 1
    assert len(client.of("notes")) == 2


def test_an_answer_that_ends_cleanly_without_a_finish_reason_is_whole():
    """Not every provider sends one. (A stream cut off partway raises a connection error instead.)"""
    client = FakeClient()
    stream = client._stream

    def _stream(*args):
        for chunk in stream(*args):
            for choice in chunk.choices:
                choice.finish_reason = None
            yield chunk

    client._stream = _stream
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.text == "# Notes\n\n## Summary\nA summary."
    assert (result.interrupted, len(client.of("notes"))) == (0, 1)


def test_an_error_reported_after_the_answer_finished_keeps_the_answer():
    request = httpx.Request("POST", "https://openrouter.test")
    client = FakeClient()
    stream = client._stream

    def _stream(*args):
        yield from list(stream(*args))[:-1]
        raise openai.APIError("late error", request=request, body=None)

    client._stream = _stream
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.text == "# Notes\n\n## Summary\nA summary."
    assert len(client.of("notes")) == 1


def test_a_started_stream_that_fails_for_good_is_still_counted(run, capsys):
    client = FakeClient()
    failing_first(client, 99, lambda: (_ for _ in ()).throw(ValueError("unexpected chunk")))
    assert run(client, "--notes") == 1
    assert len(client.of("notes")) == 1  # not a failure worth retrying
    output = capsys.readouterr().out
    assert "unexpected chunk" in output
    assert re.search(r"cost ≥ \$\d\.\d{4} \(1 call without cost info\)", output)


def test_the_wait_for_the_first_words_is_longer(monkeypatch, no_retry_delay):
    """A model that keeps its reasoning to itself sends nothing until it starts writing."""
    monkeypatch.setattr(openrouter, "STREAM_STALL_SECONDS", 0.05)
    monkeypatch.setattr(openrouter, "STREAM_FIRST_WORDS_SECONDS", 5)
    client = FakeClient()
    stream = client._stream

    def _stream(*args):
        threading.Event().wait(0.3)  # thinking, silently
        yield from stream(*args)

    client._stream = _stream
    result = openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
    assert result.interrupted == 0


def test_the_notes_line_counts_the_time_lost_to_retries(run, capsys, no_retry_delay):
    client = FakeClient()
    failing_first(client, 1, lambda: (_ for _ in ()).throw(connection_error()))
    assert run(client, "--notes") == 0
    assert re.search(r"✓ notes in \d+:\d\d \(1 retry, \d+:\d\d lost\)", capsys.readouterr().out)


def test_a_stalled_stream_is_given_up_on_and_retried(monkeypatch, no_retry_delay):
    monkeypatch.setattr(openrouter, "STREAM_STALL_SECONDS", 0.2)
    release = threading.Event()
    client = FakeClient()
    failing_first(client, 1, release.wait)  # goes quiet, as when only keep-alives arrive
    seen: list[str] = []
    try:
        result = openrouter.make_notes(
            client, "m", "text", "t", "system", on_progress=lambda doing, chars: seen.append(doing)
        )
    finally:
        release.set()
    assert result.text == "# Notes\n\n## Summary\nA summary."
    assert result.interrupted == 1
    assert "retrying" in seen


def test_a_stalled_stream_does_not_leave_its_reader_blocked(monkeypatch):
    """Against a real socket: a server that sends one chunk, then only keep-alive comments."""
    import http.server
    import socket
    import socketserver
    import time

    class KeepAlivesOnly(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            first = (b'data: {"id":"x","object":"chat.completion.chunk","created":0,"model":"m","choices":'
                     b'[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n')
            try:
                for data in [first] + [b": OPENROUTER PROCESSING\n\n"] * 50:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    self.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass  # the client hung up, as it should

    import _socket

    def loopback_only(sock, address):
        if address[0] != "127.0.0.1":
            raise RuntimeError("tests must not use the network")
        return _socket.socket.connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)  # the local server only
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), KeepAlivesOnly)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(openrouter, "STREAM_STALL_SECONDS", 0.5)
    monkeypatch.setattr(openrouter, "STREAM_FIRST_WORDS_SECONDS", 0.5)
    monkeypatch.setattr(openrouter, "STREAM_RETRIES", 0)
    client = openai.OpenAI(api_key="k", base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                           max_retries=0)
    def readers() -> set[threading.Thread]:
        return {t for t in threading.enumerate() if t.name.endswith("(read)")}

    earlier = readers()  # left by other tests, if any: not this one's to check
    try:
        with pytest.raises(openrouter.StreamFailed, match="stream stalled"):
            openrouter.make_notes(client, "m", "text", "t", "system", on_progress=lambda *a: None)
        deadline = time.monotonic() + 5
        while readers() - earlier and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not readers() - earlier
    finally:
        server.shutdown()
        server.server_close()


def test_the_stream_is_closed_when_reading_stops_early():
    class Stream:
        closed = False

        def __iter__(self):
            yield from FakeClient._stream("some notes", "", None)

        def close(self):
            self.closed = True

    stream = Stream()

    def on_progress(doing, chars):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        openrouter._read_stream(stream, "m", on_progress)
    assert stream.closed


# --- notes cut off at the output limit ---------------------------------------------------

def test_notes_cut_off_at_the_output_limit_fail_and_are_not_cached(run, out, capsys):
    client = FakeClient(notes_finish_reason="length", notes=lambda user: "# Notes\n\n## Summ")
    assert run(client, "--notes") == 1
    assert re.search(r"cut off at\s+\S+'s\s+output\s+limit", capsys.readouterr().out)
    assert not (out / "notes.md").exists()
    assert not (out / ".work" / "notes.md").exists()
    assert (out / ".work" / "notes.md.partial").read_text() == "# Notes\n\n## Summ"

    assert run(FakeClient(), "--notes") == 0  # the next run makes them again
    assert (out / "notes.md").read_text() == "# Notes\n\n## Summary\nA summary.\n"
    assert not (out / ".work" / "notes.md.partial").exists()  # out of date now


def test_notes_cut_off_while_still_thinking_say_nothing_was_written(run, out, capsys):
    client = FakeClient(notes_finish_reason="length", notes=lambda user: "<think>still planning")
    assert run(client, "--notes") == 1
    assert re.search(r"before\s+the\s+model\s+had\s+written\s+any", capsys.readouterr().out)
    assert not (out / ".work" / "notes.md.partial").exists()


def test_notes_stopped_by_a_content_filter_count_as_cut_off(run, out, capsys):
    client = FakeClient(notes_finish_reason="content_filter", notes=lambda user: "# Notes\n\n## Summ")
    assert run(client, "--notes") == 1
    assert re.search(r"cut off\s+by\s+the\s+provider's\s+content\s+filter", capsys.readouterr().out)
    assert not (out / ".work" / "notes.md").exists()


def test_a_redo_keeps_the_files_of_steps_it_leaves_out(run, out):
    assert run(FakeClient(), "--notes") == 0
    assert run(FakeClient(), "--redo", "cleanup") == 0  # without --notes: nothing would remake them
    assert (out / "notes.md").exists()


def test_a_content_filter_is_not_blamed_on_thinking(run, capsys):
    client = FakeClient(notes_finish_reason="content_filter", notes=lambda user: "<think>hm")
    assert run(client, "--notes") == 1
    output = capsys.readouterr().out
    assert "content filter" in output and "still thinking" not in output


def test_a_failed_redo_of_the_notes_is_made_again_on_the_next_run(run, out):
    assert run(FakeClient(notes=lambda user: "# Old notes"), "--notes") == 0
    cut_off = FakeClient(notes_finish_reason="length", notes=lambda user: "# New no")
    assert run(cut_off, "--notes", "--redo", "notes") == 1
    assert not (out / "notes.md").exists()  # not the old notes, as if they were the new ones

    client = FakeClient()
    assert run(client, "--notes") == 0
    assert len(client.of("notes")) == 1
    assert (out / "notes.md").read_text() == "# Notes\n\n## Summary\nA summary.\n"


# --- clean-up cut off at the output limit ------------------------------------------------

def test_a_cut_off_clean_up_is_retried(run, out):
    client = FakeClient(cleanup_finish_reasons=["length"])
    assert run(client, "--jobs", "1") == 0
    assert len(client.of("cleanup")) == 4  # 3 chunks, the first one twice


def test_a_clean_up_that_ends_in_an_error_is_retried(run):
    client = FakeClient(cleanup_finish_reasons=["error"])
    assert run(client, "--jobs", "1") == 0
    assert len(client.of("cleanup")) == 4


def test_a_failed_recording_still_says_how_long_its_steps_took(run, capsys):
    assert run(FakeClient(notes=lambda user: ""), "--notes") == 1
    assert re.search(r"^  time \d+:\d\d \(transcription", capsys.readouterr().out, flags=re.M)


def test_a_clean_up_cut_off_for_two_reasons_names_both(run, capsys):
    client = FakeClient(cleanup_finish_reasons=["length", "content_filter"])
    assert run(client, "--jobs", "1") == 1
    output = re.sub(r"\s+", " ", capsys.readouterr().out)
    assert "output limit and then by the provider's content filter, twice" in output
    assert "--chunk-minutes" in output


def test_an_old_partial_goes_when_the_next_try_fails_otherwise(run, out, no_retry_delay):
    assert run(FakeClient(notes_finish_reason="length", notes=lambda user: "# Part"), "--notes") == 1
    assert (out / ".work" / "notes.md.partial").exists()
    client = FakeClient()
    failing_first(client, 99, lambda: (_ for _ in ()).throw(connection_error()))
    assert run(client, "--notes") == 1
    assert not (out / ".work" / "notes.md.partial").exists()


def test_a_clean_up_cut_off_twice_fails_and_is_not_cached(run, out, capsys):
    client = FakeClient(cleanup_finish_reasons=["length", "length"])
    assert run(client, "--jobs", "1") == 1
    assert re.search(r"cut off at\s+\S+'s\s+output\s+limit,\s+twice", capsys.readouterr().out)
    assert not (out / ".work" / "corrected_000.txt").exists()


# --- chunk progress ----------------------------------------------------------------------

def test_outside_a_terminal_each_chunk_gets_a_line(run, capsys):
    assert run(FakeClient()) == 0
    output = capsys.readouterr().out
    for n in (1, 2, 3):
        assert f"transcribed chunk {n}/3" in output
        assert f"cleaned up chunk {n}/3" in output
    assert "✓ transcribed 3 chunks in" in output
    assert "✓ cleaned up 3 chunks in" in output


def test_in_a_terminal_a_bar_replaces_the_chunk_lines(tmp_path, sample_audio):
    console, buffer = terminal()
    process_recording(FakeClient(), sample_audio, tmp_path / "out", settings(), console)
    output = buffer.getvalue()
    assert "transcribed chunk" not in output
    assert "cleaned up chunk" not in output
    assert "✓ transcribed 3 chunks in" in output
    assert "✓ cleaned up 3 chunks in" in output
    assert "✓ notes in" in output


def test_the_clean_up_bar_counts_all_the_chunks(monkeypatch, tmp_path, sample_audio):
    """Like the per-chunk lines: a silent chunk counts as done, not as missing from the total."""
    bars = []
    real = pipeline.ChunkProgress

    def spy(console, label, total, cached=0, **kwargs):
        bars.append((label, total, cached))
        return real(console, label, total, cached, **kwargs)

    monkeypatch.setattr(pipeline, "ChunkProgress", spy)
    client = FakeClient(transcript=lambda i: "" if i == 1 else f"raw words of chunk {i}")
    process_recording(
        client, sample_audio, tmp_path / "out", settings(make_notes=False), Console(file=io.StringIO())
    )
    assert ("cleaning up", 3, 1) in bars


def test_splitting_the_audio_is_not_logged_outside_a_terminal(run, capsys):
    assert run(FakeClient()) == 0
    assert "splitting audio" not in capsys.readouterr().out


def test_the_time_left_never_sits_at_zero_while_chunks_remain():
    bar = ChunkProgress(Console(file=io.StringIO()), "x", total=4)
    bar._start, bar._last, bar.done = 0.0, 10.0, 2  # 5 s a chunk so far, 2 left: done by 20 s
    bar._now = lambda: 15.0
    assert bar._times().endswith("~0:05 left")
    bar._now = lambda: 30.0  # later than that pace
    assert bar._times().endswith("~0:10 left")


def test_with_several_jobs_the_time_left_waits_for_each_job_to_finish_one():
    bar = ChunkProgress(Console(file=io.StringIO()), "x", total=12, jobs=4)
    bar._start, bar._last, bar.done = 0.0, 60.0, 1
    bar._now = lambda: 60.0
    assert "left" not in bar._times()
    bar.done = 4  # each job has finished one: 15 s a chunk, 8 left
    assert bar._times().endswith("~2:00 left")


# --- step times --------------------------------------------------------------------------

def test_each_recording_says_how_long_its_steps_took(run, capsys):
    assert run(FakeClient(), "--notes") == 0
    output = capsys.readouterr().out
    assert re.search(r"^  time \d+:\d\d \(transcription \d+:\d\d · clean-up \d+:\d\d · notes \d+:\d\d\)$",
                     output, flags=re.M)
    assert re.search(r"^total time \d+:\d\d$", output, flags=re.M)


def test_cached_steps_are_left_out_of_the_times(run, capsys):
    assert run(FakeClient()) == 0
    capsys.readouterr()
    assert run(FakeClient(), "--notes") == 0  # only the notes are new
    assert re.search(r"^  time \d+:\d\d$", capsys.readouterr().out, flags=re.M)


def test_a_fully_cached_recording_prints_no_time(run, capsys):
    assert run(FakeClient()) == 0
    capsys.readouterr()
    assert run(FakeClient()) == 0
    assert "  time " not in capsys.readouterr().out


def test_timings_describe():
    timings = Timings()
    timings.seconds = {"transcription": 171, "clean-up": 48, "notes": 222}
    assert timings.describe() == "7:21 (transcription 2:51 · clean-up 0:48 · notes 3:42)"
    timings.seconds = {"notes": 3725}
    assert timings.describe() == "1:02:05"


# --- retries -------------------------------------------------------------------------------

def test_a_retried_request_is_reported_with_its_reason():
    answers = iter([
        httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "slow down"}}),
        httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "fine"}}],
        }),
    ])
    client = openai.OpenAI(
        api_key="k", base_url="https://openrouter.test/api/v1", max_retries=2,
        http_client=httpx.Client(transport=httpx.MockTransport(lambda request: next(answers))),
    )
    console, buffer = terminal()
    with report_retries(console):
        result = openrouter.correct(client, "m", "text", "", "system", reasoning=True)
    assert result.text == "fine"
    assert "↻ rate limited (429): retry 1/2 in 0.0 s" in buffer.getvalue()


def test_retry_waits_are_shown_to_a_tenth_of_a_second():
    assert _wait(0.48) == "0.5 s"
    assert _wait(12.3) == "12 s"
    assert _wait(90) == "1:30"


def test_stream_retries_are_not_printed_again_by_other_log_handlers(caplog):
    console, buffer = terminal()
    with caplog.at_level(logging.INFO), report_retries(console):
        logging.getLogger("transcribe.openrouter").info(
            "stream cut off", extra={"stream_retry": ("stream cut off", 2.0, 1, 2)}
        )
    assert "↻ stream cut off: retry 1/2 in 2.0 s" in buffer.getvalue()
    assert not caplog.records
    assert logging.getLogger("transcribe.openrouter").propagate


def test_an_error_is_printed_as_it_is_not_as_markup(run, capsys, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("ffmpeg could not split x.mp3: [in#0 @ 0x6000] Error opening input [/dev/x]")

    monkeypatch.setattr(pipeline.audio, "split_audio", broken)
    assert run(FakeClient()) == 1
    assert "[in#0 @ 0x6000] Error opening input [/dev/x]" in capsys.readouterr().out


def test_retries_are_reported_even_when_the_sdk_logs_only_warnings(monkeypatch):
    monkeypatch.setattr(logging.getLogger("openai"), "level", logging.WARNING)
    sdk = logging.getLogger("openai._base_client")
    console, buffer = terminal()
    with report_retries(console):
        sdk.debug("Encountered an HTTP status error: %i", 429)
        sdk.info("Retrying request in %f seconds (retry %i of %s)", 0.5, 1, 2)
    assert "↻ rate limited (429): retry 1/2 in 0.5 s" in buffer.getvalue()


def test_retries_stop_being_reported_after_the_run():
    console, buffer = terminal()
    with report_retries(console):
        pass
    logging.getLogger("openai._base_client").info("Retrying request in %f seconds (retry %i of %s)", 1, 1, 2)
    assert buffer.getvalue() == ""
