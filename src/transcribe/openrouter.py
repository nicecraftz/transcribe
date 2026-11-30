"""OpenRouter calls: audio transcription and the LLM used for clean-up and notes."""

from __future__ import annotations

import logging
import queue
import re
import socket
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from openai import APIConnectionError, APIError, APITimeoutError, BadRequestError, OpenAI

from . import prompts
from .subtitles import WordTiming

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CLIENT_TIMEOUT = 600  # seconds

log = logging.getLogger(__name__)


def make_client(api_key: str) -> OpenAI:
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        max_retries=6,  # the SDK retries 429/5xx with backoff
        timeout=CLIENT_TIMEOUT,
        default_headers={"X-Title": "transcribe"},
    )


@dataclass
class Transcription:
    text: str
    words: list[WordTiming] | None  # relative to the uploaded file; None if the model gave none
    cost: float | None = None  # USD, as reported by OpenRouter; None if not reported


@dataclass
class ChatResult:
    text: str
    cost: float | None = None
    finish_reason: str | None = None  # see `cut_off`
    interrupted: int = 0  # streamed calls cut off and made again; their cost is never reported

    @property
    def cut_off(self) -> bool:
        """The answer stopped before its end: at the model's output limit, or by a content filter."""
        return self.finish_reason in _CUT_OFF

    def why_cut_off(self, model: str) -> str:
        """`at m's output limit`, or `by the provider's content filter`."""
        return _CUT_OFF[self.finish_reason].format(model=model)


_CUT_OFF = {
    "length": "at {model}'s output limit",
    "content_filter": "by the provider's content filter",
    "error": "by an error at the provider",
}


def _field(obj, name: str):
    if obj is None:
        return None
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _cost(response) -> float | None:
    """OpenRouter adds `usage.cost` (USD) to responses; the SDK keeps it as an undeclared extra field."""
    cost = _field(_field(response, "usage"), "cost")
    try:
        return None if cost is None else float(cost)
    except (TypeError, ValueError):
        return None


def transcribe(
    client: OpenAI, audio: Path, model: str, language: str | None, prompt: str | None
) -> Transcription:
    kwargs = {}
    if language:
        kwargs["language"] = language
    if prompt:
        kwargs["prompt"] = prompt
    with audio.open("rb") as f:
        result = client.audio.transcriptions.create(
            model=model, file=f, response_format="verbose_json", timestamp_granularities=["word"], **kwargs
        )
    if isinstance(result, str):
        return Transcription(result.strip(), None)
    words = _field(result, "words")
    if words is not None:
        words = [
            WordTiming(str(_field(w, "word")), float(_field(w, "start")), float(_field(w, "end")))
            for w in words
        ]
    return Transcription((_field(result, "text") or "").strip(), words, _cost(result))


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_OPEN_THINK_RE = re.compile(r"\A\s*<think>.*\Z", re.DOTALL)


def _without_thinking(text: str, finish_reason: str | None) -> str:
    """The answer without its closed <think> blocks. An answer cut off while still thinking also
    loses the block it left open: none of that is the answer."""
    text = _THINK_RE.sub("", text)
    if finish_reason in _CUT_OFF:
        text = _OPEN_THINK_RE.sub("", text)
    return text.strip()


REASONING_OFF = {"reasoning": {"enabled": False}}

# Models that refused to have reasoning turned off in this run, so later calls don't try again.
_reasoning_required: set[str] = set()


def _reasoning_is_mandatory(error: BadRequestError) -> bool:
    message = str(error).lower()
    return "reasoning" in message and ("mandatory" in message or "cannot be disabled" in message)


# Called while a streamed answer arrives: what the model is doing ("thinking" or "writing")
# and how many characters of it have arrived so far. With 0: "retrying" when the stream was cut off,
# and "restarting" when, after a short wait, the answer starts over.
OnProgress = Callable[[str, int], None]


def _chat(
    client: OpenAI, model: str, system: str, user: str, reasoning: bool = True,
    on_progress: OnProgress | None = None,
) -> ChatResult:
    """`reasoning=False` asks OpenRouter to turn the model's reasoning off; models that can't are
    called again with their default.

    With `on_progress`, the answer is streamed and reported as it arrives. That also keeps the
    connection busy, so a long answer never runs into the client's read timeout.
    """
    def create(extra_body: dict | None):
        stream = {"stream": True, "stream_options": {"include_usage": True}} if on_progress else {}
        return client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2,
            extra_body=extra_body,
            **stream,
        )

    def request():
        if reasoning or model in _reasoning_required:
            return create(None)
        try:
            return create(REASONING_OFF)
        except BadRequestError as e:
            if not _reasoning_is_mandatory(e):
                raise
            _reasoning_required.add(model)
            return create(None)

    if on_progress is not None:
        return _streamed(request, model, on_progress)
    resp = request()
    if not resp.choices:
        raise RuntimeError(f"Empty response from model {model}")
    choice = resp.choices[0]
    content = choice.message.content or ""
    finish = _field(choice, "finish_reason")
    return ChatResult(_without_thinking(content, finish), _cost(resp), finish)


# The SDK retries a request that fails before the answer starts. Once it is streaming, a dropped
# connection, a stall or an error reported partway is retried here, from the start: a stream can't
# be resumed.
STREAM_RETRIES = 2
STREAM_RETRY_DELAY = 2.0  # seconds, times the retry's number
# A stream that sends nothing for this long is given up on. OpenRouter keeps the connection itself
# alive with comments while a model works, and the SDK drops those, so the client's read timeout
# would never fire. Before the answer starts the wait is longer: a model that keeps its reasoning
# to itself sends nothing while it thinks.
STREAM_STALL_SECONDS = CLIENT_TIMEOUT
STREAM_FIRST_WORDS_SECONDS = 3 * CLIENT_TIMEOUT


class StreamStalled(RuntimeError):
    pass


class StreamBroken(RuntimeError):
    """The stream ended with `finish_reason: "error"`: the provider failed partway."""


class StreamFailed(RuntimeError):
    """The answer couldn't be had, after `interrupted` streams that were cut off partway. Those
    were billed for what they generated, but their cost is never reported."""

    def __init__(self, message: str, interrupted: int) -> None:
        super().__init__(message)
        self.interrupted = interrupted


def _stream_failure(error: Exception) -> str | None:
    """Why a stream stopped partway, if it's worth starting the answer over."""
    if isinstance(error, APITimeoutError):
        return "stream timed out"
    if isinstance(error, APIConnectionError):
        return "stream cut off"
    if isinstance(error, StreamStalled):
        return "stream stalled"
    if isinstance(error, StreamBroken):
        return "stream failed"
    # An error event in the stream, which the SDK raises as a bare APIError. One whose code says
    # the request itself is at fault (bad request, no credits, moderation…) would only fail again.
    if type(error) is APIError:
        code = _field(error.body, "code")
        if isinstance(code, int) and 400 <= code < 500 and code not in (408, 429):
            return None
        return "stream failed"
    return None


def _streamed(request: Callable[[], Iterable], model: str, on_progress: OnProgress) -> ChatResult:
    interrupted = 0
    while True:
        stream = None
        try:
            stream = request()  # errors here were already retried by the SDK; nothing was generated
            result = _read_stream(stream, model, on_progress)
        except Exception as e:
            reason = None if stream is None else _stream_failure(e)
            if reason is None:
                # Carry the streams that were made (this one too, if it started), so their calls
                # are still counted.
                made = interrupted + (stream is not None)
                if not made:
                    raise
                message = f"{e} (after {interrupted} stream(s) cut off partway)" if interrupted else str(e)
                raise StreamFailed(message, made) from e
            interrupted += 1
            if interrupted > STREAM_RETRIES:
                tries = f"{interrupted} {'try' if interrupted == 1 else 'tries'}"
                raise StreamFailed(f"{reason} ({tries}): {e}", interrupted) from e
            delay = STREAM_RETRY_DELAY * interrupted
            # Shown by `progress.report_retries`, alongside the SDK's own retries.
            log.info("%s from %s, retrying in %.1f s", reason, model, delay,
                     extra={"stream_retry": (reason, delay, interrupted, STREAM_RETRIES)})
            on_progress("retrying", 0)
            time.sleep(delay)
            on_progress("restarting", 0)
            continue
        result.interrupted = interrupted
        return result


def _read_stream(chunks: Iterable, model: str, on_progress: OnProgress) -> ChatResult:
    """Put a streamed answer together, reporting progress as it arrives.

    Reasoning comes either in its own field (`delta.reasoning`, from OpenRouter) or, for some
    models, inside the text between <think> tags; both count as thinking.
    """
    text, reasoned, cost, answered, finish = "", 0, None, False, None
    tagged: bool | None = None  # whether `text` opens with a <think> block; None until that's clear
    think_end: int | None = None  # where that block ends, once it has
    started = False  # whether any reasoning or text has arrived
    watched = _watched(chunks, model, lambda: STREAM_STALL_SECONDS if started else STREAM_FIRST_WORDS_SECONDS)
    try:
        with closing(watched):
            for chunk in watched:
                if (c := _cost(chunk)) is not None:
                    cost = c  # usage comes with the last chunk
                for choice in _field(chunk, "choices") or []:
                    answered = True
                    finish = _field(choice, "finish_reason") or finish
                    delta = _field(choice, "delta")
                    if reasoning := _field(delta, "reasoning"):
                        started = True
                        reasoned += len(reasoning)
                        on_progress("thinking", reasoned)
                    if content := _field(delta, "content"):
                        started = True
                        text += content
                        if tagged is None:
                            head = text.lstrip()
                            if "<think>".startswith(head):
                                continue  # too little text yet to tell
                            tagged = head.startswith("<think>")
                        if not tagged:
                            on_progress("writing", len(text))
                            continue
                        if think_end is None:
                            # The closing tag may straddle two deltas: look a little before this one.
                            end = text.find("</think>", max(0, len(text) - len(content) - len("</think>")))
                            think_end = None if end < 0 else end + len("</think>")
                        if think_end is None:
                            on_progress("thinking", reasoned + len(text))
                        else:
                            on_progress("writing", len(text) - think_end)
    except (APIError, StreamStalled):
        # Lost, or an error reported, after the answer said it was done: only the usage was still
        # to come, so keep the answer.
        if finish is None or finish == "error":
            raise
    if not answered:  # closed before a word
        raise StreamBroken(f"Empty response from model {model}")
    if finish == "error":
        raise StreamBroken(f"Model {model} stopped with an error partway through its answer")
    if finish is None and _OPEN_THINK_RE.match(_THINK_RE.sub("", text)):
        raise StreamBroken(f"Model {model}'s answer ended while it was still thinking, with no reason given")
    if finish is None and not text.strip():
        # Ended with no answer and no reason. (One cut off partway doesn't end cleanly: the SDK
        # raises a connection error. So text that ended cleanly is whole, even without a reason:
        # not every provider sends one.)
        raise StreamBroken(f"Model {model} ended its answer before writing anything, with no reason given")
    return ChatResult(_without_thinking(text, finish), cost, finish)


def _watched(chunks: Iterable, model: str, patience: Callable[[], float]) -> Iterator:
    """Yield what `chunks` yields, giving up once it has been quiet for `patience()` seconds.

    The stream is read on a worker thread, so a stall (or Ctrl-C) is noticed even while a read is
    blocked. However iteration stops, the stream is closed, so the connection doesn't stay open,
    and a read still blocked on it is woken so the worker ends too.
    """
    items: queue.Queue = queue.Queue()
    end = object()

    finished = threading.Event()  # the reader is done with the stream

    def read() -> None:
        try:
            for chunk in chunks:
                items.put((chunk, None))
        except BaseException as e:  # noqa: BLE001 - handed to the reading thread
            finished.set()  # before the consumer can see the end, and check this
            items.put((None, e))
            return
        finished.set()
        items.put((end, None))

    threading.Thread(target=read, daemon=True).start()
    stalled = False
    try:
        while True:
            wait = patience()
            try:
                item, error = items.get(timeout=wait)
            except queue.Empty:
                stalled = True
                raise StreamStalled(f"Model {model} sent nothing for {_wait(wait)}") from None
            if error is not None:
                raise error
            if item is end:
                return
            yield item
    finally:
        # A stall leaves the reader blocked on a read. Wake it then only: by the time the reader
        # says it is done, the SDK may have put a finished stream's socket back in the pool.
        if stalled and not finished.is_set():
            _wake_reader(chunks)
        try:
            if (close := getattr(chunks, "close", None)) is not None:
                close()
        except Exception:  # noqa: BLE001 - the stream may be mid-read on the worker thread
            pass


def _wait(seconds: float) -> str:
    return f"{seconds / 60:g} min" if seconds >= 60 else f"{seconds:g} s"


def _wake_reader(stream) -> None:
    """Shut down the stream's socket. Closing it is not enough: on macOS, a read blocked on a socket
    that another thread closes waits on forever (checked against a server that only sends
    keep-alives). A shutdown makes the read return at once."""
    try:
        sock = stream.response.extensions["network_stream"].get_extra_info("socket")
        sock.shutdown(socket.SHUT_RDWR)
    except Exception:  # noqa: BLE001 - not an SDK stream, or the socket is gone already
        pass


def correct(
    client: OpenAI, model: str, text: str, previous_tail: str, system: str, reasoning: bool = False
) -> ChatResult:
    """`system`: the clean-up system prompt, built-in or the user's (see `Settings.cleanup_system`).

    `reasoning`: leave the model's reasoning on. Off by default: for clean-up it is many times slower
    and costlier, and makes the model rewrite more than it should.
    """
    return _chat(client, model, system, prompts.correction_user(text, previous_tail), reasoning)


def make_notes(
    client: OpenAI, model: str, text: str, title: str, system: str, timestamps: bool = False,
    on_progress: OnProgress | None = None,
) -> ChatResult:
    """`system`: the notes system prompt, built-in or the user's (see `Settings.notes_system`).

    `timestamps`: the text carries [mm:ss] markers, and the notes should cite them.
    `on_progress`: stream the notes, reporting what the model is doing as they arrive.
    """
    if timestamps:
        system += "\n" + prompts.NOTES_TIMESTAMPS
    return _chat(client, model, system, prompts.notes_user(text, title), on_progress=on_progress)
