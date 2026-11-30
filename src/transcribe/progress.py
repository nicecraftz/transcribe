"""What the user sees while a run works: progress bars, spinners, step times and retries.

In a terminal, long waits get a live bar or spinner with the elapsed time. Anywhere else (a pipe,
a log file, the tests) nothing is redrawn: each finished chunk gets its own line instead, so the
output still reads as a log.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TextColumn,
)
from rich.text import Text


def clock(seconds: float) -> str:
    """`75` → `1:15`, `3725` → `1:02:05`."""
    m, s = divmod(round(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _live(console: Console) -> bool:
    return console.is_terminal and not console.is_dumb_terminal


class _Column(ProgressColumn):
    """A column whose text comes from a function, re-evaluated at every refresh."""

    def __init__(self, render) -> None:
        super().__init__()
        self._render = render

    def render(self, task: Task) -> Text:
        return Text(self._render(), style="dim")


class ChunkProgress:
    """A step done chunk by chunk, several at a time.

    In a terminal: a bar with the chunks done, the elapsed time and an estimate of the time left,
    replaced by one summary line when the step ends. Otherwise: `line` is printed for each chunk.
    """

    def __init__(self, console: Console, label: str, total: int, cached: int = 0, jobs: int = 1) -> None:
        self.console, self.label = console, label
        self.total, self.cached = total, cached
        self.jobs = jobs  # chunks done at the same time
        self.done = 0  # chunks finished in this run
        self._start = self._last = time.monotonic()
        self._end: float | None = None
        self._progress: Progress | None = None
        self._task = None

    def __enter__(self) -> ChunkProgress:
        self._start = self._last = time.monotonic()
        if _live(self.console):
            self._progress = Progress(
                TextColumn("  "), SpinnerColumn(), TextColumn("{task.description}"),
                BarColumn(bar_width=30), MofNCompleteColumn(), _Column(self._times),
                console=self.console, transient=True,
            )
            self._progress.start()
            self._task = self._progress.add_task(self.label, total=self.total, completed=self.cached)
        return self

    def advance(self, line: str) -> None:
        """One chunk is done. `line` describes it, for output that isn't a terminal."""
        self._last = time.monotonic()  # before `done`: the refresh thread reads both
        self.done += 1
        if self._progress is not None:
            self._progress.advance(self._task)
        else:
            self.console.print(line)

    @property
    def elapsed(self) -> float:
        return (self._end or time.monotonic()) - self._start

    @staticmethod
    def _now() -> float:
        return time.monotonic()

    def _times(self) -> str:
        now = self._now()
        text = clock(now - self._start)
        left = self.total - self.cached - self.done
        # With several jobs, the first chunks all finish at about the same moment: the pace says
        # nothing until each job has finished one.
        if self.done >= min(self.jobs, self.total - self.cached) and left:
            # Chunks finish at the pace seen so far, counting down between them. Once a chunk is
            # later than that pace, count from now instead of sitting at zero.
            pace = (self._last - self._start) / self.done
            finish = self._last + pace * left
            if finish <= now:
                finish = now + pace * left
            text += f" · ~{clock(finish - now)} left"
        return text

    def __exit__(self, *exc) -> None:
        self._end = time.monotonic()
        if self._progress is not None:
            self._progress.stop()


class Spinner:
    """One long wait with no known end, such as a single API call.

    In a terminal: a spinner with the elapsed time and a short status that the caller updates.
    Otherwise: `label` is printed once, when the wait starts, unless `log` is False (for short
    waits that the log doesn't need to mention).
    """

    def __init__(self, console: Console, label: str, log: bool = True) -> None:
        self.console, self.label, self.log = console, label, log
        self.status = ""
        self._start = time.monotonic()
        self._progress: Progress | None = None

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._start

    def __enter__(self) -> Spinner:
        self._start = time.monotonic()
        if _live(self.console):
            self._progress = Progress(
                TextColumn("  "), SpinnerColumn(), TextColumn("{task.description}"),
                _Column(lambda: " · ".join(filter(None, [self.status, clock(self.elapsed)]))),
                console=self.console, transient=True,
            )
            self._progress.start()
            self._progress.add_task(self.label, total=None)
        elif self.log:
            self.console.print(f"  {self.label}")
        return self

    def __exit__(self, *exc) -> None:
        if self._progress is not None:
            self._progress.stop()


class Timings:
    """How long each step of a recording took, counting only the steps that did work."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    @contextmanager
    def step(self, label: str) -> Iterator[None]:
        start = time.monotonic()
        try:
            yield
        finally:
            self.seconds[label] = self.seconds.get(label, 0.0) + time.monotonic() - start

    def describe(self) -> str:
        """`7:21 (transcription 2:51 · clean-up 0:48 · notes 3:42)`."""
        total = clock(sum(self.seconds.values()))
        if len(self.seconds) < 2:
            return total
        return f"{total} ({' · '.join(f'{label} {clock(s)}' for label, s in self.seconds.items())})"


# --- retries ------------------------------------------------------------------------
# The OpenAI SDK retries failed requests on its own (see `openrouter.make_client`) and only says so
# in its log. These messages are read from there: if a later SDK words them differently, retries
# just stop being reported. A streamed answer cut off partway is retried by `openrouter` itself,
# which logs it with the details attached (`stream_retry`).

_SDK_LOGGER = "openai._base_client"
_STREAM_LOGGER = "transcribe.openrouter"


def _reason(record: logging.LogRecord) -> str | None:
    """Why a request failed, from the SDK's debug message that comes just before a retry."""
    message = str(record.msg)
    if message.startswith("Encountered a timeout exception"):
        return "timed out"
    if message.startswith("Encountered an HTTP status error"):
        status = record.args[0] if isinstance(record.args, tuple) and record.args else None
        if status == 429:
            return "rate limited (429)"
        return f"server error ({status})" if isinstance(status, int) and status >= 500 else f"HTTP {status}"
    if message.startswith("Encountered exception"):
        return "connection error"
    return None


class _RetryReporter(logging.Handler):
    def __init__(self, console: Console) -> None:
        super().__init__(logging.DEBUG)
        self.console = console
        self._last = threading.local()  # each worker thread retries its own request

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if (stream_retry := getattr(record, "stream_retry", None)) is not None:
                reason, delay, attempt, attempts = stream_retry
                self._print(reason, delay, attempt, attempts)
            elif (reason := _reason(record)) is not None:
                self._last.reason = reason
            elif str(record.msg).startswith("Retrying request in"):
                delay, attempt, attempts = record.args  # type: ignore[misc]
                self._print(getattr(self._last, "reason", None) or "request failed", delay, attempt, attempts)
        except Exception:  # noqa: BLE001 - reporting must never break a request
            self.handleError(record)

    def _print(self, reason: str, delay, attempt, attempts) -> None:
        wait = _wait(float(delay))
        self.console.print(f"  [yellow]↻ {reason}: retry {attempt}/{attempts} in {wait}[/yellow]")


def _wait(seconds: float) -> str:
    """`0.48` → `0.5 s`, `12.3` → `12 s`, `90` → `1:30`: the SDK's backoffs are often under a second."""
    if seconds < 10:
        return f"{seconds:.1f} s"
    return f"{seconds:.0f} s" if seconds < 60 else clock(seconds)


@contextmanager
def report_retries(console: Console) -> Iterator[None]:
    """Print a line each time the SDK retries a request, with the reason when it's known."""
    handler = _RetryReporter(console)
    sdk, stream = logging.getLogger(_SDK_LOGGER), logging.getLogger(_STREAM_LOGGER)
    saved = {logger: (logger.level, logger.propagate) for logger in (sdk, stream)}
    # The SDK's reason for a retry is a debug message, so everything it logs must reach this
    # handler. What the user's own logging (OPENAI_LOG) would have shown still goes on to it, and
    # nothing more: the rest stops here.
    sdk.addFilter(forward := _Forward(sdk.parent, sdk.getEffectiveLevel()))
    sdk.setLevel(logging.DEBUG)
    sdk.propagate = False
    # Stream retries are printed here, and not again by a handler further up.
    stream.setLevel(logging.INFO)
    stream.propagate = False
    for logger in saved:
        logger.addHandler(handler)
    try:
        yield
    finally:
        sdk.removeFilter(forward)
        for logger, (level, propagate) in saved.items():
            logger.removeHandler(handler)
            logger.setLevel(level)
            logger.propagate = propagate


class _Forward(logging.Filter):
    """Passes each record on to `parent`'s handlers, as propagation would, if it is at `level` or
    above; lets every record through to the logger's own handlers."""

    def __init__(self, parent: logging.Logger | None, level: int) -> None:
        super().__init__()
        self.parent, self.level = parent, level

    def filter(self, record: logging.LogRecord) -> bool:
        if self.parent is not None and record.levelno >= self.level:
            self.parent.handle(record)
        return True
