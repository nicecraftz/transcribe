"""Run independent API calls concurrently, keeping their results in order.

Workers are daemon threads, so Ctrl-C exits right away instead of waiting for requests
that are still in flight (which can take minutes). Each task is expected to cache its own
result before returning, so finished work survives an interruption.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Sequence


def run_parallel[T](
    tasks: Sequence[Callable[[], T]],
    jobs: int,
    on_done: Callable[[int], None] | None = None,
) -> list[T]:
    """Run `tasks` with up to `jobs` at a time and return their results in task order.

    `on_done(i)` is called from the calling thread as each task finishes. If a task
    raises, no new tasks are started, the ones in flight are allowed to finish, and then
    the first error is raised.
    """
    results: list = [None] * len(tasks)
    if not tasks:
        return results

    pending = iter(range(len(tasks)))
    lock = threading.Lock()
    stop = threading.Event()
    finished: queue.Queue[tuple[int, object, BaseException | None]] = queue.Queue()

    def worker() -> None:
        while not stop.is_set():
            with lock:
                i = next(pending, None)
            if i is None:
                return
            try:
                finished.put((i, tasks[i](), None))
            except BaseException as e:  # noqa: BLE001 - handed to the calling thread
                stop.set()
                finished.put((i, None, e))

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(jobs, len(tasks)))]
    for t in threads:
        t.start()

    error: BaseException | None = None
    while any(t.is_alive() for t in threads) or not finished.empty():
        try:
            i, result, exc = finished.get(timeout=0.05)
        except queue.Empty:
            continue
        if exc is not None:
            error = error or exc
            continue
        results[i] = result
        if on_done is not None:
            on_done(i)
    if error is not None:
        raise error
    return results
