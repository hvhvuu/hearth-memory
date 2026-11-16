"""Background write queue: one daemon worker that runs write jobs off the caller's thread.

v0.1 uses it only for recall bookkeeping (``mark_recalled``). v0.2 adds extraction jobs on the
same queue. The thread is created through an injectable factory so the Hermes adapter can pass
Hermes's ``spawn_context_thread`` [VERIFY its signature in v0.2].
"""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)

Job = Callable[[], object]  # return value is ignored
#: ``factory(target, name)`` must return an already *started* thread running ``target``.
ThreadFactory = Callable[[Callable[[], None], str], threading.Thread]


def default_thread_factory(target: Callable[[], None], name: str) -> threading.Thread:
    thread = threading.Thread(target=target, name=name, daemon=True)
    thread.start()
    return thread


_STOP = object()


class BackgroundWriter:
    """Single-worker job queue. ``submit`` never blocks; failures are logged, never raised."""

    def __init__(
        self,
        *,
        thread_factory: ThreadFactory | None = None,
        name: str = "hearth-writer",
        maxsize: int = 10_000,
    ) -> None:
        self._factory = thread_factory or default_thread_factory
        self._name = name
        self._q: queue.Queue[object] = queue.Queue(maxsize=maxsize)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._idle = threading.Condition()
        self._pending = 0
        self._closed = False
        self.failures = 0
        self.dropped = 0

    def _ensure_started(self) -> None:
        if self._thread is None:
            with self._lock:
                if self._thread is None:
                    self._thread = self._factory(self._run, self._name)

    def submit(self, job: Job) -> bool:
        """Queue ``job``. Returns False (and drops it) if the writer is closed or the queue is full."""
        if self._closed:
            return False
        self._ensure_started()
        with self._idle:
            self._pending += 1
        try:
            self._q.put_nowait(job)
        except queue.Full:
            with self._idle:
                self._pending -= 1
                self._idle.notify_all()
            self.dropped += 1
            log.warning("writer queue full; dropped a job")
            return False
        return True

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is _STOP:
                return
            try:
                item()  # type: ignore[operator]
            except Exception:
                self.failures += 1
                log.exception("background write job failed")
            finally:
                with self._idle:
                    self._pending -= 1
                    self._idle.notify_all()

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until every queued job has run. Returns False on timeout."""
        deadline = time.monotonic() + timeout
        with self._idle:
            while self._pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle.wait(remaining)
        return True

    @property
    def pending(self) -> int:
        return self._pending

    def close(self, timeout: float = 5.0) -> bool:
        """Drain (bounded by ``timeout``) and stop the worker. Returns False if jobs were left."""
        if self._closed:
            return True
        drained = self.flush(timeout)
        self._closed = True
        if self._thread is not None:
            with contextlib.suppress(queue.Full):  # a stuck worker is a daemon anyway
                self._q.put_nowait(_STOP)
            self._thread.join(timeout=max(0.1, timeout if not drained else 1.0))
        if not drained:
            log.warning("writer closed with %d unfinished jobs", self._pending)
        return drained
