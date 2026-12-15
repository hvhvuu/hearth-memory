"""Process-wide state for the Hermes adapter, kept OUT of the adapter's ``__init__`` (D-042).

Hermes's memory loader execs the adapter directory from disk as an isolated package, and may do
so again on every load. Module-level state in that copy would then be per-load, so the "one
engine per DB file" guarantee (D-033) would silently break. This module is always imported by
its canonical name (``hearthmem.adapters.hermes.registry``), so every copy of the adapter shares
one registry and one instance counter.
"""

from __future__ import annotations

import itertools
import logging
import threading
from collections.abc import Callable
from typing import Any

from hearthmem.config import Config
from hearthmem.engine import HearthEngine

log = logging.getLogger(__name__)

SESSION_END_FLUSH_S = 5.0


class EngineUnavailableError(Exception):
    """Opening the engine failed (now, or earlier in this process: ``first`` is False)."""

    def __init__(self, reason: str, *, first: bool) -> None:
        super().__init__(reason)
        self.reason = reason
        self.first = first


class EngineRegistry:
    """Process-wide engines keyed by resolved DB path, reference-counted (D-033).

    Hermes builds a new provider object every time it loads one, and how often that happens per
    process isn't documented. Without this, every instance would open its own writer thread and
    NumPy index on the same file. The DB path is ``<hermes_home>/hearth/memory.db``, so it
    already encodes the profile: different profiles never share an engine.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, list[Any]] = {}  # key -> [engine, refcount]
        #: DB paths whose engine failed to open in this process, with the error (D-048). Not
        #: retried until the process restarts: Hermes makes many provider instances per process,
        #: and each retry of a failing migration would write another backup file.
        self._failed: dict[str, str] = {}

    @staticmethod
    def key(config: Config) -> str:
        return str(config.resolved_db_path.resolve())

    def acquire(self, config: Config, factory: Callable[[Config], HearthEngine]) -> HearthEngine:
        """The open engine for this DB, or a new one. Raises ``EngineUnavailableError`` if opening
        it already failed in this process, without trying again."""
        k = self.key(config)
        with self._lock:
            if k in self._failed:
                raise EngineUnavailableError(self._failed[k], first=False)
            entry = self._entries.get(k)
            if entry is None:
                try:
                    engine_new = factory(config)
                except Exception as exc:
                    self._failed[k] = f"{type(exc).__name__}: {exc}"
                    raise EngineUnavailableError(self._failed[k], first=True) from exc
                entry = [engine_new, 0]
                self._entries[k] = entry
            elif entry[0].config != config:
                log.info("hearth: reusing the open engine for %s (its config was loaded first)", k)
            entry[1] += 1
            engine: HearthEngine = entry[0]
            return engine

    def release(self, engine: HearthEngine) -> bool:
        """Drop one reference; close the engine when it was the last. Returns True if closed."""
        k = self.key(engine.config)
        with self._lock:
            entry = self._entries.get(k)
            if entry is None or entry[0] is not engine:
                return False
            entry[1] -= 1
            if entry[1] > 0:
                return False
            del self._entries[k]
        engine.close(timeout=SESSION_END_FLUSH_S)
        return True

    def forget_failures(self) -> None:
        """Allow another attempt (tests)."""
        with self._lock:
            self._failed.clear()

    def open_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def refcount(self, engine: HearthEngine) -> int:
        with self._lock:
            entry = self._entries.get(self.key(engine.config))
            return int(entry[1]) if entry is not None and entry[0] is engine else 0


ENGINES = EngineRegistry()
INSTANCE_IDS = itertools.count(1)
