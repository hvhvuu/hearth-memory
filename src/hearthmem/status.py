"""Provider status kept in the DB (``meta`` table), so it can be checked without Hermes's logs.

The Hermes adapter writes it at ``initialize()`` and again when the extraction self-test
finishes; ``hearth stats`` and ``hearth doctor`` read it (D-038). It never contains fact text.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from typing import Any

from .models import utc_now
from .store.base import MemoryStore

STATUS_META_KEY = "hermes_status"
_LOCK = threading.Lock()  # initialize() and the self-test job update it from different threads


def read_status(store: MemoryStore) -> dict[str, Any] | None:
    raw = store.get_meta(STATUS_META_KEY)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def update_status(store: MemoryStore, changes: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``changes`` into the record (nested ``self_test`` merged too) and stamp it."""
    with _LOCK:
        status = read_status(store) or {}
        for key, value in changes.items():
            if isinstance(value, Mapping) and isinstance(status.get(key), dict):
                status[key] = {**status[key], **value}
            else:
                status[key] = value
        status["updated_at"] = utc_now()
        store.set_meta(STATUS_META_KEY, json.dumps(status, sort_keys=True))
        return status


def summarize(status: Mapping[str, Any]) -> tuple[str, str]:
    """(level, one-line text) for ``hearth doctor``: level is ``ok`` or ``warn``."""
    test = status.get("self_test") or {}
    result = test.get("result", "unknown")
    head = (
        f"last Hermes start {status.get('started_at', '?')} | pid {status.get('pid', '?')} | "
        f"provider #{status.get('provider', '?')} | {status.get('engines_open', '?')} engine(s) open"
    )
    llm = f"LLM: {status.get('llm', '?')}"
    if result == "passed":
        return "ok", f"{head} | {llm} | self-test passed"
    if result == "failed":
        fallback = test.get("fallback") or "off"
        return (
            "warn",
            f"{head} | {llm} | self-test FAILED: {test.get('error', '?')} (now: {fallback})",
        )
    if result == "pending":
        return "warn", f"{head} | {llm} | self-test still pending (did Hermes exit early?)"
    return "ok", f"{head} | {llm} | self-test {result}"
