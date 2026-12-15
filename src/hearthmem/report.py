"""``hearth report``: a privacy-safe snapshot of live use (v0.3, D-053).

Numbers only: counts from the database and timings from the local ``metrics`` table (recall and
extraction, kept for ``episode_retention_days``). No fact text, episode text, entity names,
paths or endpoint URLs. Nothing is sent anywhere; the file is written where you ask, and you
decide whether to commit it (as ``bench/results/field-*.json``).
"""

from __future__ import annotations

import statistics
from collections import Counter
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from .consolidate import last_run
from .models import format_ts
from .status import read_status

if TYPE_CHECKING:
    from .engine import HearthEngine

#: Fields of the Hermes status record that are safe to share (the ``llm`` field can name a host).
_STATUS_FIELDS = {
    "started_at": "started_at",
    "provider": "provider_instance",  # per-process counter: #N providers created so far
    "engines_open": "engines_open",
}


def _pcts(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=float)
    return {
        "p50": round(float(statistics.median(values)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(arr.max()), 2),
    }


def field_report(engine: HearthEngine, days: int | None = None) -> dict[str, Any]:
    days = days or engine.config.episode_retention_days
    now = engine.now()
    since = format_ts(now - timedelta(days=days))
    store = engine.store
    rows = store.metrics_since(since)
    recalls = [r for r in rows if r[1] == "recall"]
    extracts = [r for r in rows if r[1] == "extract"]
    recall_status = Counter(r[4] for r in recalls)
    searched = [r for r in recalls if r[4] in ("injected", "empty")]
    n_recalls = len(recalls)
    extract_status = Counter(r[4] for r in extracts)
    llm_runs = [r for r in extracts if r[4] in ("done", "failed")]
    stats = store.stats()
    status = read_status(store) or {}
    self_test = status.get("self_test") or {}
    return {
        "window": {"days": days, "since": since, "until": format_ts(now)},
        "db": {
            "schema_version": stats.get("schema_version"),
            "size_bytes": stats.get("db_size_bytes"),
            "vector_backend": stats.get("vector_backend"),
            "embedding_model": stats.get("embedding_model"),
        },
        "memory": store.field_counts(),
        "prefetch": {
            "recalls": n_recalls,
            "by_status": dict(recall_status),
            "gate_skip_rate": round(recall_status["gated"] / n_recalls, 4) if n_recalls else None,
            "injected_per_turn": (
                round(sum(r[3] or 0 for r in recalls) / n_recalls, 3) if n_recalls else None
            ),
            "injected_per_searched_turn": (
                round(sum(r[3] or 0 for r in searched) / len(searched), 3) if searched else None
            ),
            "latency_ms_searched": _pcts([r[2] for r in searched if r[2] is not None]),
            "latency_ms_all": _pcts([r[2] for r in recalls if r[2] is not None]),
        },
        "extraction": {
            "jobs": len(extracts),
            "by_status": dict(extract_status),
            "failures": extract_status["failed"],
            "facts_written": sum(r[3] or 0 for r in extracts),
            "latency_ms_llm_turns": _pcts([r[2] for r in llm_runs if r[2] is not None]),
        },
        "consolidation": last_run(engine),
        "provider": {
            **{name: status[k] for k, name in _STATUS_FIELDS.items() if k in status},
            "self_test": self_test.get("result"),
        }
        if status
        else None,
    }
