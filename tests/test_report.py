"""`hearth report`: local metrics table and the privacy-safe field snapshot (D-053)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hearthmem.config import Config
from hearthmem.engine import HearthEngine
from hearthmem.report import field_report
from hearthmem.store.sqlite import SQLiteStore
from tests.conftest import FIXED_NOW
from tests.fakes import FakeEmbedder, FakeLLM

SECRETS = ("Biscuit", "Denver", "dog", "Sam", "Seattle", "brother")


def make_engine(tmp_path: Path, llm: Any, **cfg: Any) -> HearthEngine:
    config = Config.load(data_dir=tmp_path, env={}, vector_backend="numpy", **cfg)
    return HearthEngine(config, embedder=FakeEmbedder(dim=64), llm=llm, clock=lambda: FIXED_NOW)


def test_report_counts_recalls_and_extractions_without_text(tmp_path: Path) -> None:
    llm = FakeLLM(
        responses={"Denver": {"facts": [{"text": "The user's brother lives in Denver."}]}}
    )
    with make_engine(tmp_path, llm) as e:  # prefetch_gate "personal"
        e.observe_turn("My brother moved to Denver last month", "Nice!", "s1")  # first: no decide
        e.observe_turn("ok thanks", "Sure.", "s1")  # skipped by the extraction gate
        assert e.flush(5)
        e.remember("The user's dog is named Biscuit.", decide=False)
        e.remember("Sam lives in Seattle.", subject="Sam", subject_type="person", decide=False)
        assert e.recall("what's my dog's name").facts  # injected
        assert not e.recall("what time is it").facts  # gated
        assert not e.recall("hi").facts  # gated too: the gate runs before the length check
        assert e.flush(5)
        report = field_report(e)

    rec = report["prefetch"]
    assert rec["recalls"] == 3
    assert rec["by_status"] == {"injected": 1, "gated": 2}
    assert rec["gate_skip_rate"] == round(2 / 3, 4)
    assert rec["injected_per_searched_turn"] >= 1
    assert rec["latency_ms_searched"]["p50"] is not None

    ext = report["extraction"]
    assert ext["failures"] == 0
    assert ext["by_status"].get("done") == 1
    assert ext["facts_written"] >= 1

    mem = report["memory"]
    assert mem["facts_current"] >= 3
    assert mem["episodes_user"] == 2
    assert report["window"]["until"].startswith("2026-11-15")

    text = json.dumps(report)
    for word in SECRETS:
        assert word not in text, word


def test_short_and_empty_recalls(tmp_path: Path) -> None:
    with make_engine(tmp_path, None, prefetch_gate="always") as e:
        e.recall("hi")
        e.recall("anything about quantum chromodynamics")  # empty store: searched, nothing found
        assert e.flush(5)
        rec = field_report(e)["prefetch"]
    assert rec["by_status"] == {"short": 1, "empty": 1}
    assert rec["gate_skip_rate"] == 0
    assert rec["injected_per_turn"] == 0


def test_extraction_failures_are_counted(tmp_path: Path) -> None:
    llm = FakeLLM(fail_times=1)
    with make_engine(tmp_path, llm) as e:
        e.observe_turn("I moved to Denver last month", "Nice!", "s1")
        assert e.flush(5)
        ext = field_report(e)["extraction"]
    assert ext["failures"] == 1
    assert ext["latency_ms_llm_turns"]["p50"] is not None


def test_empty_report(tmp_path: Path) -> None:
    with make_engine(tmp_path, None) as e:
        report = field_report(e)
    assert report["prefetch"]["recalls"] == 0
    assert report["prefetch"]["gate_skip_rate"] is None
    assert report["prefetch"]["latency_ms_all"] == {"p50": None, "p95": None, "max": None}
    assert report["extraction"]["jobs"] == 0
    assert report["provider"] is None


def test_prune_metrics_by_age_and_cap(store: SQLiteStore) -> None:
    for day in range(1, 6):
        store.add_metric("recall", 10.0, 1, "injected", f"2026-11-0{day}T00:00:00Z")
    assert store.prune_metrics("2026-11-03T00:00:00Z") == 2
    assert len(store.metrics_since("2026-01-01T00:00:00Z")) == 3
    assert store.prune_metrics("2026-01-01T00:00:00Z", keep_max=1) == 2
    assert [r[0] for r in store.metrics_since("2026-01-01T00:00:00Z")] == ["2026-11-05T00:00:00Z"]


def test_consolidation_prunes_old_metrics(tmp_path: Path) -> None:
    with make_engine(tmp_path, None) as e:
        e.store.add_metric("recall", 5.0, 0, "gated", "2020-01-01T00:00:00Z")
        e.store.add_metric("recall", 5.0, 0, "gated", "2026-11-14T00:00:00Z")
        e.consolidate()
        rows = e.store.metrics_since("2000-01-01T00:00:00Z")
    assert [r[0] for r in rows] == ["2026-11-14T00:00:00Z"]
