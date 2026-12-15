"""v0.3 stage 2: nightly consolidation (D-049)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hearthmem import Config, HearthEngine, cli
from hearthmem import engine as engine_mod
from hearthmem.consolidate import (
    CONSOLIDATION_META_KEY,
    FORGOTTEN,
    SUMMARY_PREFIX,
    is_due,
    key_tokens,
    merge_blocker,
    plan_merges,
    window_start,
)
from hearthmem.models import Fact, format_ts
from tests.fakes import FakeEmbedder

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
DIM = 64
CONFIG_FIELDS = {f.name for f in fields(Config)}


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock(NOW)


@pytest.fixture
def make_engine(
    tmp_path: Path, backend: str, clock: Clock
) -> Iterator[Callable[..., HearthEngine]]:
    engines: list[HearthEngine] = []

    def make(**kw: Any) -> HearthEngine:
        cfg_kw = {k: kw.pop(k) for k in list(kw) if k in CONFIG_FIELDS}
        cfg = Config.load(
            data_dir=tmp_path, env={}, vector_backend=backend, prefetch_gate="always", **cfg_kw
        )
        eng = HearthEngine(cfg, embedder=FakeEmbedder(dim=DIM), llm=None, clock=clock, **kw)
        engines.append(eng)
        return eng

    yield make
    for e in engines:
        e.close()


def unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def near(v: np.ndarray, cos: float, seed: int = 99) -> np.ndarray:
    """A unit vector with exactly ``cos`` similarity to unit vector ``v``."""
    r = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    r -= r.dot(v) * v
    r /= np.linalg.norm(r)
    out = cos * v + np.sqrt(1 - cos**2) * r
    return (out / np.linalg.norm(out)).astype(np.float32)


def add(
    eng: HearthEngine,
    text: str,
    vec: np.ndarray,
    *,
    subject: int | None = 1,
    created: str = "2026-12-01T00:00:00Z",
    **kw: Any,
) -> Fact:
    f = Fact(None, text, subject, created_at=created, **kw)
    eng.store.add_fact(f, vec)
    return f


def snapshot(eng: HearthEngine) -> dict[str, Any]:
    """Every table consolidation may touch, minus the run record itself."""
    conn = sqlite3.connect(eng.config.resolved_db_path)
    try:
        out = {
            t: conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
            for t in ("facts", "relations", "episodes", "audit", "profile", "fact_embeddings")
        }
        out["meta"] = conn.execute(
            "SELECT * FROM meta WHERE key != ? ORDER BY 1", (CONSOLIDATION_META_KEY,)
        ).fetchall()
        return out
    finally:
        conn.close()


def audit_ops(eng: HearthEngine) -> list[tuple[str, int]]:
    conn = sqlite3.connect(eng.config.resolved_db_path)
    try:
        return [(r[0], r[1]) for r in conn.execute("SELECT op, fact_id FROM audit ORDER BY id")]
    finally:
        conn.close()


# ---------------------------------------------------------------- 1. expire
def test_expire_closes_due_temporary_facts(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine()
    due = add(
        eng, "The user parked on level 3.", unit(1), durability="temporary",
        expires_at="2026-12-14T06:00:00Z",
    )  # fmt: skip
    later = add(
        eng, "The user is in Lisbon this week.", unit(2), durability="temporary",
        expires_at="2026-12-20T00:00:00Z",
    )  # fmt: skip
    durable = add(eng, "The user likes jazz.", unit(3))

    report = eng.consolidate()
    assert report.expired == 1
    [d, lt, du] = eng.store.get_facts([due.id or 0, later.id or 0, durable.id or 0])
    assert d.valid_to == "2026-12-14T06:00:00Z" and d.superseded_by is None
    assert lt.valid_to is None and du.valid_to is None
    assert ("expire", due.id) in audit_ops(eng)
    assert due.id in [f.id for f in eng.store.timeline(1)]  # history keeps it


def test_expire_closes_relations_of_the_fact(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine()
    place = eng.store.upsert_entity("Lisbon", "place")
    f = add(
        eng, "The user is in Lisbon right now.", unit(1), durability="temporary",
        expires_at="2026-12-14T06:00:00Z",
    )  # fmt: skip
    eng.store.upsert_relation(1, "located_in", place, f.id)
    eng.consolidate()
    assert eng.store.neighbors(1, depth=1, current_only=True) == []


# ---------------------------------------------------------------- 2. dedupe
def test_dedupe_supersedes_older_into_newer(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine()
    base = unit(1)
    old = add(eng, "The user likes jazz.", base, created="2026-11-01T00:00:00Z")
    new = add(eng, "The user likes jazz music.", near(base, 0.95), created="2026-12-01T00:00:00Z")
    other = add(eng, "The user's dog is named Biscuit.", unit(2))
    dog = eng.store.upsert_entity("Biscuit", "pet")
    eng.store.upsert_relation(1, "has_pet", dog, old.id)

    report = eng.consolidate()
    assert report.merged == 1 and report.merges == [(old.id, new.id)]
    [o, n, x] = eng.store.get_facts([old.id or 0, new.id or 0, other.id or 0])
    assert o.superseded_by == new.id and o.valid_to == new.created_at
    assert n.is_current and x.is_current
    assert ("merge", old.id) in audit_ops(eng)
    # the relation now points at the surviving fact
    [(rel, _)] = eng.store.neighbors(1, depth=1, current_only=True)
    assert rel.fact_id == new.id
    # the merged fact is gone from search, still in the timeline
    q = eng.embedder.embed_query("jazz")
    assert old.id not in [i for i, _ in eng.store.search_vector(q, k=10)]
    assert old.id in [f.id for f in eng.store.timeline(1)]


def test_dedupe_chain_collapses_onto_newest(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine()
    base = unit(1)
    a = add(eng, "The user likes jazz.", base, created="2026-10-01T00:00:00Z")
    b = add(eng, "The user enjoys jazz.", near(base, 0.97, 5), created="2026-11-01T00:00:00Z")
    c = add(eng, "The user likes jazz music.", near(base, 0.96, 6), created="2026-12-01T00:00:00Z")
    report = eng.consolidate()
    assert report.merged == 2
    assert {o for o, _ in report.merges} == {a.id, b.id}
    assert all(into == c.id for _, into in report.merges)


def test_dedupe_respects_threshold_and_subject(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine(dedupe_threshold=0.95)
    sam = eng.store.upsert_entity("Sam", "person")
    base = unit(1)
    add(eng, "The user likes jazz.", base, created="2026-11-01T00:00:00Z")
    add(eng, "The user likes jazz music.", near(base, 0.94), created="2026-12-01T00:00:00Z")
    add(eng, "Sam likes jazz.", near(base, 0.99, 7), subject=sam)
    report = eng.consolidate()
    assert report.merged == 0
    assert eng.stats()["facts_current"] == 3


@pytest.mark.parametrize(
    ("older", "newer", "why"),
    [
        ("The user's brother lives in Boulder.", "The user's brother lives in Denver.", "names"),
        ("The user parked on level 3.", "The user parked on level 5.", "numbers"),
        ("The user is vegetarian.", "The user is no longer vegetarian.", "negation"),
        ("The user's brother lives in Denver.", "The user's sister lives in Denver.", "people"),
        ("The user's dog is named Biscuit.", "The user's cat is named Biscuit.", "pets"),
    ],
)
def test_dedupe_guards_keep_contradictions_apart(
    make_engine: Callable[..., HearthEngine], older: str, newer: str, why: str
) -> None:
    eng = make_engine()
    base = unit(1)
    o = add(eng, older, base, created="2026-11-01T00:00:00Z")
    n = add(eng, newer, near(base, 0.99), created="2026-12-01T00:00:00Z")
    report = eng.consolidate()
    assert report.merged == 0 and report.blocked_merges == 1, why
    assert all(f.is_current for f in eng.store.get_facts([o.id or 0, n.id or 0]))


def test_durable_fact_never_merges_into_temporary() -> None:
    durable = Fact(1, "The user lives in Denver.", 1, created_at="2026-01-01T00:00:00Z")
    temp = Fact(
        2, "The user is in Denver.", 1, created_at="2026-12-01T00:00:00Z",
        durability="temporary", expires_at="2026-12-15T00:00:00Z",
    )  # fmt: skip
    assert merge_blocker(durable, temp) == "durable into temporary"
    assert merge_blocker(temp, durable) is None
    v = unit(1)
    merges, blocked = plan_merges([durable, temp], {1: v, 2: v}, 0.92)
    assert merges == [] and blocked == 1


def test_key_tokens() -> None:
    assert key_tokens("User's brother lives in Boulder") == {"boulder"}
    assert key_tokens("The user's PIN hint is 4,812 and flight UA 921") == {
        "4812", "921", "pin", "ua",
    }  # fmt: skip
    assert key_tokens("The user likes jazz.") == set()


# ---------------------------------------------------------------- 3. episodes
def test_episode_retention(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine()
    s = eng.store
    old = format_ts(NOW - timedelta(days=40))
    recent = format_ts(NOW - timedelta(days=5))
    # produced a fact -> summarized (and its assistant reply deleted)
    u1, a1 = s.add_turn("s", "my sister Ana moved to Porto", "Nice!", ts=old)
    s.mark_episode(u1, 1)
    add(eng, "The user's sister Ana lives in Porto.", unit(1), source_episode=u1)
    # skipped by the gate -> deleted with its reply
    u2, a2 = s.add_turn("s", "turn on the lights", "Done.", ts=old)
    s.mark_episode(u2, 2, reason="device action")
    # still pending -> untouched, and so is the reply it will be extracted with
    u3, a3 = s.add_turn("s", "I started learning piano", "Cool.", ts=old)
    # redacted by forget -> stays redacted
    u4, a4 = s.add_turn("s", "secret thing", "ok", ts=old)
    add(eng, "The user has a secret.", unit(2), source_episode=u4)
    with sqlite3.connect(eng.config.resolved_db_path) as conn:
        conn.execute("UPDATE episodes SET text = ?, extracted = 1 WHERE id = ?", (FORGOTTEN, u4))
    # recent -> untouched
    u5, a5 = s.add_turn("s", "I like tea", "Noted.", ts=recent)
    s.mark_episode(u5, 1)

    report = eng.consolidate()
    eps = {e.id: e for e in s.get_episodes([u1, a1, u2, a2, u3, a3, u4, a4, u5, a5])}
    assert eps[u1].text == SUMMARY_PREFIX + "The user's sister Ana lives in Porto."
    assert eps[u4].text == FORGOTTEN
    assert a1 not in eps and u2 not in eps and a2 not in eps and a4 not in eps
    assert eps[u3].text == "I started learning piano" and eps[u3].extracted == 0
    assert eps[a3].text == "Cool."
    assert eps[u5].text == "I like tea" and eps[a5].text == "Noted."
    assert report.episodes_summarized == 2 and report.episodes_deleted == 4
    assert [e.id for e in s.pending_episodes()] == [u3]


def test_summary_is_truncated(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine()
    u, _ = eng.store.add_turn("s", "lots", "ok", ts=format_ts(NOW - timedelta(days=60)))
    eng.store.mark_episode(u, 1)
    for i in range(30):
        add(eng, f"The user fact number {i} is quite a long statement.", unit(i), source_episode=u)
    eng.consolidate()
    [ep] = eng.store.get_episodes([u])
    assert ep.text.startswith(SUMMARY_PREFIX) and len(ep.text) <= 300 and ep.text.endswith("…")


# ---------------------------------------------------------------- 4/5. profile, idempotence
def test_second_run_changes_nothing(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine()
    base = unit(1)
    add(eng, "The user likes jazz.", base, created="2026-11-01T00:00:00Z", kind="preference")
    add(eng, "The user likes jazz music.", near(base, 0.95), kind="preference")
    add(
        eng, "The user parked on level 3.", unit(2), durability="temporary",
        expires_at="2026-12-14T06:00:00Z",
    )  # fmt: skip
    u, _ = eng.store.add_turn("s", "hi", "hello", ts=format_ts(NOW - timedelta(days=40)))
    eng.store.mark_episode(u, 2, reason="no personal content")

    first = eng.consolidate()
    assert first.changed and first.profile_changed
    before = snapshot(eng)
    second = eng.consolidate()
    assert not second.changed
    assert (second.expired, second.merged, second.episodes_deleted) == (0, 0, 0)
    assert snapshot(eng) == before


def test_dry_run_writes_nothing(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine()
    base = unit(1)
    add(eng, "The user likes jazz.", base, created="2026-11-01T00:00:00Z", kind="preference")
    add(eng, "The user likes jazz music.", near(base, 0.95), kind="preference")
    add(
        eng, "The user parked on level 3.", unit(2), durability="temporary",
        expires_at="2026-12-14T06:00:00Z",
    )  # fmt: skip
    before = snapshot(eng)
    report = eng.consolidate(dry_run=True)
    assert (report.expired, report.merged, report.profile_changed) == (1, 1, True)
    assert snapshot(eng) == before
    assert eng.store.get_meta(CONSOLIDATION_META_KEY) is None


def test_rebuild_profile_writes_only_when_text_changes(
    make_engine: Callable[..., HearthEngine],
) -> None:
    eng = make_engine()
    add(eng, "The user prefers short answers.", unit(1), kind="instruction")
    eng.rebuild_profile()
    stamp = snapshot(eng)["profile"]
    eng.rebuild_profile()
    assert snapshot(eng)["profile"] == stamp


def test_run_is_recorded_and_shown_in_stats(
    make_engine: Callable[..., HearthEngine],
) -> None:
    eng = make_engine()
    add(
        eng, "The user parked on level 3.", unit(2), durability="temporary",
        expires_at="2026-12-14T06:00:00Z",
    )  # fmt: skip
    eng.consolidate()
    rec = eng.stats()["consolidation"]
    assert rec["last_run"] == "2026-12-14T12:00:00Z" and rec["trigger"] == "manual"
    assert rec["expired"] == 1 and rec["merged"] == 0 and "merges" not in rec


# ---------------------------------------------------------------- scheduling
def local(y: int, mo: int, d: int, h: int, mi: int = 0) -> datetime:
    return datetime(y, mo, d, h, mi).astimezone()  # naive -> this machine's local time


def test_window_and_due() -> None:
    assert window_start(local(2026, 12, 14, 2, 59), 3) == local(2026, 12, 13, 3)
    assert window_start(local(2026, 12, 14, 3, 0), 3) == local(2026, 12, 14, 3)
    assert is_due(None, local(2026, 12, 14, 1), 3)
    ran = {"last_run": format_ts(local(2026, 12, 14, 3, 5))}
    assert not is_due(ran, local(2026, 12, 14, 23), 3)
    assert not is_due(ran, local(2026, 12, 15, 2, 59), 3)
    assert is_due(ran, local(2026, 12, 15, 3, 0), 3)
    assert is_due({"last_run": "garbage"}, local(2026, 12, 15, 3), 3)


def test_engine_runs_once_per_day_on_activity(
    make_engine: Callable[..., HearthEngine], clock: Clock
) -> None:
    clock.now = local(2026, 12, 14, 10)
    eng = make_engine(auto_consolidate=True)
    assert eng.store.get_meta(CONSOLIDATION_META_KEY) is None  # opening the engine doesn't run it
    eng.search("anything")
    assert eng.flush(5)
    first = json.loads(eng.store.get_meta(CONSOLIDATION_META_KEY) or "{}")
    assert first["trigger"] == "auto"

    clock.now = local(2026, 12, 15, 2, 30)  # same consolidation day
    eng.recall("anything else")
    eng.observe_turn("hello", "hi")
    assert eng.flush(5)
    assert json.loads(eng.store.get_meta(CONSOLIDATION_META_KEY) or "{}") == first

    clock.now = local(2026, 12, 15, 3, 1)  # next one
    eng.remember("The user likes tea.")
    assert eng.flush(5)
    second = json.loads(eng.store.get_meta(CONSOLIDATION_META_KEY) or "{}")
    assert second["last_run"] > first["last_run"]


def test_engine_skips_if_another_process_already_ran(
    make_engine: Callable[..., HearthEngine], clock: Clock
) -> None:
    clock.now = local(2026, 12, 14, 10)
    other = make_engine()
    other.consolidate()  # e.g. `hearth consolidate` from the CLI
    stamp = other.store.get_meta(CONSOLIDATION_META_KEY)
    clock.now = local(2026, 12, 14, 11)
    eng = make_engine(auto_consolidate=True)
    eng.search("x")
    assert eng.flush(5)
    assert eng.store.get_meta(CONSOLIDATION_META_KEY) == stamp


def test_auto_off_by_default(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine()
    eng.search("x")
    eng.observe_turn("a", "b")
    assert eng.flush(5)
    assert eng.store.get_meta(CONSOLIDATION_META_KEY) is None


def test_failed_run_does_not_retry_in_a_loop(
    make_engine: Callable[..., HearthEngine], monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = make_engine(auto_consolidate=True)
    calls: list[str] = []

    def boom(*a: Any, **k: Any) -> None:
        calls.append("x")
        raise RuntimeError("disk full")

    monkeypatch.setattr(engine_mod._consolidate, "consolidate", boom)
    for _ in range(3):
        eng.search("x")
        assert eng.flush(5)
    assert calls == ["x"] and eng.writer.failures == 0


# ---------------------------------------------------------------- CLI + config
def test_cli_consolidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def factory(model_name: str = "x", *, dim: int = 384, **_: Any) -> FakeEmbedder:
        return FakeEmbedder(dim=dim, model_name="fake-cli")

    monkeypatch.setattr(engine_mod, "FastEmbedEmbedder", factory)
    monkeypatch.setattr(cli, "FastEmbedEmbedder", factory)
    assert cli.main(["--data-dir", str(tmp_path), "init", "--no-model"]) == 0
    assert cli.main(["--data-dir", str(tmp_path), "consolidate", "--dry-run"]) == 0
    assert "dry run, nothing written" in capsys.readouterr().out
    assert cli.main(["--data-dir", str(tmp_path), "consolidate", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["merged"] == 0
    assert cli.main(["--data-dir", str(tmp_path), "stats", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["consolidation"]["trigger"] == "manual"


def test_config_keys(tmp_path: Path) -> None:
    cfg = Config.load(data_dir=tmp_path, env={"HEARTH_CONSOLIDATE_AUTO": "off"})
    assert cfg.consolidate_auto is False and cfg.dedupe_threshold == 0.92
    assert Config.load(data_dir=tmp_path, env={"HEARTH_GRAPH_HOP": "yes"}).graph_hop is True
    from hearthmem.errors import ConfigError

    with pytest.raises(ConfigError):
        Config.load(data_dir=tmp_path, env={"HEARTH_CONSOLIDATE_AUTO": "maybe"})
    with pytest.raises(ConfigError):
        Config.load(data_dir=tmp_path, env={}, consolidate_hour=24)


def test_plan_merges_is_the_same_across_block_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    import hearthmem.consolidate as mod

    rng = np.random.default_rng(3)
    base = [unit(i) for i in range(6)]
    facts, vectors = [], {}
    for i in range(40):  # clusters of near-duplicates, created over 40 days
        fid = i + 1
        facts.append(Fact(fid, f"The user likes thing {i % 6}.", 1,
                          created_at=format_ts(NOW - timedelta(days=40 - i))))  # fmt: skip
        noise = rng.standard_normal(DIM).astype(np.float32) * 0.02
        vectors[fid] = base[i % 6] + noise
    expected = plan_merges(facts, vectors, 0.9)
    monkeypatch.setattr(mod, "_BLOCK", 3)
    assert plan_merges(facts, vectors, 0.9) == expected
    assert len(expected[0]) == 34  # every cluster collapses onto its newest fact
