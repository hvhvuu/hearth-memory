"""Schema v1 -> v2 (v0.3): backup first, idempotent, safe with two processes, data kept (D-044)."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pytest

from hearthmem import Config, HearthEngine
from hearthmem.errors import StoreError
from hearthmem.models import Fact
from hearthmem.store import SQLiteStore
from hearthmem.store import migrations as mig
from tests.fakes import FakeEmbedder

DIM = 64
EMB = FakeEmbedder(dim=DIM)


def make_v1_db(path: Path, emb: FakeEmbedder = EMB) -> None:
    """A schema-v1 database shaped like v0.2.2 leaves it: facts with history, relations, audit
    rows (including a forget), gated/pending/done episodes, a profile and the status record."""
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(mig.MIGRATIONS[0]())
    conn.execute("PRAGMA user_version = 1")
    now = "2026-11-20T10:00:00Z"
    conn.executemany(
        "INSERT INTO meta(key, value) VALUES (?, ?)",
        [
            ("embedding_model", emb.model_name),
            ("embedding_dim", str(emb.dim)),
            ("created_at", now),
            ("hearth_version", "0.2.2"),
            ("vec_gen", "3"),
            ("vec_dirty", "0"),
            ("hermes_status", json.dumps({"pid": 1, "provider": 15, "engines_open": 1})),
        ],
    )
    conn.execute(
        "INSERT INTO entities(name, type, aliases, created_at) VALUES ('Sam', 'person', '[]', ?)",
        (now,),
    )
    facts = [
        (1, "The user drinks oat milk lattes.", 1, "preference", None, 2),
        (2, "The user drinks black coffee now.", 1, "preference", None, None),
        (3, "The user's brother Sam lives in Denver.", 1, "relationship", None, None),
        (4, "Sam works as a software engineer.", 2, "attribute", None, None),
    ]
    for fid, text, sid, kind, vt, sup in facts:
        conn.execute(
            "INSERT INTO facts(id, text, subject_id, kind, valid_to, superseded_by, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (fid, text, sid, kind, vt or (now if sup else None), sup, now),
        )
        vec = emb.embed_passages([text])[0].astype("<f4").tobytes()
        conn.execute("INSERT INTO fact_embeddings(fact_id, embedding) VALUES (?, ?)", (fid, vec))
    conn.execute(
        "INSERT INTO relations(src_id, rel, dst_id, fact_id, valid_from) "
        "VALUES (1, 'sibling_of', 2, 3, ?)",
        (now,),
    )
    conn.executemany(
        "INSERT INTO audit(op, fact_id, before, after, reason, ts) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("add", 1, None, '{"id": 1}', None, now),
            ("update", 1, '{"id": 1}', '{"id": 2}', "update", now),
            ("forget", 9, '{"id": 9, "sha256": "ab"}', None, "user request", now),
        ],
    )
    conn.executemany(
        "INSERT INTO episodes(session_id, role, text, ts, extracted) VALUES (?, ?, ?, ?, ?)",
        [
            ("s", "user", "turn off the lights", now, 2),
            ("s", "assistant", "Done.", now, 1),
            ("s", "user", "my brother lives in Denver", now, 1),
            ("s", "assistant", "Nice.", now, 1),
            ("s", "user", "I think my sister is visiting", now, 0),
            ("s", "assistant", "Fun.", now, 1),
        ],
    )
    conn.execute(
        "INSERT INTO profile(key, text, updated_at) VALUES ('core', 'What you know...', ?)", (now,)
    )
    conn.close()


def open_store(path: Path, backend: str = "numpy") -> SQLiteStore:
    return SQLiteStore(
        path, embedding_model=EMB.model_name, embedding_dim=DIM, vector_backend=backend
    )


def backups(path: Path) -> list[Path]:
    return sorted(path.parent.glob(f"{path.name}.bak-*"))


def test_v1_database_is_backed_up_then_migrated(tmp_path: Path, backend: str) -> None:
    db = tmp_path / "memory.db"
    make_v1_db(db)
    with open_store(db, backend) as store:
        assert store.migration is not None
        assert store.migration["from"] == 1 and store.migration["to"] == 2
        [bak] = backups(db)
        assert bak.name.startswith("memory.db.bak-v1-") and store.migration["backup"] == str(bak)
        # the backup is the untouched v1 database
        old = sqlite3.connect(bak)
        assert old.execute("PRAGMA user_version").fetchone()[0] == 1
        assert old.execute("SELECT count(*) FROM facts").fetchone()[0] == 4
        old.close()
        # everything carried over; old facts are durable with no expiry
        assert store.stats()["schema_version"] == 2
        assert [f.id for f in store.all_facts(current_only=True)] == [2, 3, 4]
        assert all(f.durability == "durable" and f.expires_at is None for f in store.all_facts())
        assert store.get_meta("hermes_status") is not None
        assert store.get_profile() == "What you know..."
        assert [f.id for f in store.timeline(1)] == [1, 2, 3]
        assert store.neighbors(1)[0][1].name == "Sam"
        assert [ep.extracted for ep in store.get_episodes([1, 3, 5])] == [2, 1, 0]
        # search still works on the carried-over vectors
        hits = store.search_vector(EMB.embed_query("where does Sam live"), k=2)
        assert hits and hits[0][0] == 3
        assert store.search_text("coffee", k=5) == [(2, store.search_text("coffee", k=5)[0][1])]
    conn = sqlite3.connect(db)
    ops = [r[0] for r in conn.execute("SELECT op FROM audit ORDER BY id")]
    assert ops == ["add", "update", "forget"]
    # the new audit op is allowed now
    conn.execute("INSERT INTO audit(op, fact_id, ts) VALUES ('expire', 1, '2026-12-01T00:00:00Z')")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(episodes)")}
    assert "gate_reason" in cols
    # the local metrics table for `hearth report` starts empty
    assert conn.execute("SELECT count(*) FROM metrics").fetchone()[0] == 0
    conn.close()


def test_migration_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    make_v1_db(db)
    open_store(db).close()
    with open_store(db) as store:
        assert store.migration is None  # nothing to do the second time
    assert len(backups(db)) == 1


def test_new_database_needs_no_backup(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    with open_store(db) as store:
        assert store.migration is None and store.stats()["schema_version"] == 2
    assert backups(db) == []


def test_two_processes_upgrading_at_once(tmp_path: Path) -> None:
    """Hermes and the CLI may open a v1 file at the same moment: one migrates, the other
    re-checks the version inside its lock and skips the step (no "duplicate column")."""
    db = tmp_path / "memory.db"
    make_v1_db(db)
    errors: list[BaseException] = []
    start = threading.Barrier(2)

    def worker() -> None:
        try:
            start.wait()
            open_store(db).close()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert errors == []
    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    conn.close()


def test_failed_backup_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "memory.db"
    make_v1_db(db)

    def boom(self: SQLiteStore, a: int, b: int) -> None:
        raise StoreError("disk full")

    monkeypatch.setattr(SQLiteStore, "_backup_before_migrate", boom)
    with pytest.raises(StoreError, match="disk full"):
        open_store(db)
    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    conn.close()


def test_failed_step_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "memory.db"
    make_v1_db(db)
    broken = mig.SCHEMA_V2 + "\nTHIS IS NOT SQL;\n"
    monkeypatch.setattr(mig, "MIGRATIONS", [mig._schema_v1, lambda: broken])
    with pytest.raises(StoreError, match="migration to schema v2 failed"):
        open_store(db)
    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    cols = {r[1] for r in conn.execute("PRAGMA table_info(facts)")}
    assert "expires_at" not in cols  # the ALTERs before the bad statement were rolled back
    assert conn.execute("SELECT count(*) FROM audit").fetchone()[0] == 3
    conn.close()
    assert len(backups(db)) == 1  # the backup was still taken first


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    open_store(db).close()
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    with pytest.raises(StoreError, match="newer than this Hearth"):
        open_store(db)


def test_split_statements_keeps_trigger_bodies_whole() -> None:
    stmts = mig.split_statements(mig.MIGRATIONS[0]())
    triggers = [s for s in stmts if s.lstrip().upper().startswith("CREATE TRIGGER")]
    assert len(triggers) == 3 and all(s.rstrip().endswith("END;") for s in triggers)
    with pytest.raises(StoreError, match="incomplete"):
        mig.split_statements("CREATE TABLE t (x")


def test_engine_on_a_migrated_v1_db_extracts_temporary_facts(tmp_path: Path) -> None:
    """End to end: a v0.2.2 database keeps working, and new facts carry an expiry."""
    make_v1_db(tmp_path / "memory.db")
    cfg = Config.load(data_dir=tmp_path, env={}, prefetch_gate="always")
    with HearthEngine(cfg, embedder=EMB, llm=None) as eng:
        assert "black coffee" in eng.recall("what coffee do I drink").block
        fact = Fact(
            id=None,
            text="The user parked on level 3.",
            subject_id=1,
            durability="temporary",
            expires_at="2099-01-01T00:00:00Z",
        )
        eng.store.add_fact(fact, np.asarray(EMB.embed_passages([fact.text])[0]))
        assert "level 3" in eng.recall("which level am I parked on").block
