from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pytest

from hearthmem.errors import ModelMismatchError, StoreError
from hearthmem.models import Episode, Fact
from hearthmem.store import SQLiteStore, sanitize_fts_query
from hearthmem.store.migrations import LATEST_VERSION
from tests.conftest import SQLITE_VEC
from tests.fakes import FakeEmbedder


def add(store: SQLiteStore, emb: FakeEmbedder, text: str, subject_id: int | None = 1, **kw) -> int:
    return store.add_fact(
        Fact(id=None, text=text, subject_id=subject_id, **kw), emb.embed_passages([text])[0]
    )


def raw_bytes(path: Path) -> bytes:
    data = b""
    for suffix in ("", "-wal"):
        p = Path(f"{path}{suffix}")
        if p.exists():
            data += p.read_bytes()
    return data


# ---------------------------------------------------------------- schema / meta
def test_new_db_is_migrated_and_seeded(store: SQLiteStore) -> None:
    conn = sqlite3.connect(store.path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == LATEST_VERSION == 2
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("SELECT name, type FROM entities").fetchall() == [("user", "self")]
    meta = dict(conn.execute("SELECT key, value FROM meta"))
    assert meta["embedding_model"] == store.embedding_model
    assert meta["embedding_dim"] == str(store.embedding_dim)
    conn.close()


def test_reopen_same_model_ok_and_mismatch_raises(db_path: Path, embedder: FakeEmbedder) -> None:
    SQLiteStore(
        db_path, embedding_model="model-a", embedding_dim=64, vector_backend="numpy"
    ).close()
    SQLiteStore(
        db_path, embedding_model="model-a", embedding_dim=64, vector_backend="numpy"
    ).close()
    with pytest.raises(ModelMismatchError, match="hearth reindex"):
        SQLiteStore(db_path, embedding_model="model-b", embedding_dim=64, vector_backend="numpy")
    with pytest.raises(ModelMismatchError, match="dim 64"):
        SQLiteStore(db_path, embedding_model="model-a", embedding_dim=128, vector_backend="numpy")


def test_newer_schema_is_refused(db_path: Path) -> None:
    SQLiteStore(db_path, embedding_model="m", embedding_dim=8, vector_backend="numpy").close()
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    with pytest.raises(StoreError, match="newer"):
        SQLiteStore(db_path, embedding_model="m", embedding_dim=8, vector_backend="numpy")


def test_memory_path_rejected() -> None:
    with pytest.raises(StoreError):
        SQLiteStore(":memory:", embedding_model="m", embedding_dim=8)


def test_wrong_dimension_embedding_rejected(store: SQLiteStore) -> None:
    with pytest.raises(StoreError, match="dimension"):
        store.add_fact(Fact(None, "x", 1), np.ones(3, dtype=np.float32))


# ---------------------------------------------------------------- facts + search
def test_add_and_search_by_keyword(store: SQLiteStore, embedder: FakeEmbedder) -> None:
    fid = add(store, embedder, "The user lives in Boulder, Colorado.")
    add(store, embedder, "The user has a dog named Biscuit.")
    hits = store.search_text("where do I live? Boulder?", k=5)
    assert hits[0][0] == fid
    assert store.get_facts([fid])[0].text == "The user lives in Boulder, Colorado."
    # porter stemming: "living" matches "lives"
    assert store.search_text("living", k=5)[0][0] == fid


def test_search_vector_returns_nearest_first(store: SQLiteStore, embedder: FakeEmbedder) -> None:
    ids = [
        add(store, embedder, t)
        for t in (
            "The user likes jazz music.",
            "The user owns a red bicycle.",
            "The user's dog is named Biscuit.",
        )
    ]
    hits = store.search_vector(embedder.embed_query("what is my puppy called"), k=3)
    assert hits[0][0] == ids[2]
    assert [h[1] for h in hits] == sorted(h[1] for h in hits)
    assert 0.0 <= hits[0][1] <= 2.0


@pytest.mark.parametrize(
    "query",
    [
        '"',
        "-",
        ":",
        "*",
        "NEAR",
        "AND",
        "OR NOT",
        "near(a b)",
        "col:value",
        "^start",
        "a*",
        '"unbalanced',
        "foo-bar",
        "(a OR b)",
        "🔥🔥",
        "🐶 dog",
        "",
        "   ",
        "it's",
        "café crème",
        "SELECT * FROM facts; --",
        "NEAR/2",
        "\x00",
        "{x y}",
        "+plus",
        "''",
    ],
)
def test_fts_sanitizer_survives_hostile_input(
    store: SQLiteStore, embedder: FakeEmbedder, query: str
) -> None:
    add(store, embedder, "The user's dog loves the beach near Boulder.")
    result = store.search_text(query, k=5)
    assert isinstance(result, list)


def test_sanitizer_output_shape() -> None:
    assert sanitize_fts_query("") == ""
    assert sanitize_fts_query("what is it?") == ""  # all stopwords
    assert sanitize_fts_query("🔥🔥") == ""
    assert sanitize_fts_query('Boulder AND "Seattle" -NEAR') == '"boulder" OR "seattle" OR "near"'
    assert sanitize_fts_query("dog dog DOG") == '"dog"'


def test_find_fact_exact_text(store: SQLiteStore, embedder: FakeEmbedder) -> None:
    fid = add(store, embedder, "The user likes tea.")
    assert store.find_fact("the user likes  TEA.", 1) == fid
    assert store.find_fact("The user likes tea.", None) is None
    assert store.find_fact("The user likes coffee.", 1) is None


def test_get_facts_preserves_order_and_skips_unknown(
    store: SQLiteStore, embedder: FakeEmbedder
) -> None:
    a = add(store, embedder, "Fact a about apples.")
    b = add(store, embedder, "Fact b about bananas.")
    assert [f.id for f in store.get_facts([b, 999, a])] == [b, a]


# ---------------------------------------------------------------- supersede / retract
def test_supersede_seattle_to_boulder(store: SQLiteStore, embedder: FakeEmbedder) -> None:
    old = add(store, embedder, "The user lives in Seattle.")
    new_text = "The user moved to Boulder."
    new = store.supersede(
        old, Fact(None, new_text, None), embedder.embed_passages([new_text])[0], "moved"
    )

    old_f, new_f = store.get_facts([old, new])
    assert not old_f.is_current and old_f.superseded_by == new and old_f.valid_to
    assert new_f.is_current and new_f.subject_id == 1  # inherited

    assert [f for f, _ in store.search_text("Seattle Boulder", k=5)] == [new]
    assert store.search_text("Seattle", k=5, current_only=False)[0][0] == old
    vec_ids = [f for f, _ in store.search_vector(embedder.embed_query("lives in Seattle"), k=5)]
    assert old not in vec_ids and new in vec_ids

    assert [f.text for f in store.timeline(1)] == ["The user lives in Seattle.", new_text]
    assert [f.id for f in store.facts_about(1)] == [new]

    with pytest.raises(StoreError, match="not current"):
        store.supersede(old, Fact(None, "x y", None), embedder.embed_passages(["x y"])[0], "again")


def test_retract_is_soft(store: SQLiteStore, embedder: FakeEmbedder) -> None:
    fid = add(store, embedder, "The user plays the violin.")
    store.retract(fid, "user said they quit")
    assert store.search_text("violin", k=5) == []
    assert store.search_text("violin", k=5, current_only=False)[0][0] == fid
    assert [f.id for f in store.timeline(1)] == [fid]
    store.retract(fid, "again")  # no-op on non-current
    with pytest.raises(StoreError):
        store.retract(12345, "missing")


# ---------------------------------------------------------------- forget
def test_forget_hard_deletes_everywhere(
    store: SQLiteStore, embedder: FakeEmbedder, db_path: Path
) -> None:
    secret_word = "zanzibarquokka"
    text = f"The user's childhood nickname was {secret_word}."
    fid = add(store, embedder, text)
    keep = add(store, embedder, "The user likes hiking.")
    pet = store.upsert_entity("Biscuit", "pet")
    store.upsert_relation(1, "owns", pet, fact_id=fid)
    # an update audit row that mentions the fact too
    newer = store.supersede(
        fid,
        Fact(None, text + " Really.", None),
        embedder.embed_passages([text])[0],
        f"user repeated {secret_word}",
    )

    assert store.forget([fid, newer, 999], "user request").facts == 2

    assert store.get_facts([fid, newer]) == []
    assert store.search_text(secret_word, k=5, current_only=False) == []
    conn = sqlite3.connect(db_path)
    assert (
        conn.execute(
            "SELECT count(*) FROM fact_embeddings WHERE fact_id IN (?, ?)", (fid, newer)
        ).fetchone()[0]
        == 0
    )
    assert conn.execute("SELECT count(*) FROM relations").fetchone()[0] == 0
    audit_text = json.dumps(conn.execute("SELECT * FROM audit").fetchall())
    assert secret_word not in audit_text
    forget_rows = conn.execute(
        "SELECT fact_id, before, after FROM audit WHERE op = 'forget'"
    ).fetchall()
    assert {r[0] for r in forget_rows} == {fid, newer}
    assert all(r[2] is None and set(json.loads(r[1])) == {"id", "sha256"} for r in forget_rows)
    conn.close()
    vec_ids = [
        f for f, _ in store.search_vector(embedder.embed_query(text), k=10, current_only=False)
    ]
    assert fid not in vec_ids and newer not in vec_ids and keep in vec_ids

    store.close()
    assert secret_word.encode() not in raw_bytes(db_path), "fact text survived on disk"


@pytest.mark.skipif(not SQLITE_VEC, reason="sqlite-vec not loadable here")
def test_forget_removes_sqlite_vec_row(db_path: Path, embedder: FakeEmbedder) -> None:
    store = SQLiteStore(
        db_path,
        embedding_model=embedder.model_name,
        embedding_dim=embedder.dim,
        vector_backend="sqlite-vec",
    )
    fid = add(store, embedder, "The user is allergic to peanuts.")
    store.forget([fid], "test")
    conn = store._r()
    assert conn.execute("SELECT count(*) FROM facts_vec WHERE rowid = ?", (fid,)).fetchone()[0] == 0
    store.close()


def test_forget_nothing(store: SQLiteStore) -> None:
    assert store.forget([], "x").facts == 0
    assert store.forget([4242], "x").facts == 0


# ---------------------------------------------------------------- entities + graph
def test_upsert_entity_is_idempotent_and_merges_aliases(store: SQLiteStore) -> None:
    a = store.upsert_entity("Biscuit", "pet", ["Bisc"])
    b = store.upsert_entity("biscuit", "pet", ["the dog", "bisc"])
    assert a == b
    (ent,) = store.get_entities([a])
    assert ent.name == "Biscuit" and ent.aliases == ["Bisc", "the dog"]
    assert store.upsert_entity("Biscuit", "thing") != a  # different type, different entity
    with pytest.raises(StoreError):
        store.upsert_entity("  ", "pet")
    with pytest.raises(StoreError):
        store.upsert_entity("X", "spaceship")


def test_find_entities_whole_words_only(store: SQLiteStore) -> None:
    max_id = store.upsert_entity("Max", "person")
    nyc = store.upsert_entity("New York City", "place", ["NYC"])
    store.upsert_entity("Biscuit", "pet", ["the dog"])
    assert [e.id for e in store.find_entities("what's the maximum?")] == []
    assert [e.id for e in store.find_entities("Did Max call?")] == [max_id]
    assert [e.id for e in store.find_entities("trip to new york city with max")] == [nyc, max_id]
    assert [e.id for e in store.find_entities("I love nyc")] == [nyc]
    assert [e.name for e in store.find_entities("walk the dog")] == ["Biscuit"]
    assert store.find_entities("") == []


def test_relations_and_neighbors(store: SQLiteStore, embedder: FakeEmbedder) -> None:
    brother = store.upsert_entity("Sam", "person")
    seattle = store.upsert_entity("Seattle", "place")
    fid = add(store, embedder, "Sam lives in Seattle.", subject_id=brother)
    r1 = store.upsert_relation(1, "Sibling Of", brother)
    assert store.upsert_relation(1, "sibling_of", brother) == r1  # normalized + idempotent
    store.upsert_relation(brother, "lives_in", seattle, fact_id=fid)

    one_hop = store.neighbors(1, depth=1)
    assert [(r.rel, e.name) for r, e in one_hop] == [("sibling_of", "Sam")]
    two_hop = store.neighbors(1, depth=2)
    assert [(r.rel, e.name) for r, e in two_hop] == [("sibling_of", "Sam"), ("lives_in", "Seattle")]

    store.retract(fid, "moved")  # closes the relation backed by that fact
    assert [(r.rel, e.name) for r, e in store.neighbors(brother, depth=1)] == [
        ("sibling_of", "user")
    ]
    assert len(store.neighbors(brother, depth=1, current_only=False)) == 2


# ---------------------------------------------------------------- episodes, profile, stats
def test_episodes_roundtrip(store: SQLiteStore) -> None:
    eid = store.add_episode(Episode(None, "s1", "user", "hello there", ""))
    assert [e.id for e in store.pending_episodes()] == [eid]
    store.mark_episode(eid, 2)
    assert store.pending_episodes() == []
    with pytest.raises(StoreError):
        store.mark_episode(eid, 7)


def test_profile_and_stats_and_mark_recalled(store: SQLiteStore, embedder: FakeEmbedder) -> None:
    assert store.get_profile() is None
    store.set_profile("- likes tea")
    store.set_profile("- likes coffee")
    assert store.get_profile() == "- likes coffee"
    fid = add(store, embedder, "The user likes coffee.")
    store.mark_recalled([fid, fid])
    store.mark_recalled([fid])
    f = store.get_facts([fid])[0]
    assert f.recall_count == 2 and f.last_recalled
    s = store.stats()
    assert s["facts_total"] == 1 and s["facts_current"] == 1 and s["entities"] == 1
    assert s["vector_backend"] == store.vector_backend
    assert s["db_size_bytes"] > 0


def test_closed_store_raises(store: SQLiteStore) -> None:
    store.close()
    store.close()  # idempotent
    with pytest.raises(StoreError, match="closed"):
        store.search_text("coffee beans", k=3)


# ---------------------------------------------------------------- concurrency
def test_concurrent_reads_during_writes(store: SQLiteStore, embedder: FakeEmbedder) -> None:
    errors: list[BaseException] = []
    stop = threading.Event()

    def writer() -> None:
        try:
            for i in range(150):
                add(store, embedder, f"The user visited city number {i} on a trip.")
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)
        finally:
            stop.set()

    def reader() -> None:
        q = embedder.embed_query("which city did I visit")
        try:
            while not stop.is_set():
                store.search_text("city trip", k=10)
                store.search_vector(q, k=10)
                store.stats()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer)] + [
        threading.Thread(target=reader) for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors, errors
    assert store.stats()["facts_total"] == 150


def test_two_store_instances_share_one_file(
    db_path: Path, embedder: FakeEmbedder, backend: str
) -> None:
    """MCP server and Hermes may open the same DB at once (HANDOFF §16 q3)."""
    kw = dict(
        embedding_model=embedder.model_name, embedding_dim=embedder.dim, vector_backend=backend
    )
    a, b = SQLiteStore(db_path, **kw), SQLiteStore(db_path, **kw)
    fid = add(a, embedder, "The user's favourite colour is green.")
    assert b.search_text("colour green", k=3)[0][0] == fid
    assert b.search_vector(embedder.embed_query("favourite colour green"), k=1)[0][0] == fid
    b.forget([fid], "x")
    assert a.search_vector(embedder.embed_query("favourite colour green"), k=3) == []
    a.close()
    b.close()


# ---------------------------------------------------------------- backend portability
@pytest.mark.skipif(not SQLITE_VEC, reason="sqlite-vec not loadable here")
def test_db_moves_between_backends(db_path: Path, embedder: FakeEmbedder) -> None:
    kw = dict(embedding_model=embedder.model_name, embedding_dim=embedder.dim)
    s1 = SQLiteStore(db_path, vector_backend="sqlite-vec", **kw)
    a = add(s1, embedder, "The user drives a blue truck.")
    s1.close()

    s2 = SQLiteStore(db_path, vector_backend="numpy", **kw)  # e.g. a venv without sqlite-vec
    b = add(s2, embedder, "The user's truck needs new tires.")
    s2.forget([a], "x")
    s2.close()

    s3 = SQLiteStore(db_path, vector_backend="sqlite-vec", **kw)  # rebuilds the stale vec0 index
    hits = [f for f, _ in s3.search_vector(embedder.embed_query("truck tires"), k=5)]
    assert hits == [b]
    n = s3._r().execute("SELECT count(*) FROM facts_vec").fetchone()[0]
    assert n == 1
    s3.close()


@pytest.mark.skipif(not SQLITE_VEC, reason="sqlite-vec not loadable here")
def test_vec_reader_falls_back_while_index_is_stale(db_path: Path, embedder: FakeEmbedder) -> None:
    kw = dict(embedding_model=embedder.model_name, embedding_dim=embedder.dim)
    vec_store = SQLiteStore(db_path, vector_backend="sqlite-vec", **kw)
    np_store = SQLiteStore(db_path, vector_backend="numpy", **kw)
    fid = add(np_store, embedder, "The user collects vintage cameras.")
    hits = vec_store.search_vector(embedder.embed_query("vintage cameras"), k=3)
    assert hits and hits[0][0] == fid
    np_store.close()
    vec_store.close()


def test_reset_embeddings_switches_model(db_path: Path, backend: str) -> None:
    old, new = (
        FakeEmbedder(dim=32, model_name="old-model"),
        FakeEmbedder(dim=48, model_name="new-model"),
    )
    s = SQLiteStore(
        db_path, embedding_model=old.model_name, embedding_dim=32, vector_backend=backend
    )
    fid = add(s, old, "The user speaks Spanish.")
    s.close()
    s = SQLiteStore(
        db_path,
        embedding_model="new-model",
        embedding_dim=48,
        vector_backend=backend,
        allow_model_mismatch=True,
    )
    with pytest.raises(StoreError, match="missing"):
        s.reset_embeddings("new-model", 48, {})
    s.reset_embeddings("new-model", 48, {fid: new.embed_passages(["The user speaks Spanish."])[0]})
    s.close()
    s = SQLiteStore(db_path, embedding_model="new-model", embedding_dim=48, vector_backend=backend)
    assert s.search_vector(new.embed_query("speaks Spanish"), k=1)[0][0] == fid
    s.close()


def test_forgotten_vector_bytes_not_on_disk(db_path: Path, backend: str) -> None:
    s = SQLiteStore(db_path, embedding_model="m", embedding_dim=16, vector_backend=backend)
    rng = np.random.default_rng(7)
    vecs = [v / np.linalg.norm(v) for v in rng.standard_normal((3, 16)).astype(np.float32)]
    ids = [s.add_fact(Fact(None, f"fact number {i}", 1), v) for i, v in enumerate(vecs)]
    s.forget([ids[1]], "test")
    s.close()
    raw = raw_bytes(db_path)
    assert vecs[1].astype("<f4").tobytes() not in raw
    assert vecs[0].astype("<f4").tobytes() in raw  # sanity: the check can see vectors at all


# ---------------------------------------------------------------- D-021 incremental NumPy index
def _np_store(path: Path, emb: FakeEmbedder) -> SQLiteStore:
    return SQLiteStore(
        path, embedding_model=emb.model_name, embedding_dim=emb.dim, vector_backend="numpy"
    )


def test_numpy_index_patches_own_writes_without_reload(
    db_path: Path, embedder: FakeEmbedder
) -> None:
    s = _np_store(db_path, embedder)
    ids = [add(s, embedder, f"The user owns a {c} bicycle.") for c in ("red", "blue", "green")]
    q = embedder.embed_query("which bicycle does the user own")
    s.search_vector(q, k=5)
    assert s.np_reloads == 1

    new = add(s, embedder, "The user owns a yellow bicycle.")
    sup = s.supersede(
        ids[0],
        Fact(None, "The user sold the red bicycle.", None),
        embedder.embed_passages(["The user sold the red bicycle."])[0],
        "sold",
    )
    s.retract(ids[1], "gone")
    s.forget([ids[2]], "test")
    got_cur = s.search_vector(q, k=10)
    got_all = s.search_vector(q, k=10, current_only=False)
    assert s.np_reloads == 1, "own writes must not force a full reload"
    assert {f for f, _ in got_cur} == {new, sup}
    assert {f for f, _ in got_all} == {ids[0], ids[1], new, sup}  # forgotten one is gone

    fresh = _np_store(db_path, embedder)  # cold reload must agree exactly
    assert fresh.search_vector(q, k=10) == got_cur
    assert fresh.search_vector(q, k=10, current_only=False) == got_all
    fresh.close()
    s.close()


def test_numpy_index_reloads_after_another_writer(db_path: Path, embedder: FakeEmbedder) -> None:
    a, b = _np_store(db_path, embedder), _np_store(db_path, embedder)
    add(a, embedder, "The user likes jazz.")
    q = embedder.embed_query("does the user like opera")
    a.search_vector(q, k=3)
    fid = add(b, embedder, "The user likes opera.")  # other instance = other process
    add(a, embedder, "The user likes blues.")  # a's index is now 2 generations behind
    assert fid in [f for f, _ in a.search_vector(q, k=3)]
    assert a.np_reloads == 2
    a.close()
    b.close()


def test_numpy_index_grows_past_capacity(db_path: Path, embedder: FakeEmbedder) -> None:
    s = _np_store(db_path, embedder)
    add(s, embedder, "seed fact about tea")
    q = embedder.embed_query("fact number 1099")
    s.search_vector(q, k=1)
    for i in range(1100):
        add(s, embedder, f"fact number {i}")
    hits = s.search_vector(q, k=3)
    assert s.np_reloads == 1 and len(hits) == 3
    assert s.get_facts([hits[0][0]])[0].text == "fact number 1099"
    s.close()


# ---------------------------------------------------------------- D-009 / get_embeddings
def test_forget_redacts_source_episode(
    store: SQLiteStore, embedder: FakeEmbedder, db_path: Path
) -> None:
    secret = "quokkazanzibar"
    ep = store.add_episode(Episode(None, "s1", "user", f"my childhood nickname was {secret}", ""))
    other = store.add_episode(Episode(None, "s1", "user", "I like hiking", ""))
    fid = add(store, embedder, f"The user's childhood nickname was {secret}.", source_episode=ep)
    store.forget([fid], "user request")
    conn = sqlite3.connect(db_path)
    rows = dict(conn.execute("SELECT id, text FROM episodes").fetchall())
    flags = dict(conn.execute("SELECT id, extracted FROM episodes").fetchall())
    conn.close()
    assert rows[ep] == "[forgotten]" and flags[ep] == 1
    assert rows[other] == "I like hiking" and flags[other] == 0
    store.close()
    assert secret.encode() not in raw_bytes(db_path)


def test_get_embeddings(store: SQLiteStore, embedder: FakeEmbedder) -> None:
    fid = add(store, embedder, "The user likes tea.")
    vecs = store.get_embeddings([fid, 999])
    assert set(vecs) == {fid}
    assert np.allclose(vecs[fid], embedder.embed_passages(["The user likes tea."])[0], atol=1e-6)


def test_default_backend_is_numpy_without_vec_table(db_path: Path, embedder: FakeEmbedder) -> None:
    """D-026: the default store never creates facts_vec, even where sqlite-vec would load."""
    s = SQLiteStore(db_path, embedding_model=embedder.model_name, embedding_dim=embedder.dim)
    fid = add(s, embedder, "The user likes tea.")
    assert s.vector_backend == "numpy" and s.stats()["vector_backend"] == "numpy"
    assert s.search_vector(embedder.embed_query("likes tea"), k=1)[0][0] == fid
    s.close()
    conn = sqlite3.connect(db_path)
    assert (
        conn.execute("SELECT count(*) FROM sqlite_master WHERE name = 'facts_vec'").fetchone()[0]
        == 0
    )
    conn.close()


def test_add_turn_pairs_assistant_as_user_plus_one(db_path: Path, embedder: FakeEmbedder) -> None:
    """Invariant the extractor and forget rely on: assistant id == user id + 1, even with
    other writers (another store instance = another process) inserting concurrently."""
    kw = {"embedding_model": embedder.model_name, "embedding_dim": embedder.dim}
    a, b = SQLiteStore(db_path, **kw), SQLiteStore(db_path, **kw)
    pairs: list[tuple[int, int]] = []
    errors: list[BaseException] = []

    def writer(store: SQLiteStore, tag: str) -> None:
        try:
            for i in range(40):
                if i % 3 == 0:
                    store.add_episode(Episode(None, tag, "system", f"note {i}", ""))
                pairs.append(store.add_turn(tag, f"{tag} user {i}", f"{tag} reply {i}"))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(s, t)) for s, t in ((a, "a"), (b, "b"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors
    for uid, aid in pairs:
        assert aid == uid + 1
        user, reply = a.get_episodes([uid, aid])
        assert user.role == "user" and reply.role == "assistant"
        assert user.session_id == reply.session_id and reply.extracted == 1
    a.close()
    b.close()


def test_meta_roundtrip_and_reserved_keys(store: SQLiteStore) -> None:
    assert store.get_meta("hermes_status") is None
    store.set_meta("hermes_status", '{"pid": 1}')
    assert store.get_meta("hermes_status") == '{"pid": 1}'
    with pytest.raises(StoreError, match="managed by the store"):
        store.set_meta("embedding_model", "evil")
