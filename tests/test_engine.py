from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from hearthmem import Config, HearthEngine, HearthError, ModelMismatchError
from hearthmem.models import Fact
from hearthmem.store import SQLiteStore
from hearthmem.writer import BackgroundWriter
from tests.fakes import FakeEmbedder


def test_remember_adds_and_dedupes(engine: HearthEngine) -> None:
    first = engine.remember("  The user likes   green tea. ")
    assert (
        first.action == "added" and first.fact.id and first.fact.text == "The user likes green tea."
    )
    again = engine.remember("the user likes green tea.")
    assert again.action == "exists" and again.fact.id == first.fact.id
    assert engine.stats()["facts_total"] == 1


def test_remember_subjects(engine: HearthEngine) -> None:
    me = engine.remember("Likes hiking.", subject="me")
    assert me.subject_name == "user"
    dog = engine.remember("Biscuit is a golden retriever.", subject="Biscuit", subject_type="pet")
    assert dog.subject_name == "Biscuit"
    again = engine.remember("Biscuit loves the beach.", subject="biscuit")  # resolves existing
    assert again.fact.subject_id == dog.fact.subject_id
    with pytest.raises(HearthError, match="kind"):
        engine.remember("x", kind="vibe")  # type: ignore[arg-type]
    with pytest.raises(HearthError, match="empty"):
        engine.remember("   ")
    with pytest.raises(HearthError, match="subject type"):
        engine.remember("x is y", subject="X", subject_type="spaceship")


def test_search_allows_single_words(engine: HearthEngine) -> None:
    engine.remember("The user has a brother named Sam.")
    assert engine.search("brother")[0].fact.text == "The user has a brother named Sam."
    assert len(engine.search("brother", limit=1)) == 1


def test_forget_flow(engine: HearthEngine) -> None:
    keep = engine.remember("The user likes hiking.").fact
    work = engine.remember("The user works at Microsoft.").fact
    assert keep.id is not None and work.id is not None

    preview = engine.forget_candidates("where do I work? Microsoft")
    assert preview and preview[0].id == work.id
    assert engine.get_facts([work.id])  # previewing deletes nothing

    assert [f.id for f in engine.forget([work.id])] == [work.id]
    assert engine.get_facts([work.id]) == []
    assert all(sf.fact.id != work.id for sf in engine.search("Microsoft"))
    assert engine.forget([work.id]) == []  # already gone
    assert [f.id for f in engine.get_facts([keep.id])] == [keep.id]


def test_forget_by_query_can_never_delete(engine: HearthEngine) -> None:
    """Review must-fix 2: one shared stemmed keyword ("like") used to delete 3 facts."""
    for text in (
        "The user likes hiking.",
        "The user likes coffee.",
        "The user likes the Seahawks.",
        "The user works at Microsoft.",
    ):
        engine.remember(text)
    before = engine.stats()["facts_current"]

    candidates = engine.forget_candidates("forget that I like hiking")
    assert candidates and candidates[0].text == "The user likes hiking."
    assert engine.stats()["facts_current"] == before  # preview only

    with pytest.raises(HearthError, match="fact ids"):
        engine.forget("forget that I like hiking")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        engine.forget(query="forget that I like hiking", confirm=True)  # type: ignore[call-arg]
    assert engine.stats()["facts_current"] == before


def test_about_and_timeline(engine: HearthEngine, embedder: FakeEmbedder) -> None:
    sam = engine.remember("Sam lives in Seattle.", subject="Sam", subject_type="person").fact
    store = engine.store
    sam_id = sam.subject_id
    assert sam_id is not None and sam.id is not None
    store.upsert_relation(1, "sibling_of", sam_id)
    new_text = "Sam moved to Portland."
    store.supersede(
        sam.id, Fact(None, new_text, None), embedder.embed_passages([new_text])[0], "moved"
    )

    about = engine.about("sam")
    assert about is not None
    assert [f.text for f in about.facts] == [new_text]
    assert [(r.rel, e.name) for r, e in about.relations] == [("sibling_of", "user")]
    json.dumps(about.to_dict())  # serializable for MCP

    assert [f.text for f in engine.timeline("Sam")] == ["Sam lives in Seattle.", new_text]
    assert engine.about("nobody") is None and engine.timeline("nobody") == []
    me = engine.about("me")
    assert me is not None and me.entity.name == "user"


def test_model_mismatch_on_open(tmp_path: Path) -> None:
    cfg = Config.load(data_dir=tmp_path, env={}, vector_backend="numpy", prefetch_gate="always")
    HearthEngine(cfg, embedder=FakeEmbedder(dim=64, model_name="model-a")).close()
    with pytest.raises(ModelMismatchError, match="model-a"):
        HearthEngine(cfg, embedder=FakeEmbedder(dim=64, model_name="model-b"))


def test_reindex(tmp_path: Path) -> None:
    cfg = Config.load(data_dir=tmp_path, env={}, vector_backend="numpy", prefetch_gate="always")
    with HearthEngine(cfg, embedder=FakeEmbedder(dim=32, model_name="old")) as eng:
        eng.remember("The user speaks Spanish.")
        eng.remember("The user speaks French.")
    new = FakeEmbedder(dim=48, model_name="new")
    store = SQLiteStore(
        cfg.resolved_db_path,
        embedding_model="new",
        embedding_dim=48,
        vector_backend="numpy",
        allow_model_mismatch=True,
    )
    with HearthEngine(cfg, embedder=new, store=store) as eng:
        assert eng.reindex(batch_size=1) == 2
    with HearthEngine(cfg, embedder=new) as eng:
        assert eng.recall("which languages does the user speak").facts


def test_engine_close_is_idempotent_and_drains(engine: HearthEngine) -> None:
    engine.remember("The user likes tea.")
    engine.recall("does the user like tea")
    engine.close()
    engine.close()


def test_engine_stats(engine: HearthEngine) -> None:
    engine.remember("The user likes tea.")
    s = engine.stats()
    assert (
        s["facts_current"] == 1
        and "query_cache" in s
        and s["vector_backend"] in ("sqlite-vec", "numpy")
    )


# ---------------------------------------------------------------- writer
def test_writer_submit_never_blocks_and_flushes() -> None:
    """Deterministic: every job blocks on a gate, so if submit() waited on a job, this would
    hang instead of reaching gate.set(). No wall-clock thresholds (they flake under load)."""
    w = BackgroundWriter()
    gate = threading.Event()
    done: list[int] = []
    for i in range(5):
        assert w.submit(lambda i=i: (gate.wait(5), done.append(i)))  # type: ignore[misc]
    assert done == [] and w.pending == 5  # all five queued while the first is still blocked
    gate.set()
    assert w.flush(5) and done == [0, 1, 2, 3, 4]
    assert w.close() and not w.submit(lambda: None)


def test_writer_survives_failing_jobs_and_uses_factory() -> None:
    names: list[str] = []

    def factory(target, name):  # mimics Hermes's spawn_context_thread
        names.append(name)
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        return t

    w = BackgroundWriter(thread_factory=factory)
    ok: list[bool] = []
    w.submit(lambda: 1 / 0)  # type: ignore[arg-type, return-value]
    w.submit(lambda: ok.append(True))
    assert w.flush(5) and ok == [True] and w.failures == 1 and names == ["hearth-writer"]
    w.close()


def test_writer_flush_timeout_and_full_queue() -> None:
    gate, started = threading.Event(), threading.Event()
    w = BackgroundWriter(maxsize=1)
    w.submit(lambda: (started.set(), gate.wait(5)))  # type: ignore[arg-type, func-returns-value]
    assert started.wait(5)  # the worker has dequeued it, so the queue is empty again
    assert w.submit(lambda: None)  # fills the queue
    assert not w.submit(lambda: None) and w.dropped == 1
    assert not w.flush(0.05)
    gate.set()
    assert w.close(5)
