from __future__ import annotations

import threading
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from hearthmem import Config, HearthEngine
from hearthmem.models import Fact, ScoredFact
from hearthmem.retrieve import (
    BLOCK_HEADER,
    QueryCache,
    Retriever,
    format_block,
    format_line,
    rrf_fuse,
)
from hearthmem.store import SQLiteStore
from tests.conftest import FIXED_NOW
from tests.fakes import FakeEmbedder


def test_rrf_fuse_math() -> None:
    scores = rrf_fuse([1, 2, 3], [3, 1])
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[2] == pytest.approx(1 / 62)
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)
    assert rrf_fuse() == {}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hey Jarvis, what's my dog's name?", "what's my dog's name?"),
        ("hey   JARVIS   where do I live", "where do I live"),
        ("Jarvis: remind me", "remind me"),
        ("jarvis", ""),
        ("I told jarvis about it", "I told jarvis about it"),  # only a leading wake phrase
        ("  lots   of   space  ", "lots of space"),
        ("jarvisfan club", "jarvisfan club"),  # word boundary
    ],
)
def test_normalize(engine: HearthEngine, raw: str, expected: str) -> None:
    assert engine.retriever.normalize(raw) == expected


def test_short_query_returns_empty_without_embedding(
    engine: HearthEngine, embedder: FakeEmbedder
) -> None:
    engine.remember("The user likes jazz.")
    before = embedder.query_calls
    for q in ("Hey Jarvis", "jazz", "", "   ", "🔥"):
        result = engine.recall(q)
        assert result.block == "" and result.facts == []
    assert embedder.query_calls == before


def test_recall_by_keyword_and_paraphrase(engine: HearthEngine) -> None:
    engine.remember("The user's dog is named Biscuit.")
    engine.remember("The user works as a nurse in Denver.")
    engine.remember("The user is learning to play the cello.")

    kw = engine.recall("Hey Jarvis, what's Biscuit up to?")
    assert kw.facts[0].fact.text == "The user's dog is named Biscuit."
    assert "fts" in kw.facts[0].sources

    para = engine.recall("what is my puppy called")  # no keyword overlap with the fact
    assert para.facts[0].fact.text == "The user's dog is named Biscuit."
    assert para.facts[0].sources == ["vec"]


def test_block_format(engine: HearthEngine) -> None:
    engine.remember("Prefers short spoken answers.", kind="preference")
    engine.remember("Lives in Boulder, CO.", valid_from="2023")
    engine.remember("Has a younger brother.", kind="relationship")
    result = engine.recall("short answers Boulder brother", top_k=5)
    lines = result.block.splitlines()
    assert lines[0] == BLOCK_HEADER
    assert set(lines[1:]) == {
        "- Prefers short spoken answers. (preference)",
        "- Lives in Boulder, CO. (since 2023)",
        "- Has a younger brother. (relationship)",
    }
    assert "score" not in result.block and "id" not in result.block.lower().split()


def test_format_line_variants() -> None:
    def sf(
        text: str,
        kind: Any = "attribute",
        valid_from: str | None = None,
        subject: str | None = "user",
    ) -> ScoredFact:
        return ScoredFact(Fact(1, text, 1, kind=kind, valid_from=valid_from), 0.1, ["fts"], subject)

    assert (
        format_line(sf("Trip to Lisbon.", "plan", "2026-12-20T00:00:00Z"))
        == "- Trip to Lisbon. (plan, 2026-12-20)"
    )
    assert (
        format_line(sf("Is a golden retriever.", subject="Biscuit"))
        == "- Biscuit: Is a golden retriever."
    )
    assert (
        format_line(sf("Biscuit is a golden retriever.", subject="Biscuit"))
        == "- Biscuit is a golden retriever."
    )
    assert format_block([]) == ""


def test_empty_store_injects_nothing(engine: HearthEngine) -> None:
    result = engine.recall("where do I live these days")
    assert result.block == "" and result.facts == []
    for key in ("embed", "fts", "vec", "fuse", "graph", "format", "total"):
        assert key in result.timings_ms


def test_superseded_facts_are_never_recalled(engine: HearthEngine, embedder: FakeEmbedder) -> None:
    old = engine.remember("The user lives in Seattle.").fact
    text = "The user moved to Boulder."
    assert old.id is not None
    engine.store.supersede(
        old.id, Fact(None, text, None), embedder.embed_passages([text])[0], "moved"
    )
    texts = [sf.fact.text for sf in engine.recall("where does the user live, Seattle?").facts]
    assert "The user lives in Seattle." not in texts
    assert text in texts


def test_top_k_and_token_budget(engine: HearthEngine) -> None:
    for i in range(10):
        engine.remember(f"The user owns guitar number {i}, a lovely instrument with a long story.")
    assert len(engine.recall("which guitar does the user own", top_k=3).facts) == 3
    tight = engine.recall("which guitar does the user own", top_k=10, max_tokens=40)
    assert 1 <= len(tight.facts) < 10
    assert sum(len(format_line(sf)) for sf in tight.facts) / 4 <= 40
    assert engine.recall("which guitar does the user own", max_tokens=1).block == ""


def test_entity_boost_breaks_ties(tmp_path: Path) -> None:
    cfg = Config.load(
        data_dir=tmp_path, env={}, prefetch_gate="always", vector_backend="numpy", entity_boost=0.5
    )
    with HearthEngine(cfg, embedder=FakeEmbedder(dim=64), clock=lambda: FIXED_NOW) as eng:
        eng.remember("Likes long walks on the beach.", subject="Sam", subject_type="person")
        eng.remember("Likes long walks on the beach.", subject="Alex", subject_type="person")
        top = eng.recall("does Alex like long walks")
        assert top.facts[0].subject_name == "Alex"


def test_recency_boost_prefers_newer(tmp_path: Path) -> None:
    cfg = Config.load(
        data_dir=tmp_path,
        env={},
        prefetch_gate="always",
        vector_backend="numpy",
        recency_weight=1.0,
    )
    with HearthEngine(cfg, embedder=FakeEmbedder(dim=64), clock=lambda: FIXED_NOW) as eng:
        old_day = (FIXED_NOW - timedelta(days=365)).strftime("%Y-%m-%d")
        eng.remember("The user enjoys painting landscapes.", valid_from=old_day)
        eng.remember(
            "The user enjoys painting portraits.", valid_from=FIXED_NOW.strftime("%Y-%m-%d")
        )
        assert eng.recall("user enjoys painting").facts[0].fact.text.endswith("portraits.")


def test_min_score_cut(tmp_path: Path) -> None:
    cfg = Config.load(
        data_dir=tmp_path, env={}, prefetch_gate="always", vector_backend="numpy", min_score=10.0
    )
    with HearthEngine(cfg, embedder=FakeEmbedder(dim=64)) as eng:
        eng.remember("The user likes tea.")
        assert eng.recall("does the user like tea").facts == []


def test_query_embedding_cache(engine: HearthEngine, embedder: FakeEmbedder) -> None:
    engine.remember("The user likes tea.")
    engine.recall("Hey Jarvis, does the user like tea")
    n = embedder.query_calls
    engine.recall("does the USER like tea")  # same normalized text, different case
    engine.warm("does the user like tea")
    assert embedder.query_calls == n
    cache = QueryCache(size=2)
    for key in "abc":
        cache.put(key, embedder.embed_query(key))
    assert len(cache) == 2 and cache.get("a") is None and cache.get("c") is not None


class RecordingStore(SQLiteStore):
    """Records which thread performs each write."""

    WRITES = (
        "add_fact",
        "supersede",
        "retract",
        "forget",
        "mark_recalled",
        "upsert_entity",
        "upsert_relation",
        "set_profile",
        "add_episode",
        "mark_episode",
        "reset_embeddings",
    )

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.writes: list[tuple[str, str]] = []
        for name in self.WRITES:
            orig = getattr(self, name)

            def wrapper(*args: Any, _orig: Any = orig, _name: str = name, **kwargs: Any) -> Any:
                self.writes.append((_name, threading.current_thread().name))
                return _orig(*args, **kwargs)

            setattr(self, name, wrapper)


def test_recall_never_writes_on_the_read_path(tmp_path: Path, embedder: FakeEmbedder) -> None:
    store = RecordingStore(
        tmp_path / "m.db", embedding_model=embedder.model_name, embedding_dim=embedder.dim
    )
    cfg = Config.load(data_dir=tmp_path, env={}, prefetch_gate="always")
    with HearthEngine(cfg, embedder=embedder, store=store) as eng:
        fid = eng.remember("The user likes tea.").fact.id
        store.writes.clear()
        result = eng.recall("does the user like tea")
        assert result.facts
        caller = threading.current_thread().name
        assert all(thread != caller for _, thread in store.writes)
        assert eng.flush(5)
        assert ("mark_recalled", "hearth-writer") in store.writes
        assert eng.get_facts([fid])[0].recall_count == 1  # type: ignore[list-item]
        eng.search("tea")  # tool search does not count as a recall
        assert eng.flush(5)
        assert eng.get_facts([fid])[0].recall_count == 1  # type: ignore[list-item]


def test_retriever_survives_callback_error(engine: HearthEngine) -> None:
    engine.remember("The user likes tea.")

    def boom(ids: list[int]) -> None:
        raise RuntimeError("bookkeeping failed")

    r = Retriever(engine.store, engine.embedder, engine.config, on_recalled=boom)
    assert r.recall("does the user like tea").facts


# ---------------------------------------------------------------- D-015 / D-016 fusion + gate
def test_keyword_scores_max_normalized() -> None:
    from hearthmem.retrieve import keyword_scores

    assert keyword_scores([]) == {}
    ks = keyword_scores([(1, -4.0), (2, -2.0), (3, -1.0)])
    assert ks == {1: 1.0, 2: 0.5, 3: 0.25}  # weakest hit stays > 0 (unlike min-max)
    assert keyword_scores([(7, -0.5)]) == {7: 1.0}


def _engine_with(tmp_path: Path, **cfg: Any) -> HearthEngine:
    config = Config.load(
        data_dir=tmp_path, env={}, prefetch_gate="always", vector_backend="numpy", **cfg
    )
    return HearthEngine(config, embedder=FakeEmbedder(dim=64), clock=lambda: FIXED_NOW)


def test_gate_injects_nothing_when_nothing_is_relevant(tmp_path: Path) -> None:
    with _engine_with(tmp_path, min_cos=0.99, min_cos_keyword=0.99) as eng:
        eng.remember("The user likes tea.")
        res = eng.recall("does the user like tea")
        assert res.facts == [] and res.block == ""
    with _engine_with(tmp_path / "b", min_cos=0.99, min_cos_keyword=-1.0) as eng:
        eng.remember("The user likes tea.")
        eng.remember("The user owns a red bicycle.")
        res = eng.recall("tea please, thanks")  # keyword hit passes, vector-only neighbour doesn't
        assert [sf.fact.text for sf in res.facts] == ["The user likes tea."]
        assert res.facts[0].similarity is not None


def test_rrf_mode_still_available(tmp_path: Path) -> None:
    with _engine_with(tmp_path, fusion="rrf", min_cos=-1.0, min_cos_keyword=-1.0) as eng:
        eng.remember("The user likes tea.")
        eng.remember("The user owns a red bicycle.")
        res = eng.recall("does the user like tea")
        assert res.facts[0].fact.text == "The user likes tea."
        # rank-scale score: RRF from both lists + entity boost ('user' is named) + recency
        assert res.facts[0].score == pytest.approx(2 / 61 + 0.02 + 0.01, abs=1e-4)


def test_recency_is_a_true_half_life(engine: HearthEngine) -> None:
    half = engine.config.recency_half_life_days
    fact = Fact(
        1, "x", 1, valid_from=(FIXED_NOW - timedelta(days=half)).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    assert engine.retriever._recency(fact, FIXED_NOW) == pytest.approx(0.5, abs=1e-3)


def test_fusion_config_validation(tmp_path: Path) -> None:
    from hearthmem import ConfigError

    with pytest.raises(ConfigError, match="fusion"):
        Config.load(data_dir=tmp_path, env={}, prefetch_gate="always", fusion="magic")
    with pytest.raises(ConfigError, match="fusion_alpha"):
        Config.load(data_dir=tmp_path, env={}, prefetch_gate="always", fusion_alpha=1.5)
