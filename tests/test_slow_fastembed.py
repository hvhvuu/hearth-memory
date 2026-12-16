"""Real-model tests. Run with ``pytest -m slow`` (downloads ~130 MB once into .pytest_cache)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from hearthmem import Config, HearthEngine
from hearthmem.embed import FastEmbedEmbedder

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def real_embedder(request: pytest.FixtureRequest) -> FastEmbedEmbedder:
    cache = Path(request.config.cache.mkdir("fastembed-models"))
    emb = FastEmbedEmbedder(cache_dir=cache, threads=2)
    emb.warmup()
    return emb


@pytest.fixture
def real_engine(tmp_path: Path, real_embedder: FastEmbedEmbedder) -> Iterator[HearthEngine]:
    with HearthEngine(Config.load(data_dir=tmp_path, env={}), embedder=real_embedder) as eng:
        yield eng


def test_vectors_are_normalized_with_expected_shape(real_embedder: FastEmbedEmbedder) -> None:
    q = real_embedder.embed_query("where does my brother live")
    p = real_embedder.embed_passages(["The user's brother lives in Seattle.", "Tea."])
    assert q.shape == (384,) and q.dtype == np.float32 and p.shape == (2, 384)
    assert abs(float(np.linalg.norm(q)) - 1) < 1e-4
    assert np.allclose(np.linalg.norm(p, axis=1), 1, atol=1e-4)


def test_paraphrase_recall_with_real_model(real_engine: HearthEngine) -> None:
    real_engine.remember("The user's dog is named Biscuit.")
    real_engine.remember("The user works as a nurse at Boulder Community Hospital.")
    real_engine.remember("The user is allergic to shellfish.")
    real_engine.remember("The user's brother Sam lives in Seattle.")

    cases = {
        "what is my puppy called": "dog is named Biscuit",
        "what is my job": "works as a nurse",
        "can I eat shrimp": "allergic to shellfish",
        "which city is my sibling in": "brother Sam lives in Seattle",
    }
    for query, expected in cases.items():
        top = real_engine.recall(query).facts[0].fact.text
        assert expected in top, f"{query!r} -> {top!r}"


def test_stemming_false_positive_vs_vector(
    tmp_path: Path, real_embedder: FastEmbedEmbedder
) -> None:
    """D-016 (was a strict xfail under RRF): a stemmed keyword hit must not beat a better
    semantic match. The ranking is checked with the relevance gate off, since gating is D-015."""
    cfg = Config.load(data_dir=tmp_path, env={}, min_cos=-1.0, min_cos_keyword=-1.0)
    with HearthEngine(cfg, embedder=real_embedder) as eng:
        eng.remember("The user works as a nurse at Boulder Community Hospital.")
        eng.remember("The user's brother Sam lives in Seattle.")
        assert "nurse" in eng.recall("what do I do for a living").facts[0].fact.text


EVAL = Path(__file__).parent / "data" / "recall_eval.jsonl"


def test_labeled_recall_set(tmp_path: Path, real_embedder: FastEmbedEmbedder) -> None:
    """Quality floor on tests/data/recall_eval.jsonl with the default config (D-022, D-050).

    v0.3 set (35 answerable, 4 of them multi-hop; Windows/py3.12, personal-query gate on):
    hit@1 0.714, hit@5 0.914, miss 0.057, false-inject 0.1, 3.07 facts per query; multi-hop
    hit@5 1.0 (0.75 with graph_hop off). The 31 v0.2 queries score as before (hit@1 24/31): the
    multi-hop ones rank the relationship fact first and the answer second, by design.
    The floors leave about one query of slack for ONNX numeric drift. Only the committed set
    is used, never recall_eval.local.jsonl, so the floors are reproducible.
    """
    from hearthmem.bench import build_eval_engine, load_eval, score_recall

    evalset = load_eval(EVAL)
    engine, labels = build_eval_engine(
        evalset, real_embedder, Config.load(data_dir=tmp_path, env={})
    )
    with engine:
        m = score_recall(engine, evalset, labels)
    print({k: v for k, v in m.items() if k != "details"})
    assert m["hit@1"] >= 0.68
    assert m["hit@5"] >= 0.88
    assert m["multi_hop"]["hit@5"] >= 0.75
    assert m["miss_rate"] <= 0.10
    assert m["false_inject_rate"] <= 0.2  # the personal-query gate's job
    assert m["avg_injected"] <= 4.0


def test_live_self_duplicates_with_real_model(
    tmp_path: Path, real_embedder: FastEmbedEmbedder
) -> None:
    """v0.3.1 (D-055) on bge-small: the four facts from the live bug restate what was stored
    about the user, both for the known-fact check and for the repair of an existing database."""
    from hearthmem.extract import ExtractedFact
    from hearthmem.models import Fact
    from tests.fakes import FakeLLM
    from tests.test_turn_source import KNOWN, LIVE_DUPLICATES

    cfg = Config.load(data_dir=tmp_path, env={})
    with HearthEngine(cfg, embedder=real_embedder, llm=FakeLLM(), self_repair=False) as eng:
        for text in KNOWN:
            eng.remember(text, decide=False)
        assert eng.self_names() == ("Ishaan",)  # learned from "The user's name is Ishaan."
        assert eng.extractor is not None
        out = eng.extractor.commit_candidates(
            [
                ExtractedFact(text=t, subject="Ishaan", subject_type="person")
                for t in LIVE_DUPLICATES
            ]
        )
        assert out.known == 4 and out.added == [] and out.llm_calls == 0
        # the same four, as v0.3.0 stored them: under an "Ishaan" entity
        dup = eng.store.upsert_entity("Ishaan", "person")
        for text in LIVE_DUPLICATES:
            eng.store.add_fact(Fact(None, text, dup), real_embedder.embed_passages([text])[0])
        report = eng.repair_self_entity()
        assert report.entities == [dup] and report.facts_moved == 4 and len(report.merges) == 4
        assert [f.text for f in eng.store.all_facts(current_only=True)] == KNOWN
