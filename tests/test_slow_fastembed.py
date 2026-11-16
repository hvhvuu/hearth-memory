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
    """Quality floor on tests/data/recall_eval.jsonl with the default config (D-022).

    Measured on Windows/py3.12 with the personal-query gate (D-029, default): hit@1 0.774,
    hit@5 0.903, miss 0.065, false-inject 0.1, 2.78 facts per query. Without the gate:
    0.806 / 0.935 / 0.032 / 0.9 / 3.59. Spec RRF: 0.742 / 0.968 / 0 / 1.0 / 5.0.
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
    assert m["hit@1"] >= 0.74
    assert m["hit@5"] >= 0.87
    assert m["miss_rate"] <= 0.10
    assert m["false_inject_rate"] <= 0.2  # the personal-query gate's job
    assert m["avg_injected"] <= 4.0
