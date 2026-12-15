"""Latency benchmark (``hearth bench latency``): synthetic DB, per-step p50/p95 of ``recall``.

Facts get random unit vectors by default (search cost depends on N and dim, not on meaning);
``--embed-facts`` embeds them with the real model instead. Queries always go through the
configured embedder with the query cache disabled, so ``embed`` is measured honestly.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sqlite3
import statistics
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._version import __version__
from .config import Config
from .embed import Embedder
from .engine import HearthEngine
from .models import Fact
from .results import public_config, write_result
from .store.sqlite import SQLiteStore

STEPS = ("embed", "fts", "vec", "entities", "load", "fuse", "graph", "format", "total")

_PEOPLE = ["Sam", "Alex", "Priya", "Jordan", "Maria", "Chen", "Noah", "Aisha", "Leo", "Grace"]
_PLACES = ["Boulder", "Seattle", "Denver", "Lisbon", "Austin", "Kyoto", "Toronto", "Oslo"]
_THINGS = [
    "coffee",
    "jazz",
    "hiking",
    "cello",
    "sourdough",
    "chess",
    "kayaking",
    "sci-fi novels",
    "the Broncos",
    "board games",
    "ramen",
    "gardening",
    "photography",
    "yoga",
    "podcasts",
]
_TEMPLATES = [
    "The user likes {thing}.",
    "The user's friend {person} lives in {place}.",
    "{person} recommended {thing} to the user.",
    "The user visited {place} with {person} last spring.",
    "The user wants to try {thing} in {place}.",
    "The user's sibling {person} is into {thing}.",
    "The user prefers {thing} over {thing2}.",
    "The user has a meeting with {person} about {thing}.",
]
_QUERIES = [
    "what does {person} like",
    "where does {person} live",
    "do I like {thing}",
    "when did I go to {place}",
    "what should I do in {place}",
    "remind me what {person} recommended",
    "what are my hobbies besides {thing}",
    "who do I know in {place}",
    "what is my sibling into",
    "where does my friend {person} live",
]


class RandomEmbedder:
    """Model-free embedder for benchmarking storage and fusion alone (``--embedder random``).

    Deterministic per text (seeded by a hash), so the cache and repeat queries behave normally.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.model_name = f"random-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")
        v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts])


def _fill(tpl: str, rng: random.Random, i: int) -> str:
    t1, t2 = rng.sample(_THINGS, 2)
    return tpl.format(
        person=rng.choice(_PEOPLE), place=rng.choice(_PLACES), thing=t1, thing2=t2
    ) + ("" if i < 0 else f" (note {i})" if rng.random() < 0.3 else "")


@dataclass
class LatencyReport:
    facts: int
    queries: int
    env: dict[str, Any]
    populate_s: float
    model_load_ms: float | None
    #: scenario -> step -> {p50, p95, max, mean}. Scenarios: "warm" (repeat reads) and
    #: "after_write" (one add_fact before every query, as v0.2 extraction will do; D-017).
    scenarios: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    #: Full NumPy-index reloads per scenario (0 = the incremental index absorbed every write).
    np_reloads: dict[str, int] = field(default_factory=dict)
    #: Effective config (paths and hosts removed) and the seed of the synthetic data.
    config: dict[str, Any] = field(default_factory=dict)
    seed: int = 7
    #: scenario -> one record per timed query: its per-step timings and facts returned.
    raw: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "facts": self.facts,
            "queries": self.queries,
            "dataset": {
                "name": "synthetic (hearthmem.bench.populate)",
                "seed": self.seed,
                "facts": self.facts,
                "relations": "one per (user, kind, person) and visited place",
            },
            "config": self.config,
            "env": self.env,
            "populate_s": round(self.populate_s, 2),
            "model_load_ms": None if self.model_load_ms is None else round(self.model_load_ms, 1),
            "scenarios": self.scenarios,
            "np_reloads": self.np_reloads,
            "raw": self.raw,
        }

    def table(self) -> str:
        lines = [
            f"Hearth recall latency: {self.facts} facts, {self.queries} queries, "
            f"backend={self.env['vector_backend']}, embedder={self.env['embedding_model']}",
            f"host: {self.env['platform']} | {self.env['cpu_count']} logical CPUs | "
            f"Python {self.env['python']} | SQLite {self.env['sqlite']}",
        ]
        if self.model_load_ms is not None:
            lines.append(f"model cold load: {self.model_load_ms:.0f} ms")
        names = list(self.scenarios)
        lines.append(
            f"{'step (ms)':<10}" + "".join(f"{n + ' p50':>18}{n + ' p95':>18}" for n in names)
        )
        for step in STEPS:
            cells = ""
            for n in names:
                st = self.scenarios[n].get(step)
                cells += f"{st['p50']:>18.2f}{st['p95']:>18.2f}" if st else " " * 36
            lines.append(f"{step:<10}{cells}")
        if self.np_reloads:
            reloads = ", ".join(f"{k}={v}" for k, v in self.np_reloads.items())
            lines.append(f"numpy index full reloads during timing: {reloads}")
        return "\n".join(lines)


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return float(np.percentile(np.asarray(values), q))


def populate(
    store: SQLiteStore, embedder: Embedder, n: int, *, embed_facts: bool, seed: int = 7
) -> None:
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    user = store.upsert_entity("user", "self")
    ents = {p: store.upsert_entity(p, "person") for p in _PEOPLE}
    places = {p: store.upsert_entity(p, "place") for p in _PLACES}
    batch = 256
    for start in range(0, n, batch):
        texts = [_fill(rng.choice(_TEMPLATES), rng, i) for i in range(start, min(n, start + batch))]
        if embed_facts:
            vecs = embedder.embed_passages(texts)
        else:
            raw = nrng.standard_normal((len(texts), embedder.dim)).astype(np.float32)
            vecs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        for text, vec in zip(texts, vecs, strict=True):
            subject = next((ents[p] for p in _PEOPLE if text.startswith(p)), user)
            fact = Fact(id=None, text=text, subject_id=subject)
            store.add_fact(fact, vec)
            # Relations the way extraction links them (v0.3 graph hop): from the subject, backed
            # by the fact, one open relation per (src, rel, dst) however many facts repeat it.
            person = next((p for p in _PEOPLE if p in text), None)
            if subject == user and person is not None:
                rel = "sibling" if "sibling" in text else "friend" if "friend" in text else "knows"
                store.upsert_relation(user, rel, ents[person], fact_id=fact.id)
            place = next((p for p in _PLACES if p in text), None)
            if place is not None and "visited" in text:
                store.upsert_relation(subject, "visited", places[place], fact_id=fact.id)


def run_latency(
    *,
    facts: int = 10_000,
    queries: int = 200,
    embedder: Embedder,
    config: Config | None = None,
    embed_facts: bool = False,
    data_dir: Path | None = None,
    seed: int = 7,
) -> LatencyReport:
    """Build a synthetic DB in ``data_dir`` (a temp dir by default) and time ``recall``."""
    tmp = None
    if data_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="hearth-bench-")
        data_dir = Path(tmp.name)
    try:
        base = config or Config.load(env={})
        cfg = base.merged(
            {"data_dir": data_dir, "db_path": data_dir / "bench.db", "query_cache_size": 0}
        )
        store = SQLiteStore(
            cfg.resolved_db_path,
            embedding_model=embedder.model_name,
            embedding_dim=embedder.dim,
            vector_backend=cfg.vector_backend,
        )
        model_load_ms: float | None = None
        if not getattr(embedder, "loaded", True):
            t0 = time.perf_counter()
            embedder.embed_query("warm up the model")
            model_load_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        populate(store, embedder, facts, embed_facts=embed_facts, seed=seed)
        populate_s = time.perf_counter() - t0

        engine = HearthEngine(cfg, embedder=embedder, store=store)
        rng = random.Random(seed + 1)
        nrng2 = np.random.default_rng(seed + 2)
        qs = [_fill(rng.choice(_QUERIES), rng, -1) + f" {i}" for i in range(2 * queries + 10)]
        for q in qs[:10]:  # warm caches, connections, numpy index
            engine.recall(q)

        def write_one() -> None:
            raw = nrng2.standard_normal(embedder.dim).astype(np.float32)
            text = _fill(rng.choice(_TEMPLATES), rng, -1)
            store.add_fact(Fact(id=None, text=text, subject_id=None), raw / np.linalg.norm(raw))

        samples: dict[str, dict[str, list[float]]] = {}
        raw: dict[str, list[dict[str, Any]]] = {}
        reloads: dict[str, int] = {}
        plan = (("warm", qs[10 : 10 + queries], False), ("after_write", qs[10 + queries :], True))
        for name, batch, write_first in plan:
            samples[name] = {step: [] for step in STEPS}
            raw[name] = []
            before = store.np_reloads
            for q in batch:
                if write_first:
                    write_one()  # not timed: in v0.2 it happens between turns
                res = engine.recall(q)
                for step in STEPS:
                    if step in res.timings_ms:
                        samples[name][step].append(res.timings_ms[step])
                raw[name].append(
                    {"query": q, "timings_ms": res.timings_ms, "facts": len(res.facts)}
                )
            reloads[name] = store.np_reloads - before
        env = {
            "hearth": __version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "vector_backend": store.vector_backend,
            "embedding_model": embedder.model_name,
            "embedding_dim": embedder.dim,
            "embed_threads": cfg.embed_threads,
            "facts_embedded_with_model": embed_facts,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        report = LatencyReport(
            facts=facts,
            queries=queries,
            env=env,
            populate_s=populate_s,
            model_load_ms=model_load_ms,
            config=public_config(cfg),
            seed=seed,
            raw=raw,
        )
        for name, steps in samples.items():
            report.scenarios[name] = {
                step: {
                    "p50": round(statistics.median(vals), 3),
                    "p95": round(_pct(vals, 95), 3),
                    "max": round(max(vals), 3),
                    "mean": round(statistics.fmean(vals), 3),
                }
                for step, vals in steps.items()
                if vals
            }
        if store.vector_backend == "numpy":
            report.np_reloads = reloads
        engine.close()
        return report
    finally:
        if tmp is not None:
            tmp.cleanup()


def write_report(report: LatencyReport, path: Path, *, allow_dirty: bool = False) -> None:
    """Write the report as a schema-v2 result file (see :mod:`hearthmem.results`)."""
    write_result(path, "latency", report.to_dict(), allow_dirty=allow_dirty)


# ---------------------------------------------------------------- recall quality (labeled set)
@dataclass
class EvalSet:
    """Labeled recall set: ``facts`` to load and ``queries`` with expected fact labels.

    An empty ``expected`` list means the query should inject nothing.
    """

    facts: list[dict[str, Any]]
    queries: list[dict[str, Any]]


def load_eval(path: Path, *, include_local: bool = False) -> EvalSet:
    """Load a labeled set. With ``include_local``, also merge ``<stem>.local.jsonl`` next to it
    when present: the owner's real queries and personal facts, gitignored (D-030)."""
    facts: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    paths = [path]
    local = path.with_name(f"{path.stem}.local{path.suffix}")
    if include_local and local.is_file():
        paths.append(local)
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("//"):
                continue
            rec = json.loads(line)
            (facts if rec["type"] == "fact" else queries).append(rec)
    ids = [f["id"] for f in facts]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate fact ids across the eval files")
    return EvalSet(facts, queries)


def build_eval_engine(
    evalset: EvalSet, embedder: Embedder, config: Config
) -> tuple[HearthEngine, dict[int, str]]:
    """Load the labeled facts into a fresh engine. Returns (engine, fact_id -> label).

    A fact's optional ``relations`` (``[{"rel", "object", "object_type"}]``) are linked from
    its subject the way extraction links them, backed by that fact (v0.3 graph hop)."""
    engine = HearthEngine(config, embedder=embedder)
    labels: dict[int, str] = {}
    for f in evalset.facts:
        res = engine.remember(
            f["text"],
            subject=f.get("subject", "user"),
            kind=f.get("kind", "attribute"),
            subject_type=f.get("subject_type"),
            valid_from=f.get("valid_from"),
        )
        assert res.fact.id is not None and res.fact.subject_id is not None
        labels[res.fact.id] = f["id"]
        for r in f.get("relations", []):
            obj = engine.subject_id_for(r["object"], r.get("object_type"))[0]
            engine.store.upsert_relation(res.fact.subject_id, r["rel"], obj, fact_id=res.fact.id)
    return engine, labels


def score_recall(
    engine: HearthEngine, evalset: EvalSet, labels: dict[int, str], top_k: int = 5
) -> dict[str, Any]:
    """hit@1 / hit@k over answerable queries, false-inject rate over the should-be-empty ones."""
    answerable = hit1 = hitk = missed = 0
    mh_total = mh_hit1 = mh_hitk = 0
    empty_q = false_inject = injected = 0
    details: list[dict[str, Any]] = []
    for q in evalset.queries:
        res = engine.recall(q["query"], top_k=top_k)
        got = [labels.get(sf.fact.id or -1, "?") for sf in res.facts]
        injected += len(got)
        expected = set(q["expected"])
        if expected:
            answerable += 1
            hit1 += bool(got) and got[0] in expected
            hitk += bool(expected & set(got))
            missed += not got
            if q.get("multi_hop"):
                mh_total += 1
                mh_hit1 += bool(got) and got[0] in expected
                mh_hitk += bool(expected & set(got))
        else:
            empty_q += 1
            false_inject += bool(got)
        details.append(
            {
                "query": q["query"],
                "expected": sorted(expected),
                "got": got,
                "scores": [round(sf.score, 4) for sf in res.facts],
                "cosine": [
                    None if sf.similarity is None else round(sf.similarity, 4) for sf in res.facts
                ],
                "sources": [sf.sources for sf in res.facts],
                "injected": bool(got),
                "multi_hop": bool(q.get("multi_hop")),
            }
        )
    return {
        "hit@1": round(hit1 / answerable, 4) if answerable else 0.0,
        f"hit@{top_k}": round(hitk / answerable, 4) if answerable else 0.0,
        "miss_rate": round(missed / answerable, 4) if answerable else 0.0,
        "false_inject_rate": round(false_inject / empty_q, 4) if empty_q else 0.0,
        "avg_injected": round(injected / max(1, len(evalset.queries)), 2),
        "answerable": answerable,
        "should_be_empty": empty_q,
        "multi_hop": {
            "queries": mh_total,
            "hit@1": round(mh_hit1 / mh_total, 4) if mh_total else 0.0,
            f"hit@{top_k}": round(mh_hitk / mh_total, 4) if mh_total else 0.0,
        },
        "details": details,
    }
