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
    steps: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "facts": self.facts,
            "queries": self.queries,
            "env": self.env,
            "populate_s": round(self.populate_s, 2),
            "model_load_ms": None if self.model_load_ms is None else round(self.model_load_ms, 1),
            "steps_ms": self.steps,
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
        lines.append(f"{'step':<10}{'p50 ms':>10}{'p95 ms':>10}{'max ms':>10}")
        for step in STEPS:
            s = self.steps.get(step)
            if s:
                lines.append(f"{step:<10}{s['p50']:>10.2f}{s['p95']:>10.2f}{s['max']:>10.2f}")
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
            store.add_fact(Fact(id=None, text=text, subject_id=subject), vec)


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
        qs = [_fill(rng.choice(_QUERIES), rng, -1) + f" {i}" for i in range(queries + 10)]
        for q in qs[:10]:  # warm caches, connections, numpy index
            engine.recall(q)
        samples: dict[str, list[float]] = {s: [] for s in STEPS}
        for q in qs[10:]:
            res = engine.recall(q)
            for step in STEPS:
                if step in res.timings_ms:
                    samples[step].append(res.timings_ms[step])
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
        )
        for step, vals in samples.items():
            if vals:
                report.steps[step] = {
                    "p50": round(statistics.median(vals), 3),
                    "p95": round(_pct(vals, 95), 3),
                    "max": round(max(vals), 3),
                    "mean": round(statistics.fmean(vals), 3),
                }
        engine.close()
        return report
    finally:
        if tmp is not None:
            tmp.cleanup()


def write_report(report: LatencyReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
