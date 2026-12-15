"""Consolidation benchmark (v0.3, D-049): time, peak memory and correctness on a synthetic DB.

Builds the latency bench's synthetic DB (random vectors, so no model is needed), then plants
cases with known answers:

- near-duplicate pairs (cosine ~0.97, same subject): should merge;
- contradiction pairs that differ in a number (cosine ~0.97): the guard should keep both;
- temporary facts that expired an hour ago: should be closed;
- finished episodes older than the retention window, half with a fact, half without; and old
  *pending* episodes, which must not be touched.

Runs consolidation twice: the second run must change nothing. Writes
bench/results/consolidate-<os>-<timestamp>.json.

    python bench/consolidate_bench.py --facts 10000
"""

from __future__ import annotations

import argparse
import platform
import tempfile
import time
import tracemalloc
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from hearthmem import Config, HearthEngine
from hearthmem.bench import RandomEmbedder, populate
from hearthmem.models import Fact, format_ts
from hearthmem.results import public_config, write_result
from hearthmem.store.sqlite import SQLiteStore

ROOT = Path(__file__).resolve().parent.parent


def near(v: np.ndarray, cos: float, rng: np.random.Generator) -> np.ndarray:
    r = rng.standard_normal(v.shape[0]).astype(np.float32)
    r -= r.dot(v) * v
    r /= np.linalg.norm(r)
    out = cos * v + np.sqrt(1 - cos**2) * r
    return (out / np.linalg.norm(out)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--facts", type=int, default=10_000)
    ap.add_argument("--dupes", type=int, default=200, help="near-duplicate pairs to plant")
    ap.add_argument("--contradictions", type=int, default=100)
    ap.add_argument("--expired", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=2_000, help="old finished episodes")
    ap.add_argument("--pending", type=int, default=50, help="old pending episodes")
    ap.add_argument("--backend", choices=["numpy", "sqlite-vec"], default="numpy")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", help="result file (default: bench/results/consolidate-...json)")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    emb = RandomEmbedder(dim=384)
    now = datetime.now(UTC)
    old_ts = format_ts(now - timedelta(days=45))
    with tempfile.TemporaryDirectory(prefix="hearth-consolidate-") as tmp:
        cfg = Config.load(data_dir=Path(tmp), env={}, vector_backend=args.backend)
        store = SQLiteStore(
            cfg.resolved_db_path,
            embedding_model=emb.model_name,
            embedding_dim=emb.dim,
            vector_backend=args.backend,
        )
        t0 = time.perf_counter()
        populate(store, emb, args.facts, embed_facts=False, seed=args.seed)
        user = store.upsert_entity("user", "self")

        def add(text: str, vec: np.ndarray, created: str, **kw: Any) -> int:
            f = Fact(None, text, user, created_at=created, **kw)
            store.add_fact(f, vec)
            return int(f.id or 0)

        older, newer = format_ts(now - timedelta(days=20)), format_ts(now - timedelta(days=2))
        dupe_old: list[int] = []
        for i in range(args.dupes):
            v = emb.embed_query(f"dupe {i}")
            dupe_old.append(add(f"The user enjoys hobby {i} a lot.", v, older))
            add(f"The user enjoys hobby {i} a lot these days.", near(v, 0.97, rng), newer)
        for i in range(args.contradictions):
            v = emb.embed_query(f"contra {i}")
            add(f"The user parked on level {i + 1}.", v, older)
            add(f"The user parked on level {i + 2}.", near(v, 0.97, rng), newer)
        past = format_ts(now - timedelta(hours=1))
        for i in range(args.expired):
            add(f"The user is at venue {i} right now.", emb.embed_query(f"exp {i}"), older,
                durability="temporary", expires_at=past)  # fmt: skip
        with_fact = args.episodes // 2
        for i in range(args.episodes):
            uid, _ = store.add_turn("bench", f"turn {i}", "ok", ts=old_ts)
            store.mark_episode(uid, 1 if i < with_fact else 2)
            if i < with_fact:
                add(f"The user said thing {i}.", emb.embed_query(f"ep {i}"), old_ts,
                    source_episode=uid)  # fmt: skip
        pending = [store.add_turn("bench", f"pending {i}", "ok", ts=old_ts)[0]
                   for i in range(args.pending)]  # fmt: skip
        populate_s = time.perf_counter() - t0
        facts_total = store.stats()["facts_total"]

        engine = HearthEngine(cfg, embedder=emb, store=store, llm=None)
        tracemalloc.start()
        first = engine.consolidate(trigger="bench")
        _, peak1 = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        second = engine.consolidate(trigger="bench")
        _, peak2 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        merged_old = {old for old, _ in first.merges}
        still_pending = {e.id for e in store.pending_episodes(limit=10_000)}
        checks = {
            "planted_dupes_merged": len(merged_old & set(dupe_old)),
            "planted_dupes": args.dupes,
            "contradictions_kept_apart": first.blocked_merges,
            "planted_contradictions": args.contradictions,
            "expired_closed": first.expired,
            "planted_expired": args.expired,
            "pending_untouched": len(still_pending & set(pending)),
            "planted_pending": args.pending,
            "second_run_changed_anything": second.changed,
        }
        engine.close()

    for name, rep in (("first", first), ("second", second)):
        print(
            f"{name:<6} {rep.duration_ms:>8.0f} ms | expired {rep.expired} merged {rep.merged} "
            f"blocked {rep.blocked_merges} | episodes summarized {rep.episodes_summarized} "
            f"deleted {rep.episodes_deleted}"
        )
    print(f"peak traced memory: first {peak1 / 2**20:.1f} MB, second {peak2 / 2**20:.1f} MB")
    print("checks:", checks)
    out: dict[str, Any] = {
        "dataset": {
            "name": "synthetic (hearthmem.bench.populate + planted cases)",
            "seed": args.seed,
            "facts": facts_total,
            "planted": {
                "dupe_pairs": args.dupes,
                "contradiction_pairs": args.contradictions,
                "expired": args.expired,
                "old_episodes": args.episodes,
                "old_pending": args.pending,
            },
        },
        "config": public_config(cfg),
        "env": {"vector_backend": args.backend, "embedding_model": emb.model_name},
        "populate_s": round(populate_s, 2),
        "runs": {
            "first": {**first.to_dict(), "peak_traced_mb": round(peak1 / 2**20, 2)},
            "second": {**second.to_dict(), "peak_traced_mb": round(peak2 / 2**20, 2)},
        },
        "checks": checks,
    }
    stamp = time.strftime("%Y%m%d-%H%M%S")
    default = ROOT / "bench" / "results" / f"consolidate-{platform.system().lower()}-{stamp}.json"
    dest = Path(args.out) if args.out else default
    write_result(dest, "consolidation", out, allow_dirty=args.allow_dirty)
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
