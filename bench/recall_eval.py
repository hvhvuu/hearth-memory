"""Recall-quality eval + parameter sweep on the labeled set (tests/data/recall_eval.jsonl).

Uses the real embedding model. Prints a similarity diagnostic and the best configurations,
and writes everything to bench/results/recall-eval-<os>-<timestamp>.json.

    python bench/recall_eval.py                 # sweep + diagnostic
    python bench/recall_eval.py --defaults-only # just score the current defaults

Defaults are scored twice, with and without the graph hop (v0.3 ablation, D-050).
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from hearthmem import Config
from hearthmem.bench import build_eval_engine, load_eval, score_recall
from hearthmem.embed import FastEmbedEmbedder
from hearthmem.results import dataset_info, public_config, write_result

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data" / "recall_eval.jsonl"


def diagnostic(engine: Any, evalset: Any, labels: dict[int, str]) -> dict[str, Any]:
    """Cosine of the expected fact vs. the best non-expected fact, per query."""
    by_label = {v: k for k, v in labels.items()}
    embs = engine.store.get_embeddings(list(labels))
    exp_cos, distractor_cos, empty_cos = [], [], []
    for q in evalset.queries:
        qv = engine.retriever.embed_query(engine.retriever.normalize(q["query"]))
        sims = {labels[fid]: float(v @ qv) for fid, v in embs.items()}
        expected = set(q["expected"])
        best_other = max(s for lab, s in sims.items() if lab not in expected)
        if expected:
            exp_cos.append(max(sims[lab] for lab in expected if lab in by_label))
            distractor_cos.append(best_other)
        else:
            empty_cos.append(best_other)

    def summary(xs: list[float]) -> dict[str, float]:
        xs = sorted(xs)
        return {
            "min": round(xs[0], 3),
            "p10": round(xs[max(0, len(xs) // 10 - 1)], 3),
            "median": round(statistics.median(xs), 3),
            "max": round(xs[-1], 3),
        }

    return {
        "expected_fact_cos": summary(exp_cos),
        "best_distractor_cos_answerable": summary(distractor_cos),
        "best_fact_cos_should_be_empty": summary(empty_cos),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--defaults-only", action="store_true")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument(
        "--out", help="result file (default: bench/results/recall-eval-<os>-<time>.json)"
    )
    ap.add_argument(
        "--allow-dirty",
        action="store_true",
        help="allow writing into bench/results/ from a checkout with uncommitted changes",
    )
    ap.add_argument(
        "--graph-sweep",
        action="store_true",
        help="also score graph_decay x graph_facts_per_entity x graph_min_cos (D-050)",
    )
    ap.add_argument(
        "--committed-only",
        action="store_true",
        help="ignore tests/data/recall_eval.local.jsonl even if present",
    )
    args = ap.parse_args()

    base = Config.load()
    emb = FastEmbedEmbedder(
        base.embedding_model,
        dim=base.embedding_dim,
        cache_dir=base.resolved_model_cache_dir,
        threads=base.embed_threads,
    )
    evalset = load_eval(DATA, include_local=not args.committed_only)
    with tempfile.TemporaryDirectory(prefix="hearth-eval-") as tmp:
        cfg = base.merged({"data_dir": Path(tmp), "db_path": Path(tmp) / "eval.db"})
        engine, labels = build_eval_engine(evalset, emb, cfg)
        local = DATA.with_name("recall_eval.local.jsonl")
        out: dict[str, Any] = {
            "dataset": dataset_info(DATA, ROOT),
            "local_additions": not args.committed_only and local.is_file(),
            "facts": len(evalset.facts),
            "queries": len(evalset.queries),
            "model": emb.model_name,
            "config": public_config(cfg),
        }
        defaults = score_recall(engine, evalset, labels)
        out["defaults"] = {k: v for k, v in defaults.items() if k != "details"}
        out["defaults_details"] = defaults["details"]
        print("defaults (graph hop on): ", json.dumps(out["defaults"]))
        engine.retriever.config = engine.config = cfg.merged({"graph_hop": False})
        ablation = score_recall(engine, evalset, labels)
        out["no_graph"] = {k: v for k, v in ablation.items() if k != "details"}
        out["no_graph_details"] = ablation["details"]
        print("defaults (graph hop off):", json.dumps(out["no_graph"]))
        engine.retriever.config = engine.config = cfg
        if args.graph_sweep:
            graph_rows = []
            print(
                f"{'decay':>5} {'per':>3} {'gcos':>5} | hit@1  hit@5  miss   FIR   avg  | mh@1  mh@5"
            )
            for decay, per, gcos in itertools.product(
                (0.8, 0.9, 0.95, 1.0), (1, 2), (0.0, 0.35, 0.4, 0.45)
            ):
                params = {
                    "graph_decay": decay,
                    "graph_facts_per_entity": per,
                    "graph_min_cos": gcos,
                }
                engine.retriever.config = engine.config = cfg.merged(params)
                m = score_recall(engine, evalset, labels)
                row = {**params, **{k: v for k, v in m.items() if k != "details"}}
                graph_rows.append(row)
                mh = m["multi_hop"]
                print(
                    f"{decay:>5} {per:>3} {gcos:>5} | {m['hit@1']:.3f} {m['hit@5']:.3f} "
                    f"{m['miss_rate']:.3f} {m['false_inject_rate']:.2f} {m['avg_injected']:>5} "
                    f"| {mh['hit@1']:.2f}  {mh['hit@5']:.2f}"
                )
            out["graph_sweep"] = graph_rows
            engine.retriever.config = engine.config = cfg
        if not args.defaults_only:
            out["diagnostic"] = diagnostic(engine, evalset, labels)
            print("cosine diagnostic:", json.dumps(out["diagnostic"], indent=2))
            rows = []
            grid = itertools.chain(
                (
                    {
                        "fusion": "score",
                        "fusion_alpha": a,
                        "min_cos": t,
                        "min_cos_keyword": tk,
                        "prefetch_gate": pg,
                        "max_cos_drop": drop,
                    }
                    for a in (0.9, 1.0)
                    for t in (0.45, 0.48, 0.5, 0.52, 0.54, 0.56, 0.6)
                    for tk in (0.0, t)
                    for pg in ("always", "personal")
                    for drop in (0.0, 0.05, 0.08, 0.1, 0.15)
                ),
                (
                    {
                        "fusion": "rrf",
                        "min_cos": -1.0,
                        "min_cos_keyword": -1.0,
                        "prefetch_gate": pg,
                        "max_cos_drop": 0.0,
                    }
                    for pg in ("always", "personal")
                ),
            )
            for params in grid:
                engine.retriever.config = engine.config = cfg.merged(params)
                m = score_recall(engine, evalset, labels)
                rows.append({**params, **{k: v for k, v in m.items() if k != "details"}})
            out["sweep"] = rows
            # No single objective: how much a miss costs vs. a false inject is a product call
            # (decisions D-022). Show the Pareto frontier and let the defaults be chosen on it.
            keys_up, keys_down = ("hit@1", "hit@5"), ("miss_rate", "false_inject_rate")

            def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
                ge = all(a[k] >= b[k] for k in keys_up) and all(a[k] <= b[k] for k in keys_down)
                gt = any(a[k] > b[k] for k in keys_up) or any(a[k] < b[k] for k in keys_down)
                return ge and gt

            front = [r for r in rows if not any(dominates(o, r) for o in rows)]
            seen: set[tuple[float, ...]] = set()
            front = [
                r
                for r in sorted(front, key=lambda r: (r["false_inject_rate"], -r["hit@5"]))
                if (key := tuple(r[k] for k in (*keys_up, *keys_down))) not in seen
                and not seen.add(key)  # type: ignore[func-returns-value]
            ]
            out["pareto_front"] = front
            print("Pareto frontier (one row per distinct outcome):")
            print(
                f"{'fusion':<6} {'alpha':>5} {'min_cos':>7} {'kw_cos':>6} {'gate':>8} {'drop':>5} | {'hit@1':>6} {'hit@5':>6} {'miss':>6} {'FIR':>5} {'avg':>5}"
            )
            for r in front[: args.top]:
                print(
                    f"{r['fusion']:<6} {r.get('fusion_alpha', '-')!s:>5} {r['min_cos']:>7} "
                    f"{r['min_cos_keyword']:>6} {r['prefetch_gate']:>8} {r['max_cos_drop']:>5} | {r['hit@1']:>6} {r['hit@5']:>6} "
                    f"{r['miss_rate']:>6} {r['false_inject_rate']:>5} {r['avg_injected']:>5}"
                )
        engine.close()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    default = ROOT / "bench" / "results" / f"recall-eval-{platform.system().lower()}-{stamp}.json"
    dest = Path(args.out) if args.out else default
    if out["local_additions"]:
        print("note: includes recall_eval.local.jsonl; not for committed results")
    write_result(dest, "recall-eval", out, allow_dirty=args.allow_dirty)
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
