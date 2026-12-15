"""Recall eval across code versions x datasets: did a number move because of the code or the data?

Each ``--code`` ref is checked out into a temporary git worktree and scored in its own process
(``PYTHONPATH=<worktree>/src``) with that release's defaults, using only the eval helpers every
version has (``load_eval``, ``build_eval_engine``, ``score_recall``). Each ``--data`` is
``REF:PATH`` (read with ``git show``) or a file path. Every code version is scored on every
dataset with the real embedding model; per-query differences against the first ``--code`` are
listed. Writes one result file (kind ``recall-compare``).

    python bench/recall_compare.py --code d4a9ddd --code HEAD \\
        --data d4a9ddd:tests/data/recall_eval.jsonl --data HEAD:tests/data/recall_eval.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ child: one code x one dataset
def child(data: Path, out: Path) -> None:
    """Runs with PYTHONPATH at one version's src/: imports only what every version has."""
    from hearthmem import Config
    from hearthmem._version import __version__
    from hearthmem.bench import build_eval_engine, load_eval, score_recall
    from hearthmem.embed import FastEmbedEmbedder

    cache = os.environ.get("HEARTH_MODEL_CACHE_DIR")
    base = Config.load(env={}, **({"model_cache_dir": cache} if cache else {}))
    emb = FastEmbedEmbedder(
        base.embedding_model,
        dim=base.embedding_dim,
        cache_dir=base.resolved_model_cache_dir,
        threads=base.embed_threads,
    )
    evalset = load_eval(data, include_local=False)
    with tempfile.TemporaryDirectory(prefix="hearth-cmp-") as tmp:
        cfg = base.merged({"data_dir": Path(tmp), "db_path": Path(tmp) / "eval.db"})
        engine, labels = build_eval_engine(evalset, emb, cfg)
        try:
            res = score_recall(engine, evalset, labels)
        finally:
            engine.close()
    details = [
        {k: d.get(k) for k in ("query", "expected", "got", "scores", "sources")}
        for d in res.pop("details")
    ]
    out.write_text(
        json.dumps({"hearth": __version__, "metrics": res, "details": details}), encoding="utf-8"
    )


# ------------------------------------------------------------------ parent
def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    ).stdout


def read_dataset(spec: str, tmp: Path, i: int) -> tuple[Path, dict[str, Any]]:
    ref, sep, path = spec.partition(":")
    if sep and len(ref) > 1:  # REF:PATH (a Windows drive letter is one character)
        sha = git("rev-parse", f"{ref}^{{commit}}").strip()
        data = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{sha}:{path}"], capture_output=True, check=True
        ).stdout
        info: dict[str, Any] = {"spec": spec, "ref": ref, "commit": sha, "path": path}
    else:
        data = Path(spec).read_bytes()
        info = {"spec": spec, "path": Path(spec).name}
    dest = tmp / f"data-{i}.jsonl"
    dest.write_bytes(data)
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    queries = [r for r in rows if r.get("type") != "fact"]
    info |= {
        "sha256": hashlib.sha256(data).hexdigest(),
        "lines": data.count(b"\n"),
        "facts": len(rows) - len(queries),
        "queries": len(queries),
        "answerable": sum(bool(q.get("expected")) for q in queries),
    }
    return dest, info


def hits(detail: dict[str, Any]) -> tuple[bool, bool]:
    expected, got = set(detail["expected"]), detail["got"] or []
    return bool(got) and got[0] in expected, bool(expected & set(got))


def diff(base: list[dict[str, Any]], other: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Queries whose outcome differs between two code versions on the same dataset."""
    by_q = {d["query"]: d for d in other}
    out = []
    for b in base:
        o = by_q.get(b["query"])
        if o is None:
            continue
        if not b["expected"]:
            if bool(b["got"]) != bool(o["got"]):
                out.append({"query": b["query"], "kind": "small talk", "base": b["got"],
                            "other": o["got"]})  # fmt: skip
            continue
        if hits(b) != hits(o):
            out.append({"query": b["query"], "expected": b["expected"], "base": b["got"],
                        "other": o["got"], "base_hit@1": hits(b)[0], "other_hit@1": hits(o)[0],
                        "base_hit@5": hits(b)[1], "other_hit@5": hits(o)[1]})  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", action="append", required=True, help="git ref (repeat)")
    ap.add_argument("--data", action="append", required=True, help="REF:PATH or a file (repeat)")
    ap.add_argument("--out", help="result file (default: bench/results/recall-compare-...json)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--child", nargs=2, metavar=("DATA", "OUT"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "src"))  # the harness's own checkout, for write_result
    from hearthmem.results import write_result

    cells: list[dict[str, Any]] = []
    codes: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="hearth-compare-") as tmp_s:
        tmp = Path(tmp_s)
        datasets = [read_dataset(spec, tmp, i) for i, spec in enumerate(args.data)]
        for ref in args.code:
            sha = git("rev-parse", f"{ref}^{{commit}}").strip()
            tree = tmp / f"code-{sha[:10]}"
            git("worktree", "add", "--detach", str(tree), sha)
            try:
                env = {**os.environ, "PYTHONPATH": str(tree / "src")}
                version = None
                for (path, info), spec in zip(datasets, args.data, strict=True):
                    out = tmp / f"cell-{sha[:10]}-{info['sha256'][:10]}.json"
                    t0 = time.perf_counter()
                    subprocess.run(
                        [sys.executable, __file__, "--code", "-", "--data", "-",
                         "--child", str(path), str(out)],
                        env=env, check=True, cwd=tmp,
                    )  # fmt: skip
                    res = json.loads(out.read_text(encoding="utf-8"))
                    version = res["hearth"]
                    m = res["metrics"]
                    print(
                        f"{ref:<10} v{version:<8} on {spec:<45} hit@1 {m['hit@1']:.4f} "
                        f"hit@5 {m['hit@5']:.4f} false-inject {m['false_inject_rate']:.2f} "
                        f"({time.perf_counter() - t0:.0f} s)"
                    )
                    cells.append({"code": ref, "commit": sha, "hearth": version, "data": spec,
                                  "metrics": m, "details": res["details"]})  # fmt: skip
                codes.append({"ref": ref, "commit": sha, "hearth": version})
            finally:
                git("worktree", "remove", "--force", str(tree))

    first = args.code[0]
    changes = []
    for spec in args.data:
        base = next(c for c in cells if c["code"] == first and c["data"] == spec)
        for c in cells:
            if c["data"] == spec and c["code"] != first:
                d = diff(base["details"], c["details"])
                changes.append({"data": spec, "base": first, "other": c["code"], "queries": d})
                print(f"{spec}: {first} -> {c['code']}: {len(d)} queries changed")
                for q in d:
                    print("   ", json.dumps(q))

    payload = {
        "code": codes,
        "datasets": [info for _, info in datasets],
        "model": "BAAI/bge-small-en-v1.5 (each version's default)",
        "cells": cells,
        "changes": changes,
    }
    stamp = time.strftime("%Y%m%d-%H%M%S")
    default = (
        ROOT / "bench" / "results" / f"recall-compare-{platform.system().lower()}-{stamp}.json"
    )
    dest = Path(args.out) if args.out else default
    write_result(dest, "recall-compare", payload, allow_dirty=args.allow_dirty, code_dir=ROOT)
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    if "--child" in sys.argv:
        i = sys.argv.index("--child")
        child(Path(sys.argv[i + 1]), Path(sys.argv[i + 2]))
        sys.exit(0)
    sys.exit(main())
