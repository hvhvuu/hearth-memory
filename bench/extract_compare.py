"""Extraction through the whole write path, across code versions, on one dataset (v0.3.1, D-055).

``bench/extract_eval.py`` scores the prompt and the gate. This scores what each release actually
*stores*: every turn of ``tests/data/extract_eval.jsonl`` goes through a fresh engine with the
row's ``known`` facts already stored, the turn's prefetch recall, ``observe_turn`` (with the
assistant's reply, and the earlier assistant message when the row has ``context``), then
extraction, filters, the known-fact check and the decision step, on a real model.

Each ``--code`` ref runs from a temporary git worktree in its own process
(``PYTHONPATH=<worktree>/src``) with that release's defaults, using only APIs every release has
(``HearthEngine``, ``remember``, ``recall``, ``observe_turn``, ``set_llm``,
``process_episode``). The dataset is ``REF:PATH`` (read with ``git show``) or a file.

    EXTRACT_EVAL_BASE_URL=http://host:8080/v1 python bench/extract_compare.py \\
        --code v0.3.0 --code HEAD --data HEAD:tests/data/extract_eval.jsonl

The endpoint URL is never written to the result. Writes one file (kind ``extract-compare``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = "http://localhost:8080/v1"
DEFAULT_MODEL = "qwen3.5-9b"


# ------------------------------------------------------------------ child: one code version
class _NoClose:
    """The engine closes an LLM it owns; the child shares one client across rows."""

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def complete_json(self, *args: Any, **kwargs: Any) -> Any:
        return self._llm.complete_json(*args, **kwargs)


def child(data: Path, out: Path, model: str) -> None:
    """Runs with PYTHONPATH at one version's src/: imports only what every version has."""
    from hearthmem import Config, HearthEngine
    from hearthmem._version import __version__
    from hearthmem.embed import FastEmbedEmbedder
    from hearthmem.llm import OpenAICompatClient

    cache = os.environ.get("HEARTH_MODEL_CACHE_DIR")
    base = Config.load(env={}, **({"model_cache_dir": cache} if cache else {}))
    emb = FastEmbedEmbedder(
        base.embedding_model,
        dim=base.embedding_dim,
        cache_dir=base.resolved_model_cache_dir,
        threads=base.embed_threads,
    )
    llm = OpenAICompatClient(os.environ.get("EXTRACT_EVAL_BASE_URL", DEFAULT_BASE_URL), model)
    rows = [
        json.loads(line)
        for line in data.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("//")
    ]
    results = []
    try:
        for i, row in enumerate(rows, start=1):
            print(f"\r  {i}/{len(rows)} {row['id']:<28}", end="", file=sys.stderr, flush=True)
            results.append(run_row(row, base, emb, llm, HearthEngine))
    finally:
        llm.close()
    print(file=sys.stderr)
    out.write_text(json.dumps({"hearth": __version__, "rows": results}), encoding="utf-8")


def run_row(row: dict[str, Any], base: Any, emb: Any, llm: Any, engine_cls: Any) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="hearth-xcmp-", ignore_cleanup_errors=True) as tmp:
        cfg = base.merged({"data_dir": Path(tmp)})
        eng = engine_cls(cfg, embedder=emb, llm=None)
        try:
            known = [int(eng.remember(t, decide=False).fact.id) for t in row.get("known", [])]
            before = {e.name for e in eng.store.all_entities()}
            if row.get("context"):
                eng.observe_turn("(earlier turn)", row["context"], "eval")
            eng.recall(row["user"])  # what the Hermes prefetch does before the reply
            uid = eng.observe_turn(row["user"], row.get("assistant", ""), "eval")
            eng.flush(5)
            eng.set_llm(_NoClose(llm))
            t0 = time.perf_counter()
            res = eng.process_episode(uid)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            facts = {f.id: f for f in eng.store.all_facts()}
            names = {e.id: e.name for e in eng.store.all_entities()}
            written = [*res.added, *(n for _, n in res.updated)]
            out = {
                "id": row["id"],
                "status": res.status,
                "reason": res.reason,
                "added": [facts[i].text for i in res.added if i in facts],
                "updated": [
                    [facts[o].text if o in facts else None, facts[n].text if n in facts else None]
                    for o, n in res.updated
                ],
                "retracted": [facts[i].text for i in res.retracted if i in facts],
                "unchanged": len(res.unchanged),
                "llm_calls": res.llm_calls,
                "ms": ms,
                "new_entities": sorted(set(names.values()) - before),
                # which entity each new fact was filed under
                "subjects": {
                    facts[i].text: names.get(facts[i].subject_id) for i in written if i in facts
                },
                "known_ids": known,
            }
            eng.set_llm(None)
            return out
        finally:
            eng.close()


# ------------------------------------------------------------------ scoring (parent)
def score(rows: list[dict[str, Any]], results: list[dict[str, Any]]) -> dict[str, Any]:
    """What was stored, per row: nothing for ``none``; a matching new fact for ``fact``; a
    matching replacement for ``update``. Any stored text or new entity matching ``forbid`` (memory
    recited back) makes the row wrong."""
    by_id = {r["id"]: r for r in rows}
    from hearthmem.identity import is_about_user

    tp = fp = fn = tn = leaked = updates_ok = updates = calls = misfiled = 0
    cats: dict[str, list[int]] = {}
    wrong: list[dict[str, Any]] = []
    per_row: dict[str, bool] = {}
    for res in results:
        row = by_id[res["id"]]
        new = [*res["added"], *(n for _, n in res["updated"] if n)]
        stored = bool(new or res["retracted"])
        calls += res["llm_calls"]
        forbid = row.get("forbid")
        leak = (
            [t for t in [*new, *res["new_entities"]] if re.search(forbid, t, re.IGNORECASE)]
            if forbid
            else []
        )
        expect = row["expect"]
        if expect == "none":
            correct = not stored
            fp += stored
            tn += not stored
            problem = "stored: " + "; ".join(new + res["retracted"]) if stored else ""
        else:
            pool = new if expect == "fact" else [n for _, n in res["updated"] if n]
            hit = any(re.search(row["pattern"], t, re.IGNORECASE) for t in pool)
            correct = hit
            tp += stored
            fn += not stored
            if expect == "update":
                updates += 1
                updates_ok += hit
            problem = (
                ""
                if hit
                else f"expected {expect} /{row['pattern']}/; got "
                + (
                    json.dumps({"added": res["added"], "updated": res["updated"]})
                    if stored
                    else "nothing"
                )
            )
        if leak:
            leaked += 1
            correct = False
            problem = (
                (problem + "; " if problem else "") + "recited memory stored: " + "; ".join(leak)
            )
        # a fact about the user filed under another entity (older result files lack "subjects")
        misfiled += sum(
            1
            for text, subj in (res.get("subjects") or {}).items()
            if is_about_user(text) and subj != "user"
        )
        per_row[res["id"]] = correct
        cat = cats.setdefault(row.get("category", "?"), [0, 0])
        cat[0] += correct
        cat[1] += 1
        if not correct:
            wrong.append({"id": res["id"], "problem": problem})
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "rows": len(results),
        "correct": sum(per_row.values()),
        "store_precision": round(precision, 3),
        "store_recall": round(recall, 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "updates_correct": f"{updates_ok}/{updates}",
        "recited_memory_stored": leaked,
        "facts_about_user_filed_elsewhere": misfiled,
        "llm_calls": calls,
        "by_category": {c: f"{ok}/{n}" for c, (ok, n) in sorted(cats.items())},
        "wrong": wrong,
        "per_row": per_row,
    }


# ------------------------------------------------------------------ parent
def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    ).stdout


def read_dataset(spec: str, tmp: Path) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    import hashlib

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
    dest = tmp / "data.jsonl"
    dest.write_bytes(data)
    rows = [
        json.loads(line)
        for line in data.decode("utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("//")
    ]
    info |= {"sha256": hashlib.sha256(data).hexdigest(), "turns": len(rows)}
    return dest, info, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", action="append", required=True, help="git ref (repeat)")
    ap.add_argument("--data", required=True, help="REF:PATH or a file")
    ap.add_argument("--model", default=os.environ.get("EXTRACT_EVAL_MODEL", DEFAULT_MODEL))
    ap.add_argument("--out", help="result file (default: bench/results/extract-compare-...json)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--child", nargs=2, metavar=("DATA", "OUT"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "src"))  # the harness's own checkout, for write_result
    from hearthmem.results import write_result

    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="hearth-xcompare-") as tmp_s:
        tmp = Path(tmp_s)
        path, info, rows = read_dataset(args.data, tmp)
        for ref in args.code:
            sha = git("rev-parse", f"{ref}^{{commit}}").strip()
            tree = tmp / f"code-{sha[:10]}"
            git("worktree", "add", "--detach", str(tree), sha)
            try:
                env = {**os.environ, "PYTHONPATH": str(tree / "src")}
                out = tmp / f"run-{sha[:10]}.json"
                t0 = time.perf_counter()
                subprocess.run(
                    [sys.executable, __file__, "--code", "-", "--data", "-", "--model",
                     args.model, "--child", str(path), str(out)],
                    env=env, check=True, cwd=tmp,
                )  # fmt: skip
                res = json.loads(out.read_text(encoding="utf-8"))
                s = score(rows, res["rows"])
                print(
                    f"{ref:<8} v{res['hearth']:<8} correct {s['correct']}/{s['rows']}  "
                    f"P {s['store_precision']:.2f} R {s['store_recall']:.2f}  updates "
                    f"{s['updates_correct']}  recited stored {s['recited_memory_stored']}  "
                    f"user facts filed elsewhere {s['facts_about_user_filed_elsewhere']}  "
                    f"calls {s['llm_calls']}  ({time.perf_counter() - t0:.0f} s)\n"
                    f"         {s['by_category']}"
                )
                runs.append({"code": ref, "commit": sha, "hearth": res["hearth"], "score": s,
                             "results": res["rows"]})  # fmt: skip
            finally:
                git("worktree", "remove", "--force", str(tree))

    first = runs[0]
    changes = []
    for r in runs[1:]:
        flipped = [
            {"id": rid, "base": first["score"]["per_row"][rid], "other": ok}
            for rid, ok in r["score"]["per_row"].items()
            if first["score"]["per_row"].get(rid) != ok
        ]
        changes.append({"base": first["code"], "other": r["code"], "rows": flipped})
        print(f"{first['code']} -> {r['code']}: {len(flipped)} rows changed")
        for f in flipped:
            print(
                f"    {f['id']:<28} {'ok' if f['base'] else 'wrong'} -> {'ok' if f['other'] else 'wrong'}"
            )

    payload = {
        "code": [{"ref": r["code"], "commit": r["commit"], "hearth": r["hearth"]} for r in runs],
        "dataset": info,
        "model": args.model,
        "endpoint": "openai-compatible",  # never the URL: it can name a private host
        "embedding_model": "BAAI/bge-small-en-v1.5 (each version's default)",
        "runs": runs,
        "changes": changes,
    }
    stamp = time.strftime("%Y%m%d-%H%M%S")
    label = re.sub(r"[^\w.-]+", "-", args.model)
    default = ROOT / "bench" / "results" / f"extract-compare-{label}-{stamp}.json"
    dest = Path(args.out) if args.out else default
    write_result(dest, "extract-compare", payload, allow_dirty=args.allow_dirty, code_dir=ROOT)
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    if "--child" in sys.argv:
        i = sys.argv.index("--child")
        m = sys.argv.index("--model")
        child(Path(sys.argv[i + 1]), Path(sys.argv[i + 2]), sys.argv[m + 1])
        sys.exit(0)
    sys.exit(main())
