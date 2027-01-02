"""Extraction eval (v0.3, D-046): labeled user turns -> did the extractor store the right thing?

``tests/data/extract_eval.jsonl`` holds one turn per line with the expected outcome: no fact, or
a fact whose text matches ``pattern`` with one of the accepted ``kind`` values and a
``durability``. ``bench/extract_eval.py`` runs it against any OpenAI-compatible endpoint.

Two views are scored here:

* ``llm``: the prompt alone, every turn sent to the model (what prompt changes move);
* ``pipeline``: what Hearth would store: the write gate first (gated turns store nothing and
  cost no call), then the model, then the post-extraction filters (device actions, and facts
  taken from the assistant's words).

Row fields beyond ``user`` / ``expect`` (v0.3.1, D-055): ``assistant`` is the reply to the turn
(logged, never sent to the model since v0.3.1); ``context`` is the assistant's message *before*
the turn; ``forbid`` is a regex no stored fact may match (memory recited back); ``known`` lists
facts already stored, and ``expect: update`` means one of them must be replaced. Rows with
``known`` need the decision step and a store, so they are scored only by the engine view in
``bench/extract_compare.py``, which runs the whole pipeline for any release.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any

from .config import Config
from .errors import LLMError
from .extract import (
    ExtractionResponse,
    compile_patterns,
    extraction_system,
    extraction_user_message,
    gate,
    is_device_action_fact,
    is_ungrounded,
    resolve_expiry,
)
from .llm import LLMClient
from .scrub import scrub
from .text import WakePhrases, strip_injected_memory

CATEGORIES = (
    "durable",
    "temporary",
    "device",
    "instruction",
    "ambient",
    "question",
    "retraction",
    "smalltalk",
    "recital",
    "memory_question",
    "known",
    "confirmation",
    "one_off",
)
EXPECT = ("fact", "none", "update")


def load_extract_eval(path: Path) -> list[dict[str, Any]]:
    """Rows of the labeled set; ``//`` lines are comments. Raises ``ValueError`` on a bad row."""
    rows: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        row = json.loads(line)
        if row.get("expect") not in EXPECT or not row.get("user"):
            raise ValueError(f"{path.name}:{n}: needs 'user' and expect = fact|none|update")
        if row["expect"] == "update" and not row.get("known"):
            raise ValueError(f"{path.name}:{n}: an 'update' row needs 'known' facts")
        if row.get("forbid"):
            re.compile(row["forbid"])
        if row["expect"] in ("fact", "update"):
            for key in ("pattern", "kind", "durability"):
                if key not in row:
                    raise ValueError(f"{path.name}:{n}: a 'fact' row needs {key!r}")
            re.compile(row["pattern"])
            if isinstance(row["kind"], str):
                row["kind"] = [row["kind"]]
        rows.append(row)
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: duplicate ids")
    return rows


def run_extract_eval(
    llm: LLMClient,
    rows: Sequence[dict[str, Any]],
    *,
    when: datetime,
    config: Config | None = None,
    system_prompt: str | None = None,
    tz: tzinfo | None = None,
    timeout_s: float = 60.0,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Send every row to ``llm`` (no store, no writes) and record what came back."""
    cfg = config or Config.load(env={})
    wake = WakePhrases(cfg.wake_phrases)
    patterns = compile_patterns(cfg.gate_patterns)
    system = system_prompt or extraction_system(when)
    out: list[dict[str, Any]] = []
    rows = [r for r in rows if not r.get("known")]  # engine view only (bench/extract_compare.py)
    for i, row in enumerate(rows, start=1):
        text = scrub(wake.normalize(strip_injected_memory(row["user"]))).text
        context = scrub(strip_injected_memory(row.get("context", ""))).text
        g = gate(text, patterns=patterns, min_words=cfg.gate_min_words, ignore_names=wake.words)
        rec: dict[str, Any] = {
            "id": row["id"],
            "category": row.get("category", ""),
            "expect": row["expect"],
            "gated": not g.extract,
            "gate_reason": g.reason,
            "facts": [],
            "error": None,
        }
        usage_log: list[dict[str, Any]] = []
        if hasattr(llm, "usage_log"):
            llm.usage_log = usage_log
        t0 = time.perf_counter()
        try:
            resp = llm.complete_json(
                system,
                extraction_user_message(text, context),
                ExtractionResponse,
                timeout_s=timeout_s,
            )
        except LLMError as exc:
            rec["error"] = str(exc)[:300]
        else:
            for f in resp.facts:
                durability, expires_at = resolve_expiry(f, when, tz)
                rec["facts"].append(
                    {
                        "text": f.text,
                        "subject": f.subject,
                        "kind": f.kind,
                        "durability": durability,
                        "expires_at_model": f.expires_at,
                        "expires_at": expires_at,
                        "valid_from": f.valid_from,
                        "relations": [r.model_dump() for r in f.relations],
                        "device_filtered": is_device_action_fact(f.text, text),
                        "ungrounded": is_ungrounded(f.text, text, context, frozenset({"user"})),
                    }
                )
        rec["llm_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        rec["requests"] = len(usage_log)  # 2 = the reply failed validation once and was retried
        rec["prompt_tokens"] = sum(int(u.get("prompt_tokens") or 0) for u in usage_log)
        rec["completion_tokens"] = sum(int(u.get("completion_tokens") or 0) for u in usage_log)
        if hasattr(llm, "usage_log"):
            llm.usage_log = None
        out.append(rec)
        if progress is not None:
            progress(i, len(rows), row["id"])
    return out


def _pick(facts: Sequence[dict[str, Any]], pattern: str) -> tuple[dict[str, Any] | None, bool]:
    for f in facts:
        if re.search(pattern, f["text"], re.IGNORECASE):
            return f, True
    return (facts[0] if facts else None), False


def score_extract_eval(
    rows: Sequence[dict[str, Any]], results: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Precision/recall on "should store", kind and durability accuracy, per-category accuracy,
    for the ``llm`` view and the ``pipeline`` view (see the module docstring)."""
    by_id = {r["id"]: r for r in rows}
    report: dict[str, Any] = {}
    for view in ("llm", "pipeline"):
        tp = fp = fn = tn = 0
        pattern_hits = kind_ok = dur_ok = leaked = 0
        cats: dict[str, list[int]] = {}
        wrong: list[dict[str, Any]] = []
        for res in results:
            row = by_id[res["id"]]
            facts = list(res["facts"])
            if view == "pipeline":
                facts = (
                    []
                    if res["gated"]
                    else [
                        f
                        for f in facts
                        if not f["device_filtered"] and not f.get("ungrounded", False)
                    ]
                )
            stored = bool(facts)
            correct = False
            forbid = row.get("forbid")
            leak = [f["text"] for f in facts if forbid and re.search(forbid, f["text"], re.I)]
            if leak:
                leaked += 1
                wrong.append(
                    {"id": row["id"], "problem": "recited memory stored: " + "; ".join(leak)}
                )
            if row["expect"] == "fact":
                if stored:
                    tp += 1
                    best, hit = _pick(facts, row["pattern"])
                    assert best is not None
                    pattern_hits += hit
                    k_ok = best["kind"] in row["kind"]
                    d_ok = best["durability"] == row["durability"]
                    kind_ok += k_ok
                    dur_ok += d_ok
                    correct = hit
                    if not (hit and k_ok and d_ok):
                        wrong.append(
                            {
                                "id": row["id"],
                                "problem": ", ".join(
                                    p
                                    for p, bad in (
                                        ("text", not hit),
                                        (f"kind {best['kind']}", not k_ok),
                                        (f"durability {best['durability']}", not d_ok),
                                    )
                                    if bad
                                ),
                            }
                        )
                else:
                    fn += 1
                    wrong.append({"id": row["id"], "problem": "nothing stored"})
            elif stored:
                fp += 1
                wrong.append(
                    {"id": row["id"], "problem": "stored: " + "; ".join(f["text"] for f in facts)}
                )
            else:
                tn += 1
                correct = True
            correct = correct and not leak
            cat = cats.setdefault(row.get("category", "?"), [0, 0])
            cat[0] += correct
            cat[1] += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        report[view] = {
            "store_precision": round(precision, 3),
            "store_recall": round(recall, 3),
            "store_f1": round(2 * precision * recall / (precision + recall), 3)
            if precision + recall
            else 0.0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "text_match": round(pattern_hits / tp, 3) if tp else 0.0,
            "kind_accuracy": round(kind_ok / tp, 3) if tp else 0.0,
            "durability_accuracy": round(dur_ok / tp, 3) if tp else 0.0,
            "recited_memory_stored": leaked,
            "by_category": {c: f"{ok}/{n}" for c, (ok, n) in sorted(cats.items())},
            "wrong": wrong,
        }
    report["errors"] = sum(1 for r in results if r["error"])
    report["gated"] = sum(1 for r in results if r["gated"])
    ms = sorted(r["llm_ms"] for r in results if not r["error"])
    report["llm_ms_p50"] = ms[len(ms) // 2] if ms else None
    report["llm_ms_max"] = ms[-1] if ms else None
    return report
