"""Extraction eval against a real OpenAI-compatible endpoint (v0.3, D-046).

Runs tests/data/extract_eval.jsonl through the extraction prompt and scores what would be stored:
precision/recall on "should store", kind accuracy and durability accuracy, per category. Writes
bench/results/extract-eval-<label>-<timestamp>.json.

    python bench/extract_eval.py                                   # the AI box's Qwen (default)
    python bench/extract_eval.py --base-url http://host:8080/v1 --model qwen3.5-9b
    python bench/extract_eval.py --prompt v1                       # the v0.2 prompt, for comparison
    python bench/extract_eval.py --base-url https://api.openai.com/v1 --model gpt-... \
        --api-key-env OPENAI_API_KEY

The turns are synthetic. Only the prompt and these turns are sent to the endpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from hearthmem.extract import EXTRACTION_PROMPT_VERSION
from hearthmem.extract_eval import load_extract_eval, run_extract_eval, score_extract_eval
from hearthmem.llm import OpenAICompatClient

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data" / "extract_eval.jsonl"
DEFAULT_BASE_URL = "http://192.168.0.49:8080/v1"  # the owner's AI box (llama.cpp)
DEFAULT_MODEL = "qwen3.5-9b"
#: Fixed "now" so relative dates and expiries are reproducible: Monday 6 pm in Colorado (MST).
WHEN = datetime(2026, 12, 14, 18, 0, tzinfo=timezone(timedelta(hours=-7)))

#: The v0.2 prompt (spec §10.2), kept here only to compare against.
PROMPT_V1 = """You extract durable facts about the user from one conversation turn with their voice assistant.
Return JSON: {"facts": [ {"text": str, "subject": str, "subject_type": str, "kind": str,
  "valid_from": str|null, "relations": [{"rel": str, "object": str, "object_type": str}] } ]}

Rules:
- Only facts the USER stated or clearly confirmed. Never facts from the assistant's suggestions.
- Each "text" is one short, self-contained sentence in third person ("The user's brother lives in Seattle.").
- "subject" is "user" for facts about the user; otherwise the person/place/thing's name as the user calls it.
- subject_type / object_type is one of: person, place, org, device, project, pet, thing.
- kind is one of: attribute, preference, event, plan, relationship, instruction.
  instruction = how the user wants the assistant to behave ("keep answers short").
- If the user says something stopped being true ("I don't play cello anymore"), still extract it as a fact
  ("The user no longer plays the cello.") so it can be compared with what is already known.
- Skip small talk, device commands, questions, one-off moods, and anything temporary.
- Never extract passwords, codes, account numbers, or other secrets.
- Resolve relative dates against today's date: 2026-12-14.
- If nothing qualifies, return {"facts": []}."""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", default=os.environ.get("EXTRACT_EVAL_BASE_URL", DEFAULT_BASE_URL))
    ap.add_argument("--model", default=os.environ.get("EXTRACT_EVAL_MODEL", DEFAULT_MODEL))
    ap.add_argument("--api-key-env", help="name of the env var holding the API key, if any")
    ap.add_argument("--label", help="results file label (default: the model name)")
    ap.add_argument("--prompt", choices=["v2", "v1"], default="v2")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--no-json-mode", action="store_true", help="don't send response_format")
    ap.add_argument("--no-write", action="store_true", help="print only; write no results file")
    args = ap.parse_args()

    rows = load_extract_eval(DATA)
    key = os.environ.get(args.api_key_env) if args.api_key_env else None
    llm = OpenAICompatClient(args.base_url, args.model, key, json_mode=not args.no_json_mode)
    system = PROMPT_V1 if args.prompt == "v1" else None

    def progress(i: int, n: int, rid: str) -> None:
        print(f"\r{i}/{n} {rid:<24}", end="", file=sys.stderr, flush=True)

    t0 = time.perf_counter()
    try:
        results = run_extract_eval(
            llm,
            rows,
            when=WHEN,
            system_prompt=system,
            tz=WHEN.tzinfo,
            timeout_s=args.timeout,
            progress=progress,
        )
    finally:
        llm.close()
    print(file=sys.stderr)
    score = score_extract_eval(rows, results)
    label = args.label or re.sub(r"[^\w.-]+", "-", args.model)
    out: dict[str, Any] = {
        "dataset": str(DATA.relative_to(ROOT)),
        "turns": len(rows),
        "model": args.model,
        # never the URL: it can name a private host
        "endpoint": "openai-compatible",
        "prompt": args.prompt if args.prompt == "v1" else f"v{EXTRACTION_PROMPT_VERSION}",
        "json_mode": not args.no_json_mode,
        "when": WHEN.isoformat(),
        "runtime_s": round(time.perf_counter() - t0, 1),
        "host": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "score": score,
        "results": results,
    }
    for view in ("pipeline", "llm"):
        s = score[view]
        print(
            f"{view:<9} store P {s['store_precision']:.2f} R {s['store_recall']:.2f} "
            f"F1 {s['store_f1']:.2f} | text {s['text_match']:.2f} kind {s['kind_accuracy']:.2f} "
            f"durability {s['durability_accuracy']:.2f} | {s['by_category']}"
        )
    print(
        f"errors {score['errors']} | gated {score['gated']}/{len(rows)} | "
        f"model p50 {score['llm_ms_p50']} ms"
    )
    print("wrong (pipeline):")
    for w in score["pipeline"]["wrong"]:
        print(f"  {w['id']:<22} {w['problem']}")
    if not args.no_write:
        dest = (
            ROOT
            / "bench"
            / "results"
            / f"extract-eval-{label}-{args.prompt}-{time.strftime('%Y%m%d-%H%M%S')}.json"
        )
        dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
