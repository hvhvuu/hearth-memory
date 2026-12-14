"""Extraction eval set (v0.3, D-046): the data is well formed, scoring is right, and (opt-in)
a real endpoint stays above the floors measured for Qwen3.5-9B."""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from hearthmem.extract_eval import (
    CATEGORIES,
    load_extract_eval,
    run_extract_eval,
    score_extract_eval,
)
from tests.fakes import FakeLLM

DATA = Path(__file__).parent / "data" / "extract_eval.jsonl"
WHEN = datetime(2026, 12, 14, 18, 0, tzinfo=timezone(timedelta(hours=-7)))


def test_eval_set_is_well_formed_and_covers_the_brief() -> None:
    rows = load_extract_eval(DATA)
    assert len(rows) >= 40
    cats = {r["category"] for r in rows}
    assert cats == set(CATEGORIES)
    for r in rows:
        if r["expect"] == "fact":
            assert r["durability"] in ("durable", "temporary")
            assert r["kind"] and all(isinstance(k, str) for k in r["kind"])


def test_gate_skips_every_device_turn_without_a_model_call() -> None:
    rows = load_extract_eval(DATA)
    results = run_extract_eval(FakeLLM(), rows, when=WHEN)
    gated = {r["id"] for r in results if r["gated"]}
    device = {r["id"] for r in rows if r["category"] == "device"}
    assert device <= gated
    # ...and no statement that should be stored is gated
    should_store = {r["id"] for r in rows if r["expect"] == "fact"}
    assert not (should_store & gated)


def perfect(rows: list[dict[str, Any]]) -> FakeLLM:
    """A model that returns exactly the expected fact for each row."""
    by_user = {r["user"]: r for r in rows}

    def responder(system: str, user: str, schema: str) -> Any:
        turn = user.split("\n")[1]
        row = next((r for u, r in by_user.items() if u.endswith(turn) or turn in u), None)
        if row is None or row["expect"] == "none":
            return {"facts": []}
        text = re.sub(r"[\\|().*?+]", " ", row["pattern"].split("|")[0]).strip()
        return {
            "facts": [
                {
                    "text": f"The user {text}",
                    "kind": row["kind"][0],
                    "durability": row["durability"],
                }
            ]
        }

    return FakeLLM(responder=responder)


def test_scoring_a_perfect_and_a_trigger_happy_model() -> None:
    rows = load_extract_eval(DATA)
    good = score_extract_eval(rows, run_extract_eval(perfect(rows), rows, when=WHEN))
    for view in ("llm", "pipeline"):
        s = good[view]
        assert s["store_precision"] == s["store_recall"] == 1.0, s["wrong"]
        assert s["kind_accuracy"] == s["durability_accuracy"] == 1.0
    always = FakeLLM(default={"facts": [{"text": "The user said something."}]})
    bad = score_extract_eval(rows, run_extract_eval(always, rows, when=WHEN))
    assert bad["llm"]["store_recall"] == 1.0 and bad["llm"]["store_precision"] < 0.7
    # the gate alone removes the device turns and small talk from the pipeline view
    assert bad["pipeline"]["fp"] < bad["llm"]["fp"]


def test_bad_rows_are_rejected(tmp_path: Path) -> None:
    p = tmp_path / "e.jsonl"
    p.write_text('{"id": "a", "user": "hi", "expect": "fact"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="needs 'pattern'"):
        load_extract_eval(p)


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("EXTRACT_EVAL_BASE_URL"),
    reason="set EXTRACT_EVAL_BASE_URL (and EXTRACT_EVAL_MODEL) to run against a real endpoint",
)
def test_real_endpoint_meets_the_floors() -> None:
    """Floors under the Qwen3.5-9B baseline (bench/results/extract-eval-qwen3.5-9b-v2-*.json:
    pipeline precision 1.00, recall 0.96, kind 1.00, durability 1.00), with about two turns of
    slack for sampling drift. Never runs in normal CI: there is no endpoint there."""
    from hearthmem.llm import OpenAICompatClient

    rows = load_extract_eval(DATA)
    llm = OpenAICompatClient(
        os.environ["EXTRACT_EVAL_BASE_URL"], os.environ.get("EXTRACT_EVAL_MODEL", "qwen3.5-9b")
    )
    try:
        s = score_extract_eval(rows, run_extract_eval(llm, rows, when=WHEN, tz=WHEN.tzinfo))
    finally:
        llm.close()
    p = s["pipeline"]
    print({k: v for k, v in p.items() if k != "wrong"}, p["wrong"])
    assert s["errors"] == 0
    assert p["store_precision"] >= 0.9
    assert p["store_recall"] >= 0.85
    assert p["kind_accuracy"] >= 0.85
    assert p["durability_accuracy"] >= 0.85
    assert p["by_category"]["device"] == "7/7"
