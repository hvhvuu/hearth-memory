"""bench/extract_compare.py: scoring what a release stored, row by row (v0.3.1, D-055)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

from hearthmem.extract_eval import load_extract_eval

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "extract_compare", ROOT / "bench" / "extract_compare.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def res(rid: str, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": rid, "added": [], "updated": [], "retracted": [], "llm_calls": 1, "new_entities": []
    }  # fmt: skip
    return base | kw


ROWS = [
    {"id": "n", "category": "recital", "expect": "none", "forbid": "Seattle"},
    {"id": "f", "category": "recital", "expect": "fact", "pattern": "guitar", "forbid": "Seattle"},
    {"id": "u", "category": "known", "expect": "update", "pattern": "Portland"},
]


def test_score_the_live_bug_and_the_fix() -> None:
    score = _load().score
    v030 = score(
        ROWS,
        [
            res("n", added=["The user is from Seattle."], new_entities=["Ishaan"]),
            res("f", added=["The user plays guitar.", "Ishaan is from Seattle."]),
            res("u", added=["The user lives in Portland."]),  # an ADD, not the UPDATE expected
        ],
    )
    assert v030["correct"] == 0 and v030["recited_memory_stored"] == 2
    assert v030["updates_correct"] == "0/1" and v030["fp"] == 1
    fixed = score(
        ROWS,
        [
            res("n", llm_calls=0),
            res("f", added=["The user plays guitar."]),
            res("u", updated=[["The user lives in Seattle.", "The user moved to Portland."]]),
        ],
    )
    assert fixed["correct"] == 3 and fixed["updates_correct"] == "1/1"
    assert fixed["store_precision"] == 1.0 and fixed["store_recall"] == 1.0
    assert fixed["by_category"] == {"known": "1/1", "recital": "2/2"}
    assert fixed["facts_about_user_filed_elsewhere"] == 0


def test_score_counts_user_facts_filed_under_another_entity() -> None:
    score = _load().score
    s = score(
        ROWS[2:],
        [
            res(
                "u",
                updated=[["The user lives in Seattle.", "The user moved to Portland."]],
                subjects={"The user moved to Portland.": "Portland"},
            )
        ],
    )
    assert s["correct"] == 1 and s["facts_about_user_filed_elsewhere"] == 1


def test_eval_set_has_the_v031_cases() -> None:
    rows = load_extract_eval(ROOT / "tests" / "data" / "extract_eval.jsonl")
    cats = {r["category"] for r in rows}
    assert {"recital", "memory_question", "known"} <= cats
    assert any(r["expect"] == "update" for r in rows)
    assert any("<memory-context>" in r["user"] for r in rows)  # an injected block
    assert any(r.get("context") for r in rows)  # recital as the earlier message


def test_hermes_request_shape(monkeypatch: Any) -> None:
    """``--request-shape hermes`` sends what Hermes v0.23.2's ``PluginLlm.complete_structured``
    sends (review of v0.3.1, finding 3): prompt in the user message, no temperature."""
    import json

    import httpx

    shim = ModuleType("plugin_llm_shim")
    exec(_load().HERMES_SHIM, shim.__dict__)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        reply = '```json\n{"facts": []}\n```'
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    shim.__dict__["_HTTP"] = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setenv("HEARTH_XCMP_BASE_URL", "http://model.invalid/v1")
    monkeypatch.setenv("HEARTH_XCMP_MODEL", "m")
    schema = {"type": "object", "properties": {"facts": {"type": "array"}}}
    out = shim.PluginLlm(plugin_id="hearth").complete_structured(
        instructions="PROMPT",
        input=[{"type": "text", "text": "TURN"}],
        json_schema=schema,
        schema_name="ExtractionResponse",
        timeout=5,
        task="hearth_extraction",
    )
    assert out.parsed == {"facts": []} and out.content_type == "json"
    [body] = sent
    assert "temperature" not in body and "max_tokens" not in body
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "plugin_structured_output", "schema": schema, "strict": False},
    }
    system, user = body["messages"]
    assert system["role"] == "system" and system["content"].startswith("Respond with a single JSON")
    assert user["role"] == "user"
    head, turn = user["content"]
    assert head["text"].startswith("PROMPT\n\nSchema name: ExtractionResponse\n\nJSON schema:\n")
    assert json.loads(head["text"].split("JSON schema:\n", 1)[1]) == schema
    assert turn == {"type": "text", "text": "TURN"}
    # a release that passes temperature=0 (v0.3.1) gets it sent, as Hermes's call_llm does
    shim.PluginLlm(plugin_id="hearth").complete_structured(
        instructions="P", input=[{"type": "text", "text": "T"}], json_schema=schema, temperature=0
    )
    assert sent[-1]["temperature"] == 0
