from __future__ import annotations

import json
from typing import Any

import anyio
import pytest

pytest.importorskip("mcp")

from hearthmem import HearthEngine
from hearthmem.adapters.mcp_server import build_server

TOOLS = {"memory_search", "memory_about", "memory_timeline", "memory_forget", "memory_remember"}


def call(server: Any, name: str, **args: Any) -> dict[str, Any]:
    async def go() -> Any:
        return await server.call_tool(name, args)

    result = anyio.run(go)
    assert not getattr(result, "is_error", False), result
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return dict(structured)
    return json.loads(result.content[0].text)


def test_lists_all_tools_with_guidance(engine: HearthEngine) -> None:
    server = build_server(engine)
    tools = anyio.run(server.list_tools)
    by_name = {t.name: t for t in tools}
    assert set(by_name) == TOOLS
    assert "confirm" in (by_name["memory_forget"].description or "")
    assert "not enough" in (by_name["memory_search"].description or "")
    assert "query" in json.dumps(by_name["memory_search"].input_schema)


def test_tool_roundtrip(engine: HearthEngine) -> None:
    server = build_server(engine)
    r = call(server, "memory_remember", text="The user's dog is named Biscuit.")
    assert r["action"] == "added" and r["subject"] == "user"
    assert (
        call(server, "memory_remember", text="The user's dog is named Biscuit.")["action"]
        == "exists"
    )
    call(server, "memory_remember", text="Sam lives in Seattle.", subject="Sam")

    hits = call(server, "memory_search", query="dog name", limit=3)["facts"]
    assert hits[0]["text"] == "The user's dog is named Biscuit." and hits[0]["id"] == r["id"]

    about = call(server, "memory_about", entity="Sam")
    assert about["found"] and about["facts"][0]["text"] == "Sam lives in Seattle."
    assert call(server, "memory_about", entity="Nobody")["found"] is False

    tl = call(server, "memory_timeline", entity="me")
    assert [f["text"] for f in tl["facts"]] == ["The user's dog is named Biscuit."]

    gone = call(server, "memory_forget", fact_ids=[r["id"]])
    assert gone == {
        "deleted": 1,
        "ids": [r["id"]],
        "other_turns_redacted": 0,
        "similar_turns_left": 0,
        "backups_with_old_text": 0,
    }
    assert all(h["id"] != r["id"] for h in call(server, "memory_search", query="dog name")["facts"])
