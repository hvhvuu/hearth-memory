"""Memory tools shared by every adapter (HANDOFF §11.1 tool table): one implementation, so the
Hermes provider and the MCP server can't drift apart."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .backups import list_backups
from .engine import HearthEngine
from .errors import HearthError
from .models import Fact

WHEN = "Use only when the memories already in context are not enough."

#: name -> (description, JSON schema of the arguments)
TOOLS: dict[str, tuple[str, dict[str, Any]]] = {
    "memory_search": (
        f"Search the user's long-term memory for current facts. {WHEN} "
        "Returns matching facts with ids, most relevant first.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 8},
            },
            "required": ["query"],
        },
    ),
    "memory_about": (
        "Everything currently known about one entity (person, place, pet, thing, or 'me' for "
        f"the user): its facts and direct relations. {WHEN}",
        {
            "type": "object",
            "properties": {"entity": {"type": "string"}},
            "required": ["entity"],
        },
    ),
    "memory_timeline": (
        "All versions of the facts about an entity, oldest first, including ones that were later "
        f"updated or retracted, with dates. {WHEN}",
        {
            "type": "object",
            "properties": {"entity": {"type": "string"}},
            "required": ["entity"],
        },
    ),
    "memory_forget": (
        "Permanently delete memories by id. This cannot be undone. Only call it after you have "
        "read the exact facts back to the user and they confirmed deletion.",
        {
            "type": "object",
            "properties": {"fact_ids": {"type": "array", "items": {"type": "integer"}}},
            "required": ["fact_ids"],
        },
    ),
    "memory_remember": (
        "Store one durable fact in the user's long-term memory. Write it as a short, "
        "self-contained sentence. subject is 'user' for facts about the user, otherwise the "
        "name of the person/place/thing. Never store passwords, codes or other secrets.",
        {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "subject": {"type": "string", "default": "user"},
            },
            "required": ["text"],
        },
    ),
}

#: Hermes has its own built-in memory tool for direct writes, so it gets the four read/forget
#: tools from the spec's table; MCP clients also get ``memory_remember`` (§11.2).
HERMES_TOOLS = ("memory_search", "memory_about", "memory_timeline", "memory_forget")


def openai_schemas(names: tuple[str, ...] = HERMES_TOOLS) -> list[dict[str, Any]]:
    """OpenAI function-calling schemas: ``{"name", "description", "parameters"}``."""
    return [{"name": n, "description": TOOLS[n][0], "parameters": TOOLS[n][1]} for n in names]


def fact_dict(f: Fact) -> dict[str, Any]:
    return {
        "id": f.id,
        "text": f.text,
        "kind": f.kind,
        "valid_from": f.valid_from,
        "valid_to": f.valid_to,
        "current": f.is_current,
        "created_at": f.created_at,
    }


def call_tool(engine: HearthEngine, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Run one tool. Raises ``HearthError`` for unknown tools or bad arguments."""
    try:
        if name == "memory_search":
            limit = max(1, min(int(args.get("limit", 8)), 50))
            hits = engine.search(str(args["query"]), limit=limit)
            return {
                "facts": [
                    {**fact_dict(sf.fact), "subject": sf.subject_name, "score": round(sf.score, 5)}
                    for sf in hits
                ]
            }
        if name == "memory_about":
            about = engine.about(str(args["entity"]))
            if about is None:
                return {"found": False, "entity": args["entity"]}
            return {"found": True, **about.to_dict()}
        if name == "memory_timeline":
            facts = engine.timeline(str(args["entity"]))
            return {"entity": args["entity"], "facts": [fact_dict(f) for f in facts]}
        if name == "memory_forget":
            ids = [int(i) for i in args["fact_ids"]]
            deleted = engine.forget(ids, reason=f"{name} tool")
            out: dict[str, Any] = {"deleted": len(deleted), "ids": [f.id for f in deleted]}
            if deleted:
                out["other_turns_redacted"] = deleted.report.turns_redacted
                out["similar_turns_left"] = deleted.report.turns_left
                out["backups_with_old_text"] = len(list_backups(engine.config.resolved_db_path))
            return out
        if name == "memory_remember":
            res = engine.remember(str(args["text"]), subject=str(args.get("subject") or "user"))
            return {"action": res.action, "subject": res.subject_name, **fact_dict(res.fact)}
    except (KeyError, TypeError, ValueError) as exc:
        raise HearthError(f"bad arguments for {name}: {exc}") from exc
    raise HearthError(f"unknown tool {name!r}")
