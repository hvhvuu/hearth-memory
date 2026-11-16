"""MCP server (HANDOFF §11.2) on the official MCP Python SDK v2 (``MCPServer``; see D-003).

Tools mirror the Hermes adapter: ``memory_search``, ``memory_about``, ``memory_timeline``,
``memory_forget``, plus ``memory_remember`` for direct writes.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..engine import HearthEngine
from ..models import Fact

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

log = logging.getLogger(__name__)

INSTRUCTIONS = (
    "Hearth is the user's local long-term memory. Relevant memories may already be in your "
    "context; use these tools only when that is not enough (for example 'what do you know about "
    "me', or a detail that wasn't included). Never delete memories without the user's explicit "
    "confirmation."
)

_WHEN = "Use only when the memories already in context are not enough."


def _fact(f: Fact, subjects: dict[int, str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": f.id,
        "text": f.text,
        "kind": f.kind,
        "valid_from": f.valid_from,
        "valid_to": f.valid_to,
        "current": f.is_current,
        "created_at": f.created_at,
    }
    if subjects is not None and f.subject_id is not None:
        out["subject"] = subjects.get(f.subject_id)
    return out


def build_server(engine: HearthEngine) -> MCPServer:
    """Create an ``MCPServer`` whose tools call ``engine``. Requires the ``mcp`` extra."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError(
            "the MCP server needs the 'mcp' extra: pip install 'hearthmem[mcp]'"
        ) from exc

    server = MCPServer(name="hearth", instructions=INSTRUCTIONS)

    @server.tool(
        name="memory_search",
        description=f"Search the user's long-term memory for current facts. {_WHEN} "
        "Returns matching facts with ids, most relevant first.",
    )
    def memory_search(query: str, limit: int = 8) -> dict[str, Any]:
        limit = max(1, min(int(limit), 50))
        hits = engine.search(query, limit=limit)
        return {
            "facts": [
                {**_fact(sf.fact), "subject": sf.subject_name, "score": round(sf.score, 5)}
                for sf in hits
            ]
        }

    @server.tool(
        name="memory_about",
        description=f"Everything currently known about one entity (person, place, pet, thing, "
        f"or 'me' for the user): its facts and direct relations. {_WHEN}",
    )
    def memory_about(entity: str) -> dict[str, Any]:
        about = engine.about(entity)
        if about is None:
            return {"found": False, "entity": entity}
        return {"found": True, **about.to_dict()}

    @server.tool(
        name="memory_timeline",
        description=f"All versions of the facts about an entity, oldest first, including ones "
        f"that were later updated or retracted, with dates. {_WHEN}",
    )
    def memory_timeline(entity: str) -> dict[str, Any]:
        facts = engine.timeline(entity)
        return {"entity": entity, "facts": [_fact(f) for f in facts]}

    @server.tool(
        name="memory_forget",
        description="Permanently delete memories by id. This cannot be undone. Only call it "
        "after you have read the exact facts back to the user and they confirmed deletion.",
    )
    def memory_forget(fact_ids: list[int]) -> dict[str, Any]:
        deleted = engine.forget(fact_ids=[int(i) for i in fact_ids], reason="mcp memory_forget")
        return {"deleted": len(deleted), "ids": [f.id for f in deleted]}

    @server.tool(
        name="memory_remember",
        description="Store one durable fact in the user's long-term memory. Write it as a short, "
        "self-contained sentence. subject is 'user' for facts about the user, otherwise the "
        "name of the person/place/thing. Never store passwords, codes or other secrets.",
    )
    def memory_remember(text: str, subject: str = "user") -> dict[str, Any]:
        result = engine.remember(text, subject=subject)
        return {"action": result.action, "subject": result.subject_name, **_fact(result.fact)}

    return server


def run(engine: HearthEngine, *, http_port: int | None = None, host: str = "127.0.0.1") -> None:
    """Serve over stdio (default) or streamable HTTP on ``host:http_port``."""
    server = build_server(engine)
    if http_port is None:
        server.run("stdio")
    else:
        log.info("MCP streamable HTTP on http://%s:%d/mcp", host, http_port)
        server.run("streamable-http", host=host, port=http_port)
