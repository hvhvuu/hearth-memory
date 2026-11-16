"""MCP server (HANDOFF §11.2) on the official MCP Python SDK v2 (``MCPServer``; see D-003).

Tools are thin wrappers over ``hearthmem.tools`` (shared with the Hermes provider):
``memory_search``, ``memory_about``, ``memory_timeline``, ``memory_forget``, plus
``memory_remember`` for direct writes. The typed signatures here are what the SDK turns into
each tool's input schema.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..engine import HearthEngine
from ..tools import TOOLS, call_tool

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

log = logging.getLogger(__name__)

INSTRUCTIONS = (
    "Hearth is the user's local long-term memory. Relevant memories may already be in your "
    "context; use these tools only when that is not enough (for example 'what do you know about "
    "me', or a detail that wasn't included). Never delete memories without the user's explicit "
    "confirmation."
)


def build_server(engine: HearthEngine) -> MCPServer:
    """Create an ``MCPServer`` whose tools call ``engine``. Requires the ``mcp`` extra."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError(
            "the MCP server needs the 'mcp' extra: pip install 'hearthmem[mcp]'"
        ) from exc

    server = MCPServer(name="hearth", instructions=INSTRUCTIONS)

    def desc(name: str) -> str:
        return TOOLS[name][0]

    @server.tool(name="memory_search", description=desc("memory_search"))
    def memory_search(query: str, limit: int = 8) -> dict[str, Any]:
        return call_tool(engine, "memory_search", {"query": query, "limit": limit})

    @server.tool(name="memory_about", description=desc("memory_about"))
    def memory_about(entity: str) -> dict[str, Any]:
        return call_tool(engine, "memory_about", {"entity": entity})

    @server.tool(name="memory_timeline", description=desc("memory_timeline"))
    def memory_timeline(entity: str) -> dict[str, Any]:
        return call_tool(engine, "memory_timeline", {"entity": entity})

    @server.tool(name="memory_forget", description=desc("memory_forget"))
    def memory_forget(fact_ids: list[int]) -> dict[str, Any]:
        return call_tool(engine, "memory_forget", {"fact_ids": fact_ids})

    @server.tool(name="memory_remember", description=desc("memory_remember"))
    def memory_remember(text: str, subject: str = "user") -> dict[str, Any]:
        return call_tool(engine, "memory_remember", {"text": text, "subject": subject})

    return server


def run(engine: HearthEngine, *, http_port: int | None = None, host: str = "127.0.0.1") -> None:
    """Serve over stdio (default) or streamable HTTP on ``host:http_port``."""
    server = build_server(engine)
    if http_port is None:
        server.run("stdio")
    else:
        log.info("MCP streamable HTTP on http://%s:%d/mcp", host, http_port)
        server.run("streamable-http", host=host, port=http_port)
