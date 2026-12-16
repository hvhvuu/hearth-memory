"""Extraction through the model the user already runs in Hermes (decision D-027, option a).

Absolute imports only: Hermes execs this file as a submodule of an isolated package (D-042).

Memory providers don't get ``ctx.llm``, so Hearth builds Hermes's public plugin LLM facade
itself: ``agent.plugin_llm.PluginLlm(plugin_id="hearth")``. Verified against Hermes ``main``
(2026-11-16, v0.23.1 latest stable):

* ``complete_structured(instructions=, input=[{"type": "text", "text": ...}], json_schema=<dict>,
  schema_name=, timeout=, task=, purpose=, temperature=)`` returns a result with ``.parsed`` (valid JSON) or
  ``.text`` (anything else). Plain strings / role-content dicts are rejected as input.
* With no ``plugins.entries.hearth.llm`` block, a default call (no provider/model override) is
  allowed and runs on the user's active provider and model, ChatGPT/Codex login included.
* ``task=`` must be a key this plugin registered via ``ctx.register_auxiliary_task``, otherwise
  ``PluginLlmTrustError`` (a ``PermissionError``). Without ``task`` the main model is used.
* Provider failures surface as ``RuntimeError`` subclasses or ``TimeoutError``.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from hearthmem.errors import LLMError, LLMUnavailableError
from hearthmem.llm import parse_json_reply

log = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

PLUGIN_ID = "hearth"
AUX_TASK = "hearth_extraction"
PURPOSE = "hearth memory extraction"


def plugin_llm_available() -> bool:
    """Is ``agent.plugin_llm.PluginLlm`` importable here (i.e. running inside a recent Hermes)?"""
    try:
        mod = importlib.import_module("agent.plugin_llm")
    except ImportError:
        return False
    return hasattr(mod, "PluginLlm")


class HermesPluginLLM:
    """``LLMClient`` over Hermes's ``PluginLlm.complete_structured`` (JSON, with one retry)."""

    def __init__(self, *, plugin_id: str = PLUGIN_ID, task: str | None = None) -> None:
        mod = importlib.import_module("agent.plugin_llm")  # ImportError outside Hermes
        self._llm: Any = mod.PluginLlm(plugin_id=plugin_id)
        self.task = task
        #: Sent like the OpenAI-compatible client does (v0.3.1, D-055): without it the server's
        #: own sampling applies, which cost real facts in the Hermes-shape bench. Hermes v0.23.2
        #: forwards it, and retries without it if a provider rejects the parameter; a Hermes
        #: whose ``complete_structured`` doesn't take it gets it dropped here.
        self.temperature: float | None = 0.0

    def describe(self) -> str:
        return f"hermes plugin LLM (plugin_id={PLUGIN_ID}, task={self.task or 'main model'})"

    def _call(
        self, system: str, blocks: list[dict[str, str]], schema: type[M], timeout_s: float
    ) -> Any:
        kwargs: dict[str, Any] = {
            "instructions": system,
            "input": blocks,
            "json_schema": schema.model_json_schema(),
            "schema_name": schema.__name__,
            "timeout": timeout_s,
            "purpose": PURPOSE,
        }
        if self.task:
            kwargs["task"] = self.task
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        try:
            try:
                return self._llm.complete_structured(**kwargs)
            except TypeError as exc:
                if "temperature" not in str(exc) or "temperature" not in kwargs:
                    raise
                log.info("this Hermes's plugin LLM takes no temperature; sending none")
                self.temperature = None
                kwargs.pop("temperature")
                return self._llm.complete_structured(**kwargs)
        except PermissionError as exc:  # PluginLlmTrustError: policy says no; retrying won't help
            raise LLMUnavailableError(f"Hermes denied the plugin LLM call: {exc}") from exc
        except ValueError as exc:
            # Raised for a reply that parsed but failed the schema (caller retries once) and for
            # malformed requests; either way the caller treats it as an invalid reply.
            raise _InvalidReplyError(str(exc)) from exc
        except (RuntimeError, TimeoutError, OSError) as exc:
            raise LLMError(f"Hermes plugin LLM call failed: {exc}") from exc

    @staticmethod
    def _parse(result: Any, schema: type[M]) -> M:
        parsed = getattr(result, "parsed", None)
        if parsed is not None:
            return schema.model_validate(parsed)
        return parse_json_reply(str(getattr(result, "text", "") or ""), schema)

    def complete_json(self, system: str, user: str, schema: type[M], *, timeout_s: float = 30) -> M:
        blocks = [{"type": "text", "text": user}]
        try:
            return self._parse(self._call(system, blocks, schema, timeout_s), schema)
        except (_InvalidReplyError, ValidationError, ValueError) as exc:
            log.info("Hermes LLM reply failed validation; retrying once")
            error = str(exc)[:300]
        blocks.append(
            {
                "type": "text",
                "text": f"Your previous reply was not valid for the required JSON format: {error}. "
                "Reply again with only the corrected JSON object.",
            }
        )
        try:
            return self._parse(self._call(system, blocks, schema, timeout_s), schema)
        except (_InvalidReplyError, ValidationError, ValueError) as exc:
            raise LLMError(f"Hermes LLM reply invalid after retry: {str(exc)[:300]}") from exc


class _InvalidReplyError(Exception):
    """Internal: the reply didn't fit the schema (retry once)."""
