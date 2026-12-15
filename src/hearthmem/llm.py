"""LLM clients for extraction (HANDOFF §9.2). Only used on the background write path."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .errors import LLMError

if TYPE_CHECKING:
    from .config import Config

log = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
#: Reasoning models (e.g. Qwen3 with thinking on) may put a <think> block before the JSON.
_THINK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str, schema: type[M], *, timeout_s: float = 30) -> M:
        """Return ``schema`` parsed from the model's JSON reply. Raises ``LLMError``."""
        ...


def parse_json_reply(text: str, schema: type[M]) -> M:
    """Validate a model reply against ``schema``, tolerating ```json fences, a leading
    ``<think>`` block, and prose around a single JSON object."""
    cleaned = _FENCE.sub("", _THINK.sub("", text).strip())
    try:
        return schema.model_validate_json(cleaned)
    except ValidationError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start <= 0 and end in (-1, len(cleaned) - 1):
            raise  # nothing around the object to strip
        return schema.model_validate_json(cleaned[start : end + 1])


class OpenAICompatClient:
    """``POST {base_url}/chat/completions`` with JSON mode and ``temperature=0``.

    Works with OpenAI, Ollama (``http://localhost:11434/v1``), LM Studio, vLLM and similar.
    On an invalid reply it retries **once**, appending the validation error; then it raises.
    If the server rejects ``response_format`` it retries once without it, and remembers that.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        json_mode: bool = True,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not base_url or not model:
            raise LLMError("OpenAICompatClient needs base_url and model")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.json_mode = json_mode
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(headers=headers, transport=transport)
        #: Opt-in token accounting (evals): set to a list and each request appends the server's
        #: ``usage`` block. None (the default) records nothing, so engines don't accumulate.
        self.usage_log: list[dict[str, Any]] | None = None

    def close(self) -> None:
        self._http.close()

    def _post(self, messages: list[dict[str, str]], timeout_s: float) -> str:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            resp = self._http.post(
                f"{self.base_url}/chat/completions", json=body, timeout=timeout_s
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        if resp.status_code == 400 and self.json_mode and "response_format" in resp.text:
            log.info("endpoint rejected response_format; retrying without JSON mode")
            self.json_mode = False
            return self._post(messages, timeout_s)
        if resp.status_code >= 400:
            raise LLMError(f"LLM HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected LLM response shape: {exc}") from exc
        if self.usage_log is not None:
            usage = data.get("usage") if isinstance(data, dict) else None
            self.usage_log.append(dict(usage) if isinstance(usage, dict) else {})
        if not isinstance(content, str):
            raise LLMError("LLM returned no text content")
        return content

    def complete_json(self, system: str, user: str, schema: type[M], *, timeout_s: float = 30) -> M:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        reply = self._post(messages, timeout_s)
        try:
            return parse_json_reply(reply, schema)
        except (ValidationError, ValueError) as exc:
            log.info("LLM reply failed validation; retrying once")
            messages += [
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": "Your reply was not valid for the required JSON format: "
                    f"{_short_error(exc)}. Reply again with only the corrected JSON object.",
                },
            ]
        reply = self._post(messages, timeout_s)
        try:
            return parse_json_reply(reply, schema)
        except (ValidationError, ValueError) as exc:
            raise LLMError(f"LLM reply invalid after retry: {_short_error(exc)}") from exc


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return json.dumps(
            [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()[:5]], default=str
        )
    return str(exc)[:300]


def describe_llm(llm: object | None) -> str:
    """Short, secret-free description of an extraction LLM for status records and logs."""
    if llm is None:
        return "off"
    describe = getattr(llm, "describe", None)
    if callable(describe):
        return str(describe())
    if isinstance(llm, OpenAICompatClient):
        return f"openai_compat {llm.model} at {llm.base_url}"
    return type(llm).__name__


def llm_from_config(config: Config) -> LLMClient | None:
    """Build the configured client, or None when extraction isn't set up.

    ``llm_mode = "openai_compat"`` needs ``llm_base_url`` and ``llm_model`` (key optional, e.g.
    Ollama). ``llm_mode = "hermes"`` is built by the Hermes adapter, not here (D-027).
    """
    if config.llm_mode == "hermes":
        # The Hermes client lives in the Hermes adapter (it needs Hermes's PluginLlm); outside
        # Hermes there's nothing to build, so turns are logged and extracted later.
        log.warning(
            "llm_mode = 'hermes' only works inside Hermes (D-027); turns are logged and can be "
            "extracted later with an OpenAI-compatible endpoint"
        )
        return None
    if config.llm_mode == "openai_compat" and config.llm_base_url and config.llm_model:
        return OpenAICompatClient(config.llm_base_url, config.llm_model, config.llm_api_key)
    return None
