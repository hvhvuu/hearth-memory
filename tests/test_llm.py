from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from hearthmem import Config
from hearthmem.errors import LLMError
from hearthmem.llm import OpenAICompatClient, llm_from_config, parse_json_reply


class Reply(BaseModel):
    facts: list[str]


def client_with(replies: list[Any], seen: list[dict[str, Any]] | None = None) -> OpenAICompatClient:
    """A client whose HTTP calls return ``replies`` in order (str content or httpx.Response)."""
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append({"headers": dict(request.headers), "body": json.loads(request.content)})
        item = queue.pop(0)
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json={"choices": [{"message": {"content": item}}]})

    return OpenAICompatClient(
        "http://llm.local/v1", "test-model", "sk-test", transport=httpx.MockTransport(handler)
    )


def test_valid_reply_and_request_shape() -> None:
    seen: list[dict[str, Any]] = []
    c = client_with(['{"facts": ["a"]}'], seen)
    assert c.complete_json("sys", "usr", Reply).facts == ["a"]
    body = seen[0]["body"]
    assert body["model"] == "test-model" and body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert seen[0]["headers"]["authorization"] == "Bearer sk-test"


def test_fenced_reply_is_accepted() -> None:
    assert parse_json_reply('```json\n{"facts": []}\n```', Reply).facts == []


def test_retries_once_with_the_validation_error() -> None:
    seen: list[dict[str, Any]] = []
    c = client_with(['{"facts": "oops"}', '{"facts": ["fixed"]}'], seen)
    assert c.complete_json("sys", "usr", Reply).facts == ["fixed"]
    retry = seen[1]["body"]["messages"]
    assert [m["role"] for m in retry] == ["system", "user", "assistant", "user"]
    assert "not valid" in retry[-1]["content"] and "facts" in retry[-1]["content"]


def test_gives_up_after_one_retry() -> None:
    c = client_with(["not json", "still not json"])
    with pytest.raises(LLMError, match="after retry"):
        c.complete_json("sys", "usr", Reply)


def test_drops_json_mode_when_endpoint_rejects_it() -> None:
    seen: list[dict[str, Any]] = []
    rejected = httpx.Response(400, text="unknown field response_format")
    c = client_with([rejected, '{"facts": []}'], seen)
    assert c.complete_json("sys", "usr", Reply).facts == []
    assert "response_format" in seen[0]["body"] and "response_format" not in seen[1]["body"]
    assert c.json_mode is False


def test_http_and_transport_errors_raise_llm_error() -> None:
    with pytest.raises(LLMError, match="HTTP 500"):
        client_with([httpx.Response(500, text="boom")]).complete_json("s", "u", Reply)

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    c = OpenAICompatClient("http://x/v1", "m", transport=httpx.MockTransport(broken))
    with pytest.raises(LLMError, match="request failed"):
        c.complete_json("s", "u", Reply)
    with pytest.raises(LLMError):
        client_with([httpx.Response(200, json={"nope": 1})]).complete_json("s", "u", Reply)


def test_llm_from_config(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    assert llm_from_config(Config.load(data_dir=tmp_path, env={})) is None
    cfg = Config.load(
        data_dir=tmp_path, env={}, llm_base_url="http://localhost:11434/v1", llm_model="qwen"
    )
    client = llm_from_config(cfg)
    assert isinstance(client, OpenAICompatClient) and client.model == "qwen"
    client.close()
    with caplog.at_level(logging.WARNING):
        assert llm_from_config(Config.load(data_dir=tmp_path, env={}, llm_mode="hermes")) is None
    assert "D-027" in caplog.text
