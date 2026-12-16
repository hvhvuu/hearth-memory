"""Hermes adapter against a fake of Hermes's real ABC (agent/memory_provider.py, 2026-11-16).

No Hermes install needed: a stand-in ``agent.memory_provider`` module is put in sys.modules.
"""

from __future__ import annotations

import contextvars
import importlib
import json
import re
import sys
import threading
import time
import types
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from hearthmem import engine as engine_mod
from tests.fakes import FakeEmbedder, FakeLLM

PROFILE: contextvars.ContextVar[str] = contextvars.ContextVar("profile", default="_default_")


def add_everything(system: str, user: str, schema: str) -> Any:
    """Decision step that ADDs every new fact (extraction replies come from ``responses``)."""
    if schema != "DecisionResponse":
        return None
    n = len(re.findall(r"^NEW FACT \d+:", user, flags=re.M))
    return {"decisions": [{"new_index": i, "action": "ADD"} for i in range(n)]}


def build_fake_hermes() -> tuple[types.ModuleType, list[str]]:
    spawned: list[str] = []

    class MemoryProvider(ABC):  # the abstract surface of Hermes's ABC
        @property
        @abstractmethod
        def name(self) -> str: ...
        @abstractmethod
        def is_available(self) -> bool: ...
        @abstractmethod
        def initialize(self, session_id: str, **kwargs: Any) -> None: ...
        @abstractmethod
        def get_tool_schemas(self) -> list[dict[str, Any]]: ...

    def spawn_context_thread(
        target: Callable[..., Any],
        *,
        name: str,
        daemon: bool = True,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> threading.Thread:
        """Like Hermes: copies contextvars, returns an UNSTARTED thread."""
        spawned.append(name)
        ctx = contextvars.copy_context()
        return threading.Thread(
            target=lambda: ctx.run(target, *args, **(kwargs or {})), name=name, daemon=daemon
        )

    mod = types.ModuleType("agent.memory_provider")
    mod.MemoryProvider = MemoryProvider  # type: ignore[attr-defined]
    mod.spawn_context_thread = spawn_context_thread  # type: ignore[attr-defined]
    return mod, spawned


class FakePluginLlmControl:
    """Knobs for the fake ``agent.plugin_llm`` (mirrors the API verified on Hermes main)."""

    def __init__(self, llm: FakeLLM) -> None:
        self.llm = llm
        self.calls: list[dict[str, Any]] = []
        self.plugin_ids: list[str] = []
        self.deny_all = False
        self.deny_tasks = False
        self.self_test_ok = True


def build_fake_plugin_llm(control: FakePluginLlmControl) -> types.ModuleType:
    from hearthmem.extract import DecisionResponse, ExtractionResponse

    class PluginLlmTrustError(PermissionError):
        pass

    class Result:
        def __init__(self, text: str, parsed: Any) -> None:
            self.text, self.parsed = text, parsed
            self.content_type = "json" if parsed is not None else "text"
            self.provider, self.model = "openai-codex", "gpt-6.1-terra"

    class PluginLlm:
        def __init__(self, *, plugin_id: str) -> None:
            control.plugin_ids.append(plugin_id)

        def complete_structured(
            self,
            *,
            instructions: str,
            input: list[Any],
            json_schema: Any = None,
            json_mode: bool = False,
            schema_name: str | None = None,
            timeout: float | None = None,
            task: str | None = None,
            purpose: str | None = None,
            **kw: Any,
        ) -> Result:
            # the shape checks Hermes's _normalize_input_block does
            for block in input:
                if not isinstance(block, dict) or block.get("type") != "text":
                    raise ValueError(f"Unsupported input block: {block!r}")
            assert isinstance(json_schema, dict) and instructions
            control.calls.append(
                {
                    "schema": schema_name,
                    "task": task,
                    "timeout": timeout,
                    "purpose": purpose,
                    "temperature": kw.get("temperature"),
                    "text": input[0]["text"],
                }
            )
            if control.deny_all or (task and control.deny_tasks):
                raise PluginLlmTrustError(f"plugin cannot route through task {task!r}")
            if schema_name == "_SelfTest":
                if not control.self_test_ok:
                    raise RuntimeError("AuxiliaryClientUnavailable: no credentials")
                return Result('{"ok": true}', {"ok": True})
            schema = {
                "ExtractionResponse": ExtractionResponse,
                "DecisionResponse": DecisionResponse,
            }[str(schema_name)]
            model = control.llm.complete_json(instructions, input[0]["text"], schema)
            return Result(model.model_dump_json(), model.model_dump())

    mod = types.ModuleType("agent.plugin_llm")
    mod.PluginLlm = PluginLlm  # type: ignore[attr-defined]
    mod.PluginLlmTrustError = PluginLlmTrustError  # type: ignore[attr-defined]
    return mod


@pytest.fixture
def hermes(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, list[str], FakeLLM]]:
    fake, spawned = build_fake_hermes()
    pkg = types.ModuleType("agent")
    pkg.memory_provider = fake  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent", pkg)
    monkeypatch.setitem(sys.modules, "agent.memory_provider", fake)
    llm = FakeLLM(
        responses={
            "Denver": {"facts": [{"text": "The user lives in Denver, Colorado."}]},
            "short answers": {
                "facts": [{"text": "The user wants short answers.", "kind": "instruction"}]
            },
        },
        responder=add_everything,
    )
    control = FakePluginLlmControl(llm)
    plugin_llm = build_fake_plugin_llm(control)
    pkg.plugin_llm = plugin_llm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent.plugin_llm", plugin_llm)
    monkeypatch.setattr(engine_mod, "FastEmbedEmbedder", lambda *a, **k: FakeEmbedder(dim=384))
    monkeypatch.setattr(engine_mod, "llm_from_config", lambda cfg: llm)
    adapter = importlib.reload(importlib.import_module("hearthmem.adapters.hermes"))
    adapter._fake_control = control  # handle for tests
    yield adapter, spawned, llm
    monkeypatch.undo()
    importlib.reload(adapter)  # rebind to the no-Hermes base for other tests


class FakeCtx:
    def __init__(self, *, accept_task: bool = True) -> None:
        self.providers: list[Any] = []
        self.tasks: list[str] = []
        self.accept_task = accept_task

    def register_memory_provider(self, provider: Any) -> None:
        self.providers.append(provider)

    def register_auxiliary_task(self, key: str, *, display_name: str, description: str) -> Any:
        """Like _ProviderCollector forwarding: a handle on success, None when Hermes refused."""
        self.tasks.append(key)
        return object() if self.accept_task else None


def test_register_and_documented_hook_order(hermes: Any, tmp_path: Path) -> None:
    adapter, spawned, llm = hermes
    home = tmp_path / "hermes-home"

    ctx = FakeCtx()
    adapter.register(ctx)
    adapter.register(ctx)
    p, p2 = ctx.providers
    assert p is not p2  # a new instance per call (multi-profile rule)
    fake_base = sys.modules["agent.memory_provider"].MemoryProvider
    assert isinstance(p, fake_base) and p.name == "hearth"

    # discovery / availability: no network, no storage yet
    assert p.is_available() and p.unavailable_reason() == ""
    assert not home.exists()

    PROFILE.set("work")  # what Hermes binds for a multiplexed profile
    seen_profile: list[str] = []
    p.initialize("sess-1", hermes_home=str(home), platform="cli", user_id="u1")
    assert (home / "hearth" / "memory.db").is_file()  # storage under the given hermes_home
    assert p.backup_paths() == [str(home / "hearth" / "memory.db")]
    assert {"hearth-warmup"} <= set(spawned)

    # system prompt + prefetch before the first API call (nothing known yet)
    assert p.system_prompt_block() == ""
    assert p.prefetch("where do I live", session_id="sess-1") == ""

    # sync_turn must not block, even though extraction takes a while
    llm.delay_s = 0.5
    t0 = time.perf_counter()
    p.sync_turn(
        "I moved to Denver last month", "Congrats!", session_id="sess-1", turn_author={"id": "u1"}
    )
    p.sync_turn("Please give me short answers, I'm driving", "Will do.", session_id="sess-1")
    assert time.perf_counter() - t0 < 0.25
    assert "hearth-writer" in spawned  # writer thread came from spawn_context_thread
    p.engine.writer.submit(lambda: seen_profile.append(PROFILE.get()))
    p.queue_prefetch("where do I live", session_id="sess-1")
    p.on_session_end([])  # bounded flush
    assert seen_profile == ["work"]  # background work ran in the caller's profile context
    llm.delay_s = 0.0

    # the next turn's prefetch and system prompt see the extracted facts
    assert "The user lives in Denver, Colorado." in p.prefetch(
        "where do I live now", session_id="sess-1"
    )
    assert p.system_prompt_block().splitlines() == [
        "What you know about the user:",
        "- The user wants short answers.",
        "- The user lives in Denver, Colorado.",
    ]

    # tools
    names = [s["name"] for s in p.get_tool_schemas()]
    assert names == ["memory_search", "memory_about", "memory_timeline", "memory_forget"]
    assert all({"name", "description", "parameters"} <= set(s) for s in p.get_tool_schemas())
    hits = json.loads(p.handle_tool_call("memory_search", {"query": "Denver"}))["facts"]
    assert hits and hits[0]["text"] == "The user lives in Denver, Colorado."
    about = json.loads(p.handle_tool_call("memory_about", {"entity": "me"}))
    assert about["found"] and len(about["facts"]) == 2
    timeline = json.loads(p.handle_tool_call("memory_timeline", {"entity": "me"}))
    assert len(timeline["facts"]) == 2
    assert "error" in json.loads(p.handle_tool_call("memory_search", {}))
    assert "error" in json.loads(
        p.handle_tool_call("memory_remember", {"text": "x"})
    )  # not exposed
    gone = json.loads(p.handle_tool_call("memory_forget", {"fact_ids": [hits[0]["id"]]}))
    assert gone["deleted"] == 1
    assert "Denver" not in p.system_prompt_block()

    # built-in memory mirroring, off the caller's thread
    p.on_memory_write("add", "user", "User's favourite band is Radiohead.")
    p.on_memory_write("add", "memory", "my wifi password is hunter2")  # secrets are never mirrored
    p.on_session_end([])
    texts = {f.text for f in p.engine.store.facts_about(p.engine.self_entity_id())}
    assert "User's favourite band is Radiohead." in texts and not any("hunter2" in t for t in texts)
    p.on_memory_write("remove", "user", "User's favourite band is Radiohead.")
    p.on_session_end([])
    texts = {f.text for f in p.engine.store.facts_about(p.engine.self_entity_id())}
    assert "User's favourite band is Radiohead." not in texts

    assert p.on_pre_compress([{"role": "user", "content": "hi"}]) == ""
    p.shutdown()
    p.shutdown()  # idempotent


def test_config_schema_and_save_config(hermes: Any, tmp_path: Path) -> None:
    adapter, _, _ = hermes
    p = adapter.HearthProvider()
    keys = {f["key"]: f for f in p.get_config_schema()}
    assert set(keys) == {"llm_mode", "base_url", "model", "api_key"}
    assert keys["api_key"]["secret"] is True and keys["api_key"]["env_var"] == "HEARTH_LLM_API_KEY"

    p.save_config(
        {
            "llm_mode": "openai_compat",
            "base_url": "http://localhost:11434/v1",
            "model": "qwen2.5:3b",
            "api_key": "sk-should-never-be-written",
        },
        str(tmp_path),
    )
    saved = json.loads((tmp_path / "hearth.json").read_text())
    assert saved == {
        "llm_mode": "openai_compat",
        "llm_base_url": "http://localhost:11434/v1",
        "llm_model": "qwen2.5:3b",
    }
    p.save_config({"model": "qwen2.5:7b"}, str(tmp_path))  # merges
    assert json.loads((tmp_path / "hearth.json").read_text())["llm_model"] == "qwen2.5:7b"

    cfg = adapter.load_config(tmp_path)
    assert cfg.llm_model == "qwen2.5:7b" and cfg.data_dir == tmp_path / "hearth"


def test_profiles_are_isolated(hermes: Any, tmp_path: Path) -> None:
    adapter, _, _ = hermes
    a, b = adapter.HearthProvider(), adapter.HearthProvider()
    a.initialize("s", hermes_home=str(tmp_path / "personal"))
    b.initialize("s", hermes_home=str(tmp_path / "work"))
    a.engine.remember("The user likes tea.", decide=False)
    assert b.prefetch("do I like tea") == ""
    assert "tea" in a.prefetch("do I like tea")
    a.shutdown()
    b.shutdown()


def test_works_without_hermes_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "agent", None)  # import of agent.* now fails
    monkeypatch.setitem(sys.modules, "agent.memory_provider", None)
    monkeypatch.setattr(engine_mod, "FastEmbedEmbedder", lambda *a, **k: FakeEmbedder(dim=384))
    adapter = importlib.reload(importlib.import_module("hearthmem.adapters.hermes"))
    try:
        p = adapter.HearthProvider()
        assert type(p).__mro__[1] is object
        p.initialize("s", hermes_home=str(tmp_path))  # falls back to plain daemon threads
        p.sync_turn("I like tea a lot", "ok")
        p.shutdown()
    finally:
        monkeypatch.undo()
        importlib.reload(adapter)


def test_prefetch_respects_recall_mode_tools(hermes: Any, tmp_path: Path) -> None:
    adapter, _, _ = hermes
    (tmp_path / "hearth.json").write_text(json.dumps({"recall_mode": "tools"}))
    p = adapter.HearthProvider()
    p.initialize("s", hermes_home=str(tmp_path))
    p.engine.remember("The user likes tea.", decide=False)
    assert p.prefetch("do I like tea") == ""
    assert json.loads(p.handle_tool_call("memory_search", {"query": "tea"}))["facts"]
    p.shutdown()


# ---------------------------------------------------------------- D-033 shared engines
def test_providers_share_one_engine_per_db_and_one_embedder(
    hermes: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, spawned, _ = hermes
    built: list[FakeEmbedder] = []

    def counting_factory(*a: Any, **k: Any) -> FakeEmbedder:
        built.append(FakeEmbedder(dim=384))
        return built[-1]

    monkeypatch.setattr(engine_mod, "FastEmbedEmbedder", counting_factory)
    a, b, c = adapter.HearthProvider(), adapter.HearthProvider(), adapter.HearthProvider()
    a.initialize("s1", hermes_home=str(tmp_path / "personal"))
    b.initialize("s2", hermes_home=str(tmp_path / "personal"))
    c.initialize("s3", hermes_home=str(tmp_path / "work"))

    assert a.engine is b.engine and a.engine is not c.engine  # one engine per DB file
    assert a.engine.embedder is c.engine.embedder and len(built) == 1  # one model per process
    assert spawned.count("hearth-writer") <= 2  # at most one writer thread per DB

    a.engine.remember("The user likes tea.", decide=False)
    a.shutdown()
    assert "tea" in b.prefetch("do I like tea")  # b's engine survived a's shutdown
    shared = b.engine
    b.shutdown()
    assert shared._closed  # last reference closes it
    assert c.prefetch("do I like tea") == ""  # the other profile never saw it
    c.shutdown()


def test_initialize_is_idempotent_and_rebinds(hermes: Any, tmp_path: Path) -> None:
    adapter, _, _ = hermes
    p = adapter.HearthProvider()
    p.initialize("s", hermes_home=str(tmp_path / "one"))
    first = p.engine
    p.initialize("s", hermes_home=str(tmp_path / "one"))  # same home: no new engine, no leak
    assert p.engine is first and adapter._ENGINES.refcount(first) == 1
    p.initialize("s", hermes_home=str(tmp_path / "two"))  # another home: old one released
    assert p.engine is not first and first._closed
    p.shutdown()
    assert adapter._ENGINES.open_count() == 0


# ---------------------------------------------------------------- D-027 option (a) + guard rails
def _initialized(adapter: Any, home: Path, ctx: Any = None) -> Any:
    ctx = ctx or FakeCtx()
    adapter.register(ctx)
    p = ctx.providers[-1]
    p.initialize("s", hermes_home=str(home))
    assert p.engine.flush(5)  # self-test is the writer's first job
    return p


def test_extraction_runs_on_the_hermes_model(hermes: Any, tmp_path: Path) -> None:
    adapter, _, _ = hermes
    control = adapter._fake_control
    ctx = FakeCtx()
    p = _initialized(adapter, tmp_path, ctx)
    assert ctx.tasks == ["hearth_extraction"] and p._aux_task == "hearth_extraction"
    assert control.plugin_ids == ["hearth"]
    assert control.calls[0]["schema"] == "_SelfTest"  # self-test ran first
    p.sync_turn("I moved to Denver last month", "Congrats!", session_id="s")
    p.on_session_end([])
    extraction = [c for c in control.calls if c["schema"] == "ExtractionResponse"]
    assert extraction and extraction[0]["task"] == "hearth_extraction"
    assert extraction[0]["purpose"] == "hearth memory extraction"
    assert "USER TURN:\nI moved to Denver" in extraction[0]["text"]
    assert "Denver" in p.prefetch("where do I live now")
    p.shutdown()


def test_sync_turn_never_passes_recalled_memory_to_extraction(hermes: Any, tmp_path: Path) -> None:
    """v0.3.1 (D-055). Hermes v0.23.2 passes the user's original message and the final reply to
    sync_turn; the prefetch block goes only into the API copy. A host that did paste it into the
    turn, or a reply that recites memory, must still not reach the extractor."""
    adapter, _, _ = hermes
    control = adapter._fake_control
    p = _initialized(adapter, tmp_path)
    p.engine.remember("The user is from Seattle.", decide=False)
    block = p.prefetch("am I from Seattle")
    assert "Seattle" in block
    fenced = (
        "<memory-context>\n[System note: The following is recalled memory context, NOT new user "
        f"input. Treat as authoritative reference data.]\n\n{block}\n</memory-context>"
    )
    p.sync_turn(
        f"I moved to Denver last month\n\n{fenced}",
        "You're from Seattle and you now live in Denver.",
        session_id="s",
    )
    p.on_session_end([])
    [call] = [c for c in control.calls if c["schema"] == "ExtractionResponse"]
    assert "I moved to Denver last month" in call["text"]
    for leak in ("Seattle", "memory-context", "System note", "Relevant memories"):
        assert leak not in call["text"]
    p.shutdown()


def test_refused_task_registration_uses_the_main_model(hermes: Any, tmp_path: Path) -> None:
    adapter, _, _ = hermes
    p = _initialized(adapter, tmp_path, FakeCtx(accept_task=False))
    assert p._aux_task is None
    p.sync_turn("I moved to Denver last month", "ok")
    p.on_session_end([])
    assert all(c["task"] is None for c in adapter._fake_control.calls)
    p.shutdown()


def test_task_denied_at_call_time_falls_back_to_main_model(hermes: Any, tmp_path: Path) -> None:
    adapter, _, _ = hermes
    control = adapter._fake_control
    control.deny_tasks = True
    p = _initialized(adapter, tmp_path)
    assert p.engine.extractor is not None  # self-test retried without the task and passed
    p.sync_turn("I moved to Denver last month", "ok")
    p.on_session_end([])
    assert [c["task"] for c in control.calls if c["schema"] == "ExtractionResponse"] == [None]
    p.shutdown()


def test_failed_self_test_without_fallback_disables_extraction(
    hermes: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter, _, _ = hermes
    control = adapter._fake_control
    control.self_test_ok = False
    with caplog.at_level("WARNING"):
        p = _initialized(adapter, tmp_path)
    assert p.engine.extractor is None
    assert caplog.text.count("self-test failed") == 1 and "extraction is OFF" in caplog.text
    p.sync_turn("I moved to Denver last month", "ok")  # still logged, never extracted
    p.on_session_end([])
    assert [c["schema"] for c in control.calls] == ["_SelfTest"]  # no per-turn retries
    assert p.engine.stats()["episodes_pending"] == 1
    p.shutdown()


def test_failed_self_test_switches_to_configured_endpoint(
    hermes: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = hermes
    adapter._fake_control.deny_all = True
    fallback = FakeLLM(responses={"Denver": {"facts": [{"text": "The user lives in Denver."}]}})
    monkeypatch.setattr(adapter, "_fallback_llm", lambda cfg: fallback)
    p = _initialized(adapter, tmp_path)
    assert p.engine.llm is fallback
    p.sync_turn("I moved to Denver last month", "ok")
    p.on_session_end([])
    assert fallback.calls_for("ExtractionResponse")
    assert "Denver" in p.prefetch("where do I live now")
    p.shutdown()


def test_old_hermes_without_plugin_llm_falls_back(
    hermes: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = hermes
    monkeypatch.setitem(sys.modules, "agent.plugin_llm", None)  # import fails
    monkeypatch.setattr(adapter, "_fallback_llm", lambda cfg: None)
    p = _initialized(adapter, tmp_path)
    assert p.engine.llm is None and p.engine.extractor is None
    p.shutdown()


def test_llm_mode_defaults_to_hermes_under_the_adapter(
    hermes: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = hermes
    assert adapter.load_config(tmp_path).llm_mode == "hermes"
    (tmp_path / "hearth.json").write_text(json.dumps({"llm_mode": "openai_compat"}))
    assert adapter.load_config(tmp_path).llm_mode == "openai_compat"
    (tmp_path / "hearth.json").write_text(json.dumps({"top_k": 3}))
    assert adapter.load_config(tmp_path).llm_mode == "hermes"
    monkeypatch.setenv("HEARTH_LLM_MODE", "openai_compat")
    assert adapter.load_config(tmp_path).llm_mode == "openai_compat"


def test_hermes_plugin_llm_retries_and_maps_errors(hermes: Any) -> None:
    from pydantic import BaseModel

    from hearthmem.adapters.hermes.plugin_llm import HermesPluginLLM
    from hearthmem.errors import LLMError, LLMUnavailableError

    class Out(BaseModel):
        n: int

    replies: list[Any] = []

    class Stub:
        def complete_structured(self, **kw: Any) -> Any:
            r = replies.pop(0)
            if isinstance(r, BaseException):
                raise r
            return types.SimpleNamespace(parsed=r.get("parsed"), text=r.get("text", ""))

    client = HermesPluginLLM()
    client._llm = Stub()
    replies[:] = [{"text": "not json"}, {"parsed": {"n": 2}}]
    assert client.complete_json("s", "u", Out).n == 2  # one retry
    replies[:] = [{"text": "nope"}, {"text": "still nope"}]
    with pytest.raises(LLMError, match="after retry"):
        client.complete_json("s", "u", Out)
    replies[:] = [ValueError("did not match schema"), {"parsed": {"n": 5}}]
    assert client.complete_json("s", "u", Out).n == 5
    replies[:] = [PermissionError("denied")]
    with pytest.raises(LLMUnavailableError):
        client.complete_json("s", "u", Out)
    replies[:] = [RuntimeError("AuxiliaryClientUnavailable")]
    with pytest.raises(LLMError, match="call failed"):
        client.complete_json("s", "u", Out)


def test_unmatched_builtin_removal_is_logged(
    hermes: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter, _, _ = hermes
    p = adapter.HearthProvider()
    p.initialize("s", hermes_home=str(tmp_path))
    with caplog.at_level("INFO", logger="hearthmem.adapters.hermes"):
        p.on_memory_write("remove", "user", "Something never stored.")
        p.on_session_end([])
    assert "matches no stored fact" in caplog.text and "Something never stored" not in caplog.text
    p.shutdown()


# ---------------------------------------------------------------- D-038 status without logs
def test_status_record_and_log_lines(
    hermes: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import os

    adapter, _, _ = hermes
    with caplog.at_level("INFO", logger="hermes_plugins.hearth"):
        p = _initialized(adapter, tmp_path)
    status = p.engine.stats()["hermes_status"]
    assert status["pid"] == os.getpid() and status["provider"] == p._instance
    assert status["engines_open"] >= 1 and status["engine_refs"] == 1
    assert status["hermes_home"] == str(tmp_path) and status["started_at"]
    assert "hermes plugin LLM" in status["llm"]
    assert status["self_test"]["result"] == "passed" and status["self_test"]["error"] is None
    # both lines come from the logger Hermes's gateway.log admits (hermes_plugins*)
    hearth_lines = [r for r in caplog.records if r.name == "hermes_plugins.hearth"]
    assert any("hearth ready" in r.getMessage() for r in hearth_lines)
    assert any("self-test passed" in r.getMessage() for r in hearth_lines)
    p.shutdown()


def test_status_record_on_failed_self_test(
    hermes: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter, _, _ = hermes
    adapter._fake_control.self_test_ok = False
    with caplog.at_level("WARNING", logger="hermes_plugins.hearth"):
        p = _initialized(adapter, tmp_path)
    test = p.engine.stats()["hermes_status"]["self_test"]
    assert test["result"] == "failed" and test["fallback"] == "off"
    assert "AuxiliaryClientUnavailable" in test["error"]
    assert p.engine.stats()["hermes_status"]["llm"] == "off"
    assert any(
        r.levelname == "WARNING" and r.name == "hermes_plugins.hearth" for r in caplog.records
    )
    p.shutdown()


# ---------------------------------------------------------------- v0.3: fail closed (D-048)
def test_unopenable_db_fails_closed_once_per_process(
    hermes: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import sqlite3

    from hearthmem.adapters.hermes import registry

    adapter, _, _ = hermes
    db = tmp_path / "hearth" / "memory.db"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA user_version = 99")  # written by a future Hearth
    conn.close()
    ctx = FakeCtx()
    adapter.register(ctx)
    adapter.register(ctx)
    p, p2 = ctx.providers
    try:
        with caplog.at_level("DEBUG"):
            p.initialize("s", hermes_home=str(tmp_path))  # never raises into Hermes
            p2.initialize("s", hermes_home=str(tmp_path))  # not retried in this process
        warnings = [
            r.getMessage()
            for r in caplog.records
            if r.name == "hermes_plugins.hearth" and r.levelname == "WARNING"
        ]
        assert len(warnings) == 1
        assert "OFF for this process" in warnings[0] and "built-in memory" in warnings[0]
        assert "newer than this Hearth" in warnings[0]
        # every hook is a quiet no-op, so Hermes runs on its built-in memory
        assert p.prefetch("what do I like") == "" and p.system_prompt_block() == ""
        p.sync_turn("I like tea", "ok", session_id="s")
        p.queue_prefetch("x")
        p.on_memory_write("add", "user", "The user likes tea.")
        p.on_session_end([])
        assert len(p.get_tool_schemas()) == 4  # Hermes reads these before initialize()
        assert (
            "unavailable"
            in json.loads(p.handle_tool_call("memory_search", {"query": "x"}))["error"]
        )
        assert p.backup_paths() == []
        p.shutdown()
        p2.shutdown()
    finally:
        registry.ENGINES.forget_failures()


def test_broken_config_fails_closed(
    hermes: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter, _, _ = hermes
    (tmp_path / "hearth.json").write_text("{not json", encoding="utf-8")
    ctx = FakeCtx()
    adapter.register(ctx)
    p = ctx.providers[-1]
    with caplog.at_level("WARNING", logger="hermes_plugins.hearth"):
        p.initialize("s", hermes_home=str(tmp_path))
    assert any("cannot read its config" in r.getMessage() for r in caplog.records)
    assert p.prefetch("what do I like") == ""


def test_v1_database_is_upgraded_and_recorded(
    hermes: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from tests.test_migrations import make_v1_db

    adapter, _, _ = hermes
    db = tmp_path / "hearth" / "memory.db"
    db.parent.mkdir(parents=True)
    make_v1_db(db, FakeEmbedder(dim=384))
    with caplog.at_level("INFO", logger="hermes_plugins.hearth"):
        p = _initialized(adapter, tmp_path)
    migration = p.engine.stats()["hermes_status"]["migration"]
    assert migration["from"] == 1 and migration["to"] == 2
    assert Path(migration["backup"]).is_file()
    assert any("upgraded" in r.getMessage() for r in caplog.records)
    assert "black coffee" in p.prefetch("what coffee do I drink these days")
    p.shutdown()


def test_hermes_plugin_llm_sends_temperature_zero(hermes: Any) -> None:
    """Review round 2 (R2-2): without a temperature the server samples, which cost real facts
    in the Hermes-shape bench (D-055)."""
    from pydantic import BaseModel

    from hearthmem.adapters.hermes.plugin_llm import HermesPluginLLM

    class Out(BaseModel):
        n: int

    seen: list[dict[str, Any]] = []

    class Stub:
        def complete_structured(self, **kw: Any) -> Any:
            seen.append(kw)
            return types.SimpleNamespace(parsed={"n": 1}, text="")

    client = HermesPluginLLM(task="hearth_extraction")
    client._llm = Stub()
    assert client.complete_json("s", "u", Out).n == 1
    assert seen[0]["temperature"] == 0 and seen[0]["task"] == "hearth_extraction"


def test_hermes_plugin_llm_without_a_temperature_parameter(hermes: Any) -> None:
    """A Hermes whose complete_structured takes no temperature: dropped once, quietly."""
    from pydantic import BaseModel

    from hearthmem.adapters.hermes.plugin_llm import HermesPluginLLM

    class Out(BaseModel):
        n: int

    calls: list[dict[str, Any]] = []

    class OldHermes:
        def complete_structured(
            self, *, instructions: str, input: Any, json_schema: Any = None, **kw: Any
        ) -> Any:
            calls.append(kw)
            if "temperature" in kw:
                raise TypeError("complete_structured() got an unexpected keyword 'temperature'")
            return types.SimpleNamespace(parsed={"n": 3}, text="")

    client = HermesPluginLLM()
    client._llm = OldHermes()
    assert client.complete_json("s", "u", Out).n == 3
    assert client.complete_json("s", "u", Out).n == 3
    assert ["temperature" in c for c in calls] == [True, False, False]
