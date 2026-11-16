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
    monkeypatch.setattr(engine_mod, "FastEmbedEmbedder", lambda *a, **k: FakeEmbedder(dim=384))
    monkeypatch.setattr(engine_mod, "llm_from_config", lambda cfg: llm)
    adapter = importlib.reload(importlib.import_module("hearthmem.adapters.hermes"))
    yield adapter, spawned, llm
    monkeypatch.undo()
    importlib.reload(adapter)  # rebind to the no-Hermes base for other tests


class FakeCtx:
    def __init__(self) -> None:
        self.providers: list[Any] = []

    def register_memory_provider(self, provider: Any) -> None:
        self.providers.append(provider)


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
