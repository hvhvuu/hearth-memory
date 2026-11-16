"""Hermes Agent memory provider (HANDOFF §11.1), written against Hermes's real ABC
(``agent/memory_provider.py``, verified 2026-11-16; decisions D-028).

Install the package into Hermes's venv and set ``memory.provider: hearth`` in config.yaml.
Hermes finds it through the ``hermes_agent.memory_providers`` entry point -> ``register``.

Hermes rules this follows:
* every background thread is made with ``agent.memory_provider.spawn_context_thread``;
* all storage binds to the ``hermes_home`` passed to ``initialize()``; nothing profile-specific
  lives at module or class level, and ``register`` makes a new instance per call;
* ``sync_turn`` and ``prefetch`` never wait on the LLM; ``is_available`` makes no network calls.
"""

from __future__ import annotations

import importlib
import itertools
import json
import logging
import os
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ...config import Config
from ...engine import HearthEngine
from ...errors import HearthError
from ...scrub import scrub
from ...tools import HERMES_TOOLS, call_tool, openai_schemas

log = logging.getLogger(__name__)

PROVIDER_NAME = "hearth"
CONFIG_FILENAME = "hearth.json"  # <hermes_home>/hearth.json (§11.1)
DATA_DIRNAME = "hearth"  # <hermes_home>/hearth/memory.db
SESSION_END_FLUSH_S = 5.0

# Hermes setup-field name -> Config key. The API key is a secret: Hermes keeps it in its .env
# under HEARTH_LLM_API_KEY, and Config reads it from the environment; it's never written here.
_SETUP_TO_CONFIG = {"llm_mode": "llm_mode", "base_url": "llm_base_url", "model": "llm_model"}


def _hermes_module() -> Any:
    try:
        return importlib.import_module("agent.memory_provider")
    except ImportError:
        return None


def _base_class() -> type:
    mod = _hermes_module()
    base = getattr(mod, "MemoryProvider", None) if mod is not None else None
    return base if isinstance(base, type) else object


_MemoryProviderBase: Any = _base_class()


def hermes_thread_factory(target: Callable[[], None], name: str) -> threading.Thread:
    """``BackgroundWriter`` factory: Hermes's ``spawn_context_thread`` returns an *unstarted*
    thread with the caller's contextvars (the active profile) bound; our contract is a started
    one, so start it here. Falls back to a plain daemon thread outside Hermes."""
    mod = _hermes_module()
    spawn = getattr(mod, "spawn_context_thread", None) if mod is not None else None
    if spawn is None:
        log.debug("spawn_context_thread unavailable; using a plain daemon thread")
        thread = threading.Thread(target=target, name=name, daemon=True)
    else:
        thread = spawn(target, name=name, daemon=True)
    thread.start()
    return thread


class _EngineRegistry:
    """Process-wide engines keyed by resolved DB path, reference-counted (D-033).

    Hermes builds a new provider object every time it loads one, and how often that happens per
    process isn't documented. Without this, every instance would open its own writer thread and
    NumPy index on the same file. The DB path is ``<hermes_home>/hearth/memory.db``, so it
    already encodes the profile: different profiles never share an engine.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, list[Any]] = {}  # key -> [engine, refcount]

    @staticmethod
    def key(config: Config) -> str:
        return str(config.resolved_db_path.resolve())

    def acquire(self, config: Config, factory: Callable[[Config], HearthEngine]) -> HearthEngine:
        k = self.key(config)
        with self._lock:
            entry = self._entries.get(k)
            if entry is None:
                entry = [factory(config), 0]
                self._entries[k] = entry
            elif entry[0].config != config:
                log.info("hearth: reusing the open engine for %s (its config was loaded first)", k)
            entry[1] += 1
            engine: HearthEngine = entry[0]
            return engine

    def release(self, engine: HearthEngine) -> bool:
        """Drop one reference; close the engine when it was the last. Returns True if closed."""
        k = self.key(engine.config)
        with self._lock:
            entry = self._entries.get(k)
            if entry is None or entry[0] is not engine:
                return False
            entry[1] -= 1
            if entry[1] > 0:
                return False
            del self._entries[k]
        engine.close(timeout=SESSION_END_FLUSH_S)
        return True

    def open_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def refcount(self, engine: HearthEngine) -> int:
        with self._lock:
            entry = self._entries.get(self.key(engine.config))
            return int(entry[1]) if entry is not None and entry[0] is engine else 0


_ENGINES = _EngineRegistry()
_INSTANCE_IDS = itertools.count(1)


def _new_engine(config: Config) -> HearthEngine:
    engine = HearthEngine(config, thread_factory=hermes_thread_factory)
    warm = getattr(engine.embedder, "warmup", None)
    if callable(warm):
        # Load the ONNX model off the reply path so the first prefetch is warm (§9.1).
        # The embedder is shared per process (D-033), so this is a no-op after the first time.
        hermes_thread_factory(warm, "hearth-warmup")
    return engine


class HearthProvider(_MemoryProviderBase):  # type: ignore[misc]
    """Hearth as Hermes's external memory provider: prefetch recall, async extraction, tools."""

    def __init__(self) -> None:
        self._engine: HearthEngine | None = None
        self._hermes_home: Path | None = None
        self._instance = next(_INSTANCE_IDS)

    # ------------------------------------------------------------------ identity / availability
    @property
    def name(self) -> str:
        return PROVIDER_NAME

    def is_available(self) -> bool:
        """Config and dependencies only; no network (Hermes rule)."""
        return not self.unavailable_reason()

    def unavailable_reason(self) -> str:
        try:
            conn = sqlite3.connect(":memory:")
            try:
                conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
            finally:
                conn.close()
        except sqlite3.Error as exc:
            return f"SQLite FTS5 unavailable: {exc}"
        return ""

    # ------------------------------------------------------------------ lifecycle
    def initialize(self, session_id: str, **kwargs: Any) -> None:
        home = kwargs.get("hermes_home")
        if not home:
            raise HearthError("Hermes did not pass hermes_home to initialize()")
        new_home = Path(home)
        config = load_config(new_home)
        if self._engine is not None:
            if _ENGINES.key(self._engine.config) == _ENGINES.key(config):
                log.debug("hearth: initialize() again for the same home; keeping the engine")
                return
            self.shutdown()  # re-initialized for another profile: release the old engine first
        self._hermes_home = new_home
        engine = _ENGINES.acquire(config, _new_engine)
        self._engine = engine
        queued = engine.extract_pending()
        # PID + instance counter: on the real install, the Hermes log shows how often
        # initialize() runs per process (v0.2 review, must-fix 2).
        log.info(
            "hearth ready: pid=%d provider=#%d engine_refs=%d engines_open=%d db=%s backend=%s "
            "llm=%s pending=%d",
            os.getpid(),
            self._instance,
            _ENGINES.refcount(engine),
            _ENGINES.open_count(),
            config.resolved_db_path,
            engine.store.vector_backend,
            "on" if engine.llm is not None else "off",
            queued,
        )

    def shutdown(self) -> None:
        if self._engine is not None:
            _ENGINES.release(self._engine)
            self._engine = None

    @property
    def engine(self) -> HearthEngine:
        if self._engine is None:
            raise HearthError("hearth provider used before initialize()")
        return self._engine

    # ------------------------------------------------------------------ config
    def get_config_schema(self) -> list[dict[str, Any]]:
        """Fields for ``hermes memory setup``. Format follows the Holographic provider
        (key/description/default/choices); ``secret``/``env_var`` per the spec [unverified]."""
        return [
            {
                "key": "llm_mode",
                "description": "Where extraction runs: an OpenAI-compatible endpoint now; "
                "'hermes' (your Hermes model) is pending decision D-027.",
                "default": "openai_compat",
                "choices": ["openai_compat", "hermes"],
            },
            {
                "key": "base_url",
                "description": "OpenAI-compatible base URL, e.g. http://localhost:11434/v1",
                "default": "",
            },
            {"key": "model", "description": "Model name for fact extraction", "default": ""},
            {
                "key": "api_key",
                "description": "API key for the endpoint (stored in Hermes's .env, never in "
                "hearth.json)",
                "default": "",
                "secret": True,
                "env_var": "HEARTH_LLM_API_KEY",
            },
        ]

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        """Write the non-secret setup values to ``<hermes_home>/hearth.json`` (merged)."""
        path = Path(hermes_home) / CONFIG_FILENAME
        current: dict[str, Any] = {}
        if path.is_file():
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                log.warning("ignoring unreadable %s", path)
        for key, value in values.items():
            if key in _SETUP_TO_CONFIG and value not in (None, ""):
                current[_SETUP_TO_CONFIG[key]] = value
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")

    def backup_paths(self) -> list[str]:
        if self._engine is None:
            return []
        return [str(self._engine.config.resolved_db_path)]

    # ------------------------------------------------------------------ read path
    def system_prompt_block(self) -> str:
        return self._engine.system_prompt_block() if self._engine is not None else ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        engine = self._engine
        if engine is None or engine.config.recall_mode == "tools":
            return ""
        return engine.recall(query).block

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Warm the query-embedding cache in the background."""
        engine = self._engine
        if engine is not None and query:
            engine.writer.submit(lambda: engine.warm(query))

    # ------------------------------------------------------------------ write path
    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: list[dict[str, Any]] | None = None,
        turn_author: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Log the turn (one short insert) and queue extraction. Never blocks (Hermes rule)."""
        if self._engine is None or not (user_content or "").strip():
            return
        self._engine.observe_turn(user_content, assistant_content or "", session_id=session_id)

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        if self._engine is not None and not self._engine.flush(SESSION_END_FLUSH_S):
            log.info("hearth: extraction still running at session end; it will finish later")

    def on_pre_compress(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        # Turns are already logged by sync_turn, so there's nothing to rescue (§11.1).
        return ""

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Mirror Hermes's built-in USER.md / MEMORY.md writes as facts (off the caller's thread)."""
        engine = self._engine
        text = " ".join((content or "").split())
        if engine is None or not text or scrub(text).redactions:
            return
        act = (action or "").lower()
        if act in ("remove", "delete"):

            def _retract() -> None:
                fid = engine.store.find_fact(text, engine.self_entity_id())
                if fid is not None:
                    engine.store.retract(fid, "removed from Hermes built-in memory")

            engine.writer.submit(_retract)
            return
        confidence = 0.95 if (target or "").lower() == "user" else 0.9
        engine.writer.submit(lambda: engine.remember(text, confidence=confidence, decide=False))

    # ------------------------------------------------------------------ tools
    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return openai_schemas(HERMES_TOOLS)

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        if tool_name not in HERMES_TOOLS:
            return json.dumps({"error": f"unknown tool {tool_name}"})
        try:
            return json.dumps(call_tool(self.engine, tool_name, args or {}), default=str)
        except HearthError as exc:
            return json.dumps({"error": str(exc)})


def load_config(hermes_home: Path) -> Config:
    """``<hermes_home>/hearth.json`` (if present) + ``HEARTH_*`` env, data under ``hearth/``."""
    path = hermes_home / CONFIG_FILENAME
    return Config.load(path if path.is_file() else None, data_dir=hermes_home / DATA_DIRNAME)


def register(ctx: Any) -> None:
    """Entry point for Hermes (``hermes_agent.memory_providers``): a new instance per call."""
    ctx.register_memory_provider(HearthProvider())


__all__ = ["HearthProvider", "hermes_thread_factory", "load_config", "register"]
