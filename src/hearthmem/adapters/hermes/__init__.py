"""Hermes Agent memory provider (HANDOFF §11.1), written against Hermes's real ABC
(``agent/memory_provider.py``, verified 2026-11-16; decisions D-028).

Installed with ``hermes plugins install hvhvuu/hearth-memory`` (D-037) and selected with
``memory.provider: hearth``. Also reachable through the ``hermes_agent.memory_providers`` entry
point when ``hearthmem`` is pip-installed.

**Absolute imports only (D-042).** Hermes's memory loader execs this directory from disk as an
isolated top-level package (e.g. ``_hermes_user_memory.hermes__source_<hash>``), and also execs
each sibling module (``plugin_llm.py``, ``registry.py``) as its submodule. Relative imports that
reach outside this directory (``from ...config import ...``) then fail with "attempted relative
import beyond top-level package", which on the live install left Hermes with "loaded but no
provider instance found". Every import here names ``hearthmem`` explicitly, and the shared
process-wide state lives in ``hearthmem.adapters.hermes.registry``.

Hermes rules this follows:
* every background thread is made with ``agent.memory_provider.spawn_context_thread``;
* all storage binds to the ``hermes_home`` passed to ``initialize()``; nothing profile-specific
  lives at module or class level, and ``register`` makes a new instance per call;
* ``sync_turn`` and ``prefetch`` never wait on the LLM; ``is_available`` makes no network calls.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_hearthmem_importable() -> None:
    """Hermes's package manager installs our dependencies but maybe not ``hearthmem`` itself;
    when this directory was exec'd from a checkout, put that checkout's ``src`` on the path."""
    try:
        import hearthmem  # noqa: F401
    except ImportError:
        src = Path(__file__).resolve().parents[3]  # .../src/hearthmem/adapters/hermes -> .../src
        if (src / "hearthmem").is_dir() and str(src) not in sys.path:
            sys.path.insert(0, str(src))


_ensure_hearthmem_importable()

import contextlib  # noqa: E402
import functools  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import sqlite3  # noqa: E402
import threading  # noqa: E402
from collections.abc import Callable  # noqa: E402
from typing import Any  # noqa: E402

from pydantic import BaseModel  # noqa: E402

from hearthmem._version import __version__  # noqa: E402
from hearthmem.adapters.hermes.plugin_llm import AUX_TASK, HermesPluginLLM  # noqa: E402
from hearthmem.adapters.hermes.registry import (  # noqa: E402
    ENGINES as _ENGINES,
)
from hearthmem.adapters.hermes.registry import (  # noqa: E402
    INSTANCE_IDS as _INSTANCE_IDS,
)
from hearthmem.adapters.hermes.registry import (  # noqa: E402
    SESSION_END_FLUSH_S,
    EngineUnavailableError,
)
from hearthmem.config import ENV_PREFIX, Config  # noqa: E402
from hearthmem.engine import HearthEngine  # noqa: E402
from hearthmem.errors import HearthError, LLMError, LLMUnavailableError  # noqa: E402
from hearthmem.llm import LLMClient, describe_llm, llm_from_config  # noqa: E402
from hearthmem.models import utc_now  # noqa: E402
from hearthmem.scrub import scrub  # noqa: E402
from hearthmem.status import update_status  # noqa: E402
from hearthmem.tools import HERMES_TOOLS, call_tool, openai_schemas  # noqa: E402

log = logging.getLogger(__name__)
#: Startup and self-test lines go here. Hermes attaches its file handlers to the root logger:
#: agent.log takes INFO+ from any logger, but gateway.log only admits loggers named gateway*,
#: hermes_plugins*, plugins.platforms* (verified in hermes_logging.py, 2026-11-16). This name
#: reaches both, and WARNINGs also land in errors.log (D-038).
status_log = logging.getLogger("hermes_plugins.hearth")

PROVIDER_NAME = "hearth"
CONFIG_FILENAME = "hearth.json"  # <hermes_home>/hearth.json (§11.1)
DATA_DIRNAME = "hearth"  # <hermes_home>/hearth/memory.db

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


class _SelfTest(BaseModel):
    ok: bool


_SELF_TEST_SYSTEM = 'Health check for a background memory plugin. Reply with exactly {"ok": true}.'


def _fallback_llm(config: Config) -> LLMClient | None:
    """Option (c): an OpenAI-compatible endpoint from hearth.json/env, if one is configured."""
    return llm_from_config(config.merged({"llm_mode": "openai_compat"}))


def _build_llm(config: Config, aux_task: str | None) -> LLMClient | None:
    """``llm_mode = "hermes"``: Hermes's plugin LLM (D-027 a), else the (c) fallback."""
    if config.llm_mode != "hermes":
        return llm_from_config(config)
    try:
        return HermesPluginLLM(task=aux_task)
    except (ImportError, AttributeError) as exc:
        fallback = _fallback_llm(config)
        status_log.warning(
            "hearth: Hermes plugin LLM unavailable (%s); extraction %s",
            exc,
            "uses the configured OpenAI-compatible endpoint" if fallback else "is off",
        )
        return fallback


def _self_test_job(engine: HearthEngine) -> None:
    """First writer job when ``llm_mode = "hermes"`` (D-035): one tiny call, logged once.

    On a trust denial with a task routed, retry on the main model (the task registration may
    not have reached Hermes). If it still fails, switch to the (c) fallback if configured,
    otherwise disable extraction: turns keep being logged and drain once it's fixed.
    """
    llm = engine.llm
    if not isinstance(llm, HermesPluginLLM):
        return
    timeout = min(engine.config.llm_timeout_s, 30.0)
    try:
        try:
            llm.complete_json(_SELF_TEST_SYSTEM, "ping", _SelfTest, timeout_s=timeout)
        except LLMUnavailableError:
            if not llm.task:
                raise
            status_log.info("hearth: task %r was refused; retrying on the main model", llm.task)
            llm.task = None
            llm.complete_json(_SELF_TEST_SYSTEM, "ping", _SelfTest, timeout_s=timeout)
        status_log.info("hearth: extraction self-test passed via %s", llm.describe())
        _record(
            engine,
            llm=llm.describe(),
            self_test={"result": "passed", "error": None, "fallback": None, "at": utc_now()},
        )
    except LLMError as exc:
        fallback = _fallback_llm(engine.config)
        engine.set_llm(fallback)
        _record(
            engine,
            llm=describe_llm(fallback),
            self_test={
                "result": "failed",
                "error": str(exc)[:300],
                "fallback": "openai_compat" if fallback is not None else "off",
                "at": utc_now(),
            },
        )
        if fallback is not None:
            status_log.warning(
                "hearth: extraction self-test failed (%s); using the configured "
                "OpenAI-compatible endpoint instead",
                exc,
            )
            engine.extract_pending()
        else:
            status_log.warning(
                "hearth: extraction self-test failed (%s); extraction is OFF for this process. "
                "Turns are still logged; fix the cause and restart, or set llm_base_url + "
                "llm_model in hearth.json (see docs/hermes.md)",
                exc,
            )


def _record(engine: HearthEngine, **changes: Any) -> None:
    """Update the status record in the DB (D-038); never let bookkeeping break the provider."""
    try:
        update_status(engine.store, changes)
    except Exception:
        log.debug("could not write the hearth status record", exc_info=True)


def _new_engine(config: Config, *, aux_task: str | None = None) -> HearthEngine:
    engine = HearthEngine(
        config,
        thread_factory=hermes_thread_factory,
        llm=_build_llm(config, aux_task),
        auto_consolidate=config.consolidate_auto,
    )
    # Engine-level status first, so the self-test can't race ahead of it.
    if isinstance(engine.llm, HermesPluginLLM):
        _record(
            engine,
            llm=engine.llm.describe(),
            self_test={"result": "pending", "error": None, "fallback": None, "at": utc_now()},
        )
        # Before any extraction job: the writer runs jobs in order.
        engine.writer.submit(functools.partial(_self_test_job, engine))
    else:
        reason = f"llm_mode = {config.llm_mode}" if engine.llm is not None else "no LLM configured"
        _record(
            engine,
            llm=describe_llm(engine.llm),
            self_test={
                "result": "not run",
                "error": None,
                "fallback": None,
                "reason": reason,
                "at": utc_now(),
            },
        )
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
        #: auxiliary task key Hermes accepted in register(), if any (routes extraction to a
        #: model chosen under ``auxiliary.hearth_extraction`` in config.yaml)
        self._aux_task: str | None = None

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
        """Open (or share) the engine for this profile. **Fails closed** (D-048): if the config,
        the database or a schema migration fails, Hearth logs one WARNING on
        ``hermes_plugins.hearth`` and stays off for this process. Every hook then does nothing,
        so Hermes runs on its built-in memory; it never raises into Hermes or retries in a loop."""
        home = kwargs.get("hermes_home")
        if not home:
            status_log.warning("hearth: Hermes passed no hermes_home; Hearth is off")
            return
        new_home = Path(home)
        try:
            config = load_config(new_home)
        except Exception as exc:
            status_log.warning(
                "hearth: cannot read its config in %s (%s). Hearth is OFF for this process; "
                "Hermes's built-in memory keeps working. Fix hearth.json and restart the gateway.",
                new_home,
                exc,
            )
            return
        if self._engine is not None:
            if _ENGINES.key(self._engine.config) == _ENGINES.key(config):
                log.debug("hearth: initialize() again for the same home; keeping the engine")
                return
            self.shutdown()  # re-initialized for another profile: release the old engine first
        self._hermes_home = new_home
        try:
            engine = _ENGINES.acquire(
                config, functools.partial(_new_engine, aux_task=self._aux_task)
            )
        except EngineUnavailableError as exc:
            if exc.first:
                status_log.warning(
                    "hearth: could not open %s (%s). Hearth is OFF for this process and Hermes "
                    "uses its built-in memory. A failed schema upgrade changes nothing (the "
                    "database is left as it was, with a backup next to it); see Rollback in "
                    "docs/hermes.md. Restart the gateway to try again.",
                    config.resolved_db_path,
                    exc.reason,
                )
            else:
                log.debug("hearth: still off in this process: %s", exc.reason)
            return
        self._engine = engine
        migration = getattr(engine.store, "migration", None)
        if migration:
            status_log.info(
                "hearth: upgraded %s from schema v%s to v%s; the old file is backed up at %s",
                config.resolved_db_path,
                migration.get("from"),
                migration.get("to"),
                migration.get("backup"),
            )
            _record(engine, migration=migration)
        queued = engine.extract_pending()
        _record(
            engine,
            started_at=utc_now(),
            pid=os.getpid(),
            provider=self._instance,
            engine_refs=_ENGINES.refcount(engine),
            engines_open=_ENGINES.open_count(),
            hermes_home=str(new_home),
            hearth_version=__version__,
            pending_at_start=queued,
        )
        # PID + instance counter: on the real install, the Hermes log (and the status record
        # above, for when logs aren't visible) show how often initialize() runs per process.
        status_log.info(
            "hearth ready: pid=%d provider=#%d engine_refs=%d engines_open=%d db=%s backend=%s "
            "llm=%s pending=%d",
            os.getpid(),
            self._instance,
            _ENGINES.refcount(engine),
            _ENGINES.open_count(),
            config.resolved_db_path,
            engine.store.vector_backend,
            describe_llm(engine.llm),
            queued,
        )

    def shutdown(self) -> None:
        if self._engine is not None:
            _ENGINES.release(self._engine)
            self._engine = None

    @property
    def engine(self) -> HearthEngine:
        if self._engine is None:
            raise HearthError(
                "Hearth memory is unavailable in this process (not initialized, or its database "
                "failed to open; see the hermes_plugins.hearth warning)"
            )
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
                else:
                    # Exact-text match only: a removal worded differently from what was stored
                    # does nothing, so say so (no fact text at INFO: §12 logging rule).
                    log.info(
                        "hearth: Hermes removed a built-in memory entry (%d chars) that matches no "
                        "stored fact exactly; nothing retracted. Use memory_forget if needed.",
                        len(text),
                    )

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
    """``<hermes_home>/hearth.json`` (if present) + ``HEARTH_*`` env, data under ``hearth/``.

    Under Hermes, ``llm_mode`` defaults to ``"hermes"`` (the user's own model, D-027) unless the
    file or ``HEARTH_LLM_MODE`` says otherwise.
    """
    path = hermes_home / CONFIG_FILENAME
    cfg = Config.load(path if path.is_file() else None, data_dir=hermes_home / DATA_DIRNAME)
    explicit = f"{ENV_PREFIX}LLM_MODE" in os.environ
    if path.is_file():
        with contextlib.suppress(ValueError):  # Config.load already raised for a broken file
            explicit = explicit or "llm_mode" in json.loads(path.read_text(encoding="utf-8-sig"))
    return cfg if explicit else cfg.merged({"llm_mode": "hermes"})


def make_provider(ctx: Any) -> HearthProvider:
    """A new provider instance for one Hermes load, with the ``hearth_extraction`` auxiliary
    task registered when Hermes accepts it (so the operator can route extraction to a cheaper
    model under ``auxiliary.hearth_extraction``). The memory-provider ctx forwards
    ``register_*`` calls and returns None if Hermes refused; then extraction uses the main model.
    """
    provider = HearthProvider()
    try:
        handle = ctx.register_auxiliary_task(
            AUX_TASK,
            display_name="Hearth memory extraction",
            description="Background extraction of durable facts by the Hearth memory provider",
        )
        provider._aux_task = AUX_TASK if handle is not None else None
    except Exception as exc:  # older Hermes, or a ctx without the method
        log.debug("hearth: auxiliary task not registered: %s", exc)
    return provider


def register(ctx: Any) -> None:
    """Entry point for Hermes (``hermes_agent.memory_providers``): a new instance per call.

    Calls ``ctx.register_memory_provider`` directly: Hermes's discovery recognises a provider
    directory by that call (or a ``MemoryProvider`` subclass) in its source (D-042).
    """
    ctx.register_memory_provider(make_provider(ctx))


__all__ = ["HearthProvider", "hermes_thread_factory", "load_config", "make_provider", "register"]
