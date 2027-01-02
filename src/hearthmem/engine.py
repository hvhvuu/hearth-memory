"""HearthEngine: the only thing adapters (CLI, MCP, Hermes, API) talk to."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from types import TracebackType
from typing import Any

from . import consolidate as _consolidate
from .config import Config
from .embed import Embedder, FastEmbedEmbedder, shared_embedder
from .errors import HearthError
from .extract import ExtractedFact, ExtractionOutcome, Extractor
from .identity import (
    SELF_WORDS,
    SelfRepairReport,
    plan_self_repair,
    self_name_in,
    stated_self_name,
    to_user_subject,
)
from .llm import LLMClient, llm_from_config
from .models import (
    ENTITY_TYPES,
    FACT_KINDS,
    SELF_ENTITY,
    AboutResult,
    Entity,
    Fact,
    FactKind,
    ForgetResult,
    RecallResult,
    RememberResult,
    ScoredFact,
    format_ts,
)
from .models import norm_name as _norm_name
from .retrieve import Retriever
from .status import read_status
from .store.base import MemoryStore
from .store.sqlite import SQLiteStore
from .text import PROFILE_HEADER, WakePhrases, strip_injected_memory
from .writer import BackgroundWriter, ThreadFactory

log = logging.getLogger(__name__)

_PROFILE_KINDS = frozenset({"attribute", "preference", "instruction"})

#: Recalls remembered per engine so extraction can compare a turn's facts with what was recalled
#: for it (v0.3.1 layer 3). In memory only: the read path never writes to the database.
_RECENT_RECALLS = 64
_RECENT_RECALL_TTL_S = 600.0


class HearthEngine:
    """Memory engine: ``remember`` / ``recall`` / ``search`` / ``forget`` / ``about`` / ``timeline``.

    Everything hangs off the instance (no module-level state), so several engines for
    different Hermes profiles can live in one process.
    """

    def __init__(
        self,
        config: Config | None = None,
        *,
        embedder: Embedder | None = None,
        store: MemoryStore | None = None,
        thread_factory: ThreadFactory | None = None,
        clock: Callable[[], datetime] | None = None,
        llm: LLMClient | object | None = ...,
        auto_consolidate: bool = False,
        self_repair: bool = True,
    ) -> None:
        """``llm``: omit to build one from config (``llm_base_url`` + ``llm_model``), pass
        ``None`` to disable extraction, or pass any ``LLMClient`` (e.g. ``FakeLLM`` in tests).

        ``auto_consolidate``: run nightly consolidation on the writer thread, on the first
        activity after ``consolidate_hour`` (long-lived engines only: the Hermes provider and
        the MCP server pass ``config.consolidate_auto``). Off for one-shot CLI and library use.

        ``self_repair``: on open, fold entities that are really the user into the ``user`` entity
        (v0.3.1, D-055; backs up first, and only writes when there is something to fix). Off
        only for ``hearth repair --dry-run``, which must not change anything.
        """
        self.config = config or Config.load()
        cfg = self.config
        # One ONNX model per process per (model, dim, threads): the model is stateless, and each
        # instance costs a ~1.4 s cold load and ~100 MB on the mini PC (D-033). The cache dir is
        # deliberately not in the key: it only says where the files live, and each Hermes profile
        # has its own; the first engine's cache dir is the one used.
        self.embedder: Embedder = embedder or shared_embedder(
            (cfg.embedding_model, cfg.embedding_dim, cfg.embed_threads),
            lambda: FastEmbedEmbedder(
                cfg.embedding_model,
                dim=cfg.embedding_dim,
                cache_dir=cfg.resolved_model_cache_dir,
                threads=cfg.embed_threads,
            ),
        )
        self.store: MemoryStore = store or SQLiteStore(
            self.config.resolved_db_path,
            embedding_model=self.embedder.model_name,
            embedding_dim=self.embedder.dim,
            vector_backend=self.config.vector_backend,
        )
        self.writer = BackgroundWriter(thread_factory=thread_factory)
        self.retriever = Retriever(
            self.store,
            self.embedder,
            self.config,
            on_recalled=self._queue_mark_recalled,
            clock=clock,
        )
        self._owns_llm = llm is ...
        self.llm: LLMClient | None = (
            llm_from_config(self.config) if llm is ... else llm  # type: ignore[assignment]
        )
        self._clock = clock
        self.extractor = Extractor(self, self.llm, clock=clock) if self.llm is not None else None
        self._backlog = False
        self._self_id: int | None = None
        self._profile: str | None = None
        self._closed = False
        self._auto_consolidate = auto_consolidate
        self._consolidated_window: datetime | None = None  # window known to be done
        self._consolidate_queued = False
        self._self_names: tuple[str, ...] | None = None
        self._self_names_at = 0.0
        self._wake = WakePhrases(cfg.wake_phrases)
        self._recalls: OrderedDict[str, tuple[float, tuple[int, ...]]] = OrderedDict()
        self._recalls_lock = threading.Lock()
        if self_repair:
            self._startup_self_repair()

    # ------------------------------------------------------------------ lifecycle
    def close(self, timeout: float = 5.0) -> None:
        """Drain background writes (bounded) and close the store."""
        if self._closed:
            return
        self._closed = True
        self.writer.close(timeout)
        closer = getattr(self.llm, "close", None)
        if self._owns_llm and callable(closer):
            closer()
        self.store.close()

    def __enter__(self) -> HearthEngine:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait for queued background writes."""
        return self.writer.flush(timeout)

    def now(self) -> datetime:
        """The engine's clock (timezone-aware; injectable for tests)."""
        return self._clock() if self._clock is not None else datetime.now(UTC)

    # ------------------------------------------------------------------ entities
    #: How long ``self_names`` is cached: another process (``hearth names --remove``, a repair)
    #: may change the aliases under a running engine.
    _SELF_NAMES_TTL_S = 10.0

    def self_names(self) -> tuple[str, ...]:
        """Names the user goes by (v0.3.1, D-055): ``owner_names`` from the config, the aliases
        on the ``user`` entity (learned from facts like "The user's name is Ishaan"). Cached."""
        now = time.monotonic()
        if self._self_names is None or now - self._self_names_at > self._SELF_NAMES_TTL_S:
            names: list[str] = []
            ents = self.store.get_entities([self.self_entity_id()])
            for name in [*self.config.owner_names, *(ents[0].aliases if ents else [])]:
                clean = " ".join(name.split())
                if clean and _norm_name(clean) not in {_norm_name(n) for n in names}:
                    names.append(clean)
            self._self_names = tuple(names)
            self._self_names_at = now
        return self._self_names

    def is_self_name(self, name: str) -> bool:
        """True for "user", "the user", "me", ... and for any of the user's own names."""
        key = _norm_name(name)
        return bool(key) and (
            key in SELF_WORDS or key in {_norm_name(n) for n in self.self_names()}
        )

    def _names_taught(self, facts: Iterable[tuple[int, str]]) -> dict[str, list[int]]:
        """Names the user goes by, from (fact id, text) pairs about the user, with their ids;
        minus the ones the owner removed (``hearth names --remove``) for those facts."""
        ignored = {
            _norm_name(k): set(v) for k, v in self.store.self_name_sources()["ignored"].items()
        }
        out: dict[str, list[int]] = {}
        for fid, text in facts:
            name = self_name_in(text)
            if name is None or fid in ignored.get(_norm_name(name), set()):
                continue
            label = next((k for k in out if _norm_name(k) == _norm_name(name)), name)
            out.setdefault(label, []).append(fid)
        return out

    def pending_self_names(self) -> dict[str, list[int]]:
        """Names that current facts about the user teach and that aren't known yet: what the
        next open (or ``hearth repair``) would learn. Read-only.

        Also "The user's name is X." filed under an entity named X, which is how v0.3.0 stored
        it on the live install (review round 2): only that shape, and only when the entity
        carries that same name."""
        uid = self.self_entity_id()
        pairs = [
            (int(f.id), f.text)
            for f in self.store.facts_about(uid, current_only=True)
            if f.id is not None
        ]
        ents = {e.id: e for e in self.store.all_entities() if e.id != uid}
        for f in self.store.all_facts(current_only=True):
            ent = ents.get(f.subject_id)
            name = stated_self_name(f.text) if ent is not None and f.id is not None else None
            if (
                name
                and ent
                and _norm_name(name) in {_norm_name(n) for n in (ent.name, *ent.aliases)}
            ):
                pairs.append((int(f.id or 0), f.text))
        found = self._names_taught(pairs)
        return {n: ids for n, ids in found.items() if not self.is_self_name(n)}

    def learn_self_names(self, facts: Iterable[tuple[int, str]]) -> list[str]:
        """Store names the user goes by, stated in facts about the user ((id, text) pairs), as
        aliases of the ``user`` entity, remembering which fact taught each. Returns the new ones
        (if any, entities named after the user may be folded in by :meth:`repair_self_entity`)."""
        found = self._names_taught(facts)
        if not found:
            return []
        new = self.store.learn_self_names(self.self_entity_id(), found)
        if new:
            self._self_names = None
            log.info("hearth: learned %d new name(s) for the user", len(new))
        return new

    def remove_self_name(self, name: str) -> bool:
        """Take a learned name away from the user (``hearth names --remove``). Facts already
        filed under the user stay there. Names from ``owner_names`` live in the config."""
        removed = self.store.remove_self_name(self.self_entity_id(), name)
        self._self_names = None
        return removed

    def self_name_report(self) -> list[dict[str, Any]]:
        """Every name of the user and where it came from: ``config``, ``fact`` (with the ids
        that taught it), ``alias`` (an entity folded in), or ``pending`` (the next open learns
        it). For ``hearth names``."""
        sources = self.store.self_name_sources()["names"]
        ents = self.store.get_entities([self.self_entity_id()])
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for name in self.config.owner_names:
            if _norm_name(name) not in seen:
                seen.add(_norm_name(name))
                out.append({"name": name, "source": "config", "facts": []})
        for name in ents[0].aliases if ents else []:
            key = _norm_name(name)
            if key in seen:
                continue
            seen.add(key)
            taught: list[int] = next((v for k, v in sources.items() if _norm_name(k) == key), [])
            out.append(
                {"name": name, "source": "fact" if taught else "alias", "facts": list(taught)}
            )
        for name, ids in self.pending_self_names().items():
            if _norm_name(name) not in seen:
                out.append({"name": name, "source": "pending", "facts": ids})
        return out

    def note_self_facts(self, facts: Iterable[tuple[int, str]]) -> None:
        """After facts about the user were written: learn any name they state, and if one is
        new, fold entities with that name into the user when that is clearly safe (writer
        thread or caller's thread)."""
        if self.learn_self_names(facts):
            try:
                self.repair_self_entity()
            except Exception:
                log.warning("hearth: self-entity repair failed; nothing was changed", exc_info=True)

    def repair_self_entity(
        self, *, dry_run: bool = False, fold: Iterable[int] = ()
    ) -> SelfRepairReport:
        """Fold entities that are really the user ("Ishaan", "me", "the user") into the ``user``
        entity, and merge their facts that only restate a fact already about the user (v0.3.1,
        D-055). First learns the names current facts teach (a dry run only plans with them).
        Folds on its own only what is clearly the user (:func:`plan_self_repair`); the rest is
        held and logged, unless its id is in ``fold``. Backs the database up first
        (``memory.db.bak-repair-<ts>``), only when there is something to change; one
        transaction; a second run finds nothing to do."""
        pending = self.pending_self_names()
        if dry_run:
            report = plan_self_repair(self, extra_names=list(pending), fold=fold)
            report.learned = pending
            report.dry_run = True
            return report
        if pending:
            sid = self.self_entity_id()
            self.store.learn_self_names(sid, pending)
            self._self_names = None
        report = plan_self_repair(self, fold=fold)
        report.learned = pending
        self._log_held(report.held)
        if not report.changed:
            return report
        report.backup = str(self.store.backup("repair"))
        done = self.store.repair_self_entity(
            self.self_entity_id(),
            report.entities,
            report.merges,
            "self-entity repair: same person",
        )
        report.entities, report.facts_moved, report.merges = (
            done["entities"],
            done["facts_moved"],
            done["merges"],
        )
        report.folds = [f for f in report.folds if f["id"] in set(report.entities)]
        self._self_names = None
        if report.entities:
            log.info(
                "hearth: folded %d entities into the user (%d facts moved, %d duplicates merged); "
                "backup at %s",
                len(report.entities),
                report.facts_moved,
                len(report.merges),
                report.backup,
            )
            self.rebuild_profile()
        return report

    #: meta key: a hash of the entities the repair left alone, so the WARNING is logged once
    #: per change, not on every start (review round 2, R2-3)
    _HELD_META = "self_repair_held"

    def _log_held(self, held: list[dict[str, Any]]) -> None:
        """WARNING for each held entity when the held set changed since last time, INFO when
        it didn't. Writes the new hash (only on a change)."""
        key = hashlib.sha256(
            json.dumps(sorted((h["id"], h["reason"]) for h in held)).encode()
        ).hexdigest()
        changed = (self.store.get_meta(self._HELD_META) or "") != (key if held else "")
        for h in held:
            (log.warning if changed else log.info)(
                "hearth: entity %d (%s): %s; left alone. Run `hearth repair --dry-run` to review it",
                h["id"],
                h["name"],
                h["reason"],
            )
        if changed:
            self.store.set_meta(self._HELD_META, key if held else "")

    def _startup_self_repair(self) -> None:
        """On open: learn names from facts stored before v0.3.1, then repair what is clearly
        safe. A failure is logged and changes nothing; memory keeps working."""
        try:
            self.repair_self_entity()
        except Exception:
            log.warning(
                "hearth: could not check for duplicate user entities; nothing was changed",
                exc_info=True,
            )

    def resolve_entity(self, name: str) -> Entity | None:
        """Find an existing entity by exact name or alias (case-insensitive). Never creates one.
        Any name for the user (``SELF_WORDS``, the user's own names) is the ``user`` entity."""
        key = _norm_name(name)
        if not key:
            return None
        if self.is_self_name(key):
            key = SELF_ENTITY
        for ent in self.store.find_entities(key, limit=20):
            if key in {_norm_name(n) for n in (ent.name, *ent.aliases)}:
                return ent
        return None

    def self_entity_id(self) -> int:
        """Id of the seeded ``user`` entity (cached)."""
        if self._self_id is None:
            self._self_id = self.store.upsert_entity(SELF_ENTITY, "self")
        return self._self_id

    def resolve_subject(self, subject: str, subject_type: str | None) -> int | None:
        """The id of an existing entity for this subject, or None. Never creates one."""
        name = " ".join(subject.split()) or SELF_ENTITY
        if self.is_self_name(name):
            return self.self_entity_id()
        existing = self.resolve_entity(name)
        if (
            existing is not None
            and existing.id is not None
            and (subject_type is None or existing.type == subject_type)
        ):
            return existing.id
        return None

    def subject_id_for(self, subject: str, subject_type: str | None) -> tuple[int, str]:
        """Resolve a subject name to an entity id, creating the entity if it's new."""
        name = " ".join(subject.split()) or SELF_ENTITY
        if self.is_self_name(name):
            return self.self_entity_id(), SELF_ENTITY
        if subject_type is not None and subject_type not in ENTITY_TYPES:
            raise HearthError(f"unknown subject type {subject_type!r}; use one of {ENTITY_TYPES}")
        existing = self.resolve_entity(name)
        if (
            existing is not None
            and existing.id is not None
            and (subject_type is None or existing.type == subject_type)
        ):
            return existing.id, existing.name
        return self.store.upsert_entity(name, subject_type or "thing"), name

    # ------------------------------------------------------------------ write (direct)
    def remember(
        self,
        text: str,
        subject: str = SELF_ENTITY,
        kind: FactKind = "attribute",
        *,
        subject_type: str | None = None,
        valid_from: str | None = None,
        confidence: float = 1.0,
        decide: bool | None = None,
    ) -> RememberResult:
        """Store one fact directly. Exact duplicates are not re-added.

        With an LLM configured (and ``decide`` not False) the fact goes through the decision
        step (ADD / UPDATE / DELETE / NONE) against similar existing facts, as HANDOFF §11.2
        asks of ``memory_remember``. Without one it's a plain ADD.
        """
        clean = " ".join(text.split())
        if not clean:
            raise HearthError("cannot remember an empty fact")
        if kind not in FACT_KINDS:
            raise HearthError(f"unknown fact kind {kind!r}; use one of {FACT_KINDS}")
        self.maybe_consolidate()
        if self.extractor is not None and decide is not False:
            return self._remember_with_decision(clean, subject, kind, subject_type, valid_from)
        subject_id, subject_name = self.subject_id_for(subject, subject_type)
        if subject_id == self.self_entity_id():
            clean = to_user_subject(clean, self.self_names())
        dup = self.store.find_fact(clean, subject_id)
        if dup is not None:
            return RememberResult(self.store.get_facts([dup])[0], "exists", subject_name)
        fact = Fact(
            id=None,
            text=clean,
            subject_id=subject_id,
            kind=kind,
            confidence=confidence,
            valid_from=valid_from,
        )
        emb = self.embedder.embed_passages([clean])[0]
        self.store.add_fact(fact, emb)
        log.debug("remembered fact %s", fact.id)
        if subject_id == self.self_entity_id():
            if kind in _PROFILE_KINDS:
                self.rebuild_profile()
            self.note_self_facts([(int(fact.id or 0), clean)])
        return RememberResult(fact, "added", subject_name)

    def _remember_with_decision(
        self,
        text: str,
        subject: str,
        kind: FactKind,
        subject_type: str | None,
        valid_from: str | None,
    ) -> RememberResult:
        assert self.extractor is not None
        cand = ExtractedFact(
            text=text,
            subject=subject,
            subject_type=subject_type or "thing",
            kind=kind,
            valid_from=valid_from,
        )
        if subject_type is not None and subject_type not in ENTITY_TYPES:
            raise HearthError(f"unknown subject type {subject_type!r}; use one of {ENTITY_TYPES}")
        out = self.extractor.commit_candidates([cand])  # creates the subject only if it writes
        sid = self.resolve_subject(subject, subject_type)
        ents = self.store.get_entities([sid]) if sid is not None else []
        sname = ents[0].name if ents else " ".join(subject.split())
        if out.added:
            return RememberResult(self.store.get_facts(out.added)[0], "added", sname)
        if out.updated:
            return RememberResult(self.store.get_facts([out.updated[0][1]])[0], "updated", sname)
        if out.retracted:
            return RememberResult(self.store.get_facts(out.retracted)[0], "retracted", sname)
        existing = self.store.find_fact(text, sid) if sid is not None else None
        fact = (
            self.store.get_facts([existing])[0] if existing is not None else Fact(None, text, sid)
        )
        return RememberResult(fact, "exists", sname)

    # ------------------------------------------------------------------ write (conversation)
    def observe_turn(self, user_text: str, assistant_text: str, session_id: str = "") -> int:
        """Log a finished exchange and queue extraction. Returns the user episode id.

        Never blocks on extraction: one short insert transaction, then a queue put (§10.1).
        """
        # Recalled memory a host pasted into the turn is not what anyone said (v0.3.1, D-055).
        uid, _ = self.store.add_turn(
            session_id, strip_injected_memory(user_text), strip_injected_memory(assistant_text)
        )
        self.maybe_consolidate()
        extractor = self.extractor
        if extractor is not None:
            self.writer.submit(functools.partial(self._extract_job, uid))
            if self._backlog and extractor.limiter.has_room():
                # turns deferred by the hourly cap: sweep them up now that there's room (D-034)
                self._backlog = False
                self.writer.submit(self.extract_pending)
        return uid

    def extract_pending(self, limit: int = 200) -> int:
        """Queue extraction for user episodes still pending (e.g. after a restart). Returns count."""
        if self.extractor is None:
            return 0
        queued = 0
        for ep in self.store.pending_episodes(limit=limit):
            if ep.role == "user" and ep.id is not None:
                queued += self.writer.submit(functools.partial(self._extract_job, ep.id))
        return queued

    def _extract_job(self, episode_id: int) -> None:
        """Writer job. Reads the *current* extractor at run time, so ``set_llm`` (e.g. the Hermes
        self-test falling back, D-035) also applies to turns queued before it."""
        extractor = self.extractor
        if extractor is None:
            return  # no LLM right now: the episode stays pending
        t0 = time.perf_counter()
        out = extractor.process(episode_id)
        if out.status == "deferred":
            self._backlog = True
        written = len(out.added) + len(out.updated) + len(out.retracted)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        try:  # already on the writer thread
            self.store.add_metric("extract", ms, written, out.status, format_ts(self.now()))
        except Exception:
            log.debug("could not record an extraction metric", exc_info=True)

    def set_llm(self, llm: LLMClient | None) -> None:
        """Swap the extraction LLM (or disable extraction with None). The engine owns it now."""
        old, old_owned = self.llm, self._owns_llm
        self.llm = llm
        self._owns_llm = True
        self.extractor = Extractor(self, llm, clock=self._clock) if llm is not None else None
        closer = getattr(old, "close", None)
        if old_owned and old is not llm and callable(closer):
            closer()

    def process_episode(self, episode_id: int) -> ExtractionOutcome:
        """Run extraction for one episode synchronously (tests, CLI, debugging)."""
        if self.extractor is None:
            raise HearthError("no LLM configured; set llm_base_url and llm_model")
        return self.extractor.process(episode_id)

    # ------------------------------------------------------------------ core profile (§10.4)
    def rebuild_profile(self, max_tokens: int = 300) -> str:
        """Recompute the core profile and store it if its text changed. Returns the text."""
        text = self.profile_text(max_tokens)
        if text != (self.store.get_profile() or ""):
            self.store.set_profile(text)
        self._profile = text
        return text

    def profile_text(self, max_tokens: int = 300) -> str:
        """Deterministic profile of current user facts: instructions, then preferences, then
        attributes, each by recall count. No LLM call (v0.2). Writes nothing."""
        facts = [
            f
            for f in self.store.facts_about(self.self_entity_id(), current_only=True)
            if f.kind in _PROFILE_KINDS
        ]
        order = {"instruction": 0, "preference": 1, "attribute": 2}
        facts.sort(key=lambda f: (order[f.kind], -f.recall_count, f.id or 0))
        lines: list[str] = []
        used = 0
        for f in facts:
            line = f"- {f.text}"
            cost = len(line) // 4 + 1
            if used + cost > max_tokens:
                break
            lines.append(line)
            used += cost
        return (PROFILE_HEADER + "\n" + "\n".join(lines)) if lines else ""

    def system_prompt_block(self) -> str:
        """The core profile, for the system prompt. Cached; refreshed by ``rebuild_profile``."""
        if self._profile is None:
            self._profile = self.store.get_profile() or ""
        return self._profile

    # ------------------------------------------------------------------ read
    def recall(
        self, query: str, *, top_k: int | None = None, max_tokens: int | None = None
    ) -> RecallResult:
        """Prefetch-style recall: ranked facts plus a prompt block, with per-step timings."""
        self.maybe_consolidate()
        res = self.retriever.recall(query, top_k=top_k, max_tokens=max_tokens)
        self._queue_recall_metric(res)
        self._remember_recall(query, [sf.fact.id for sf in res.facts if sf.fact.id is not None])
        return res

    def _recall_key(self, text: str) -> str:
        return _norm_name(self._wake.normalize(strip_injected_memory(text)))

    def _remember_recall(self, query: str, ids: list[int]) -> None:
        """Keep which facts a query recalled, in memory, so extraction of the same turn can
        compare against them (v0.3.1). Never a database write."""
        if not ids:
            return
        key = self._recall_key(query)
        with self._recalls_lock:
            self._recalls[key] = (time.monotonic(), tuple(ids))
            self._recalls.move_to_end(key)
            while len(self._recalls) > _RECENT_RECALLS:
                self._recalls.popitem(last=False)

    def recalled_for(self, text: str) -> list[int]:
        """Fact ids recalled for this utterance in the last few minutes (empty if none)."""
        key = self._recall_key(text)
        with self._recalls_lock:
            hit = self._recalls.get(key)
        if hit is None or time.monotonic() - hit[0] > _RECENT_RECALL_TTL_S:
            return []
        return list(hit[1])

    def search(self, query: str, limit: int = 8) -> list[ScoredFact]:
        """Ranked current facts for tool calls (no token budget; one-word queries allowed)."""
        self.maybe_consolidate()
        return self.retriever.search(query, limit=limit)

    def warm(self, query: str) -> None:
        """Pre-compute a query embedding (cheap no-op if cached)."""
        self.retriever.warm(query)

    def about(self, entity: str) -> AboutResult | None:
        ent = self.resolve_entity(entity)
        if ent is None or ent.id is None:
            return None
        return AboutResult(
            entity=ent,
            facts=self.store.facts_about(ent.id, current_only=True),
            relations=self.store.neighbors(ent.id, depth=1, current_only=True),
        )

    def timeline(self, entity: str) -> list[Fact]:
        ent = self.resolve_entity(entity)
        if ent is None or ent.id is None:
            return []
        return self.store.timeline(ent.id)

    def get_facts(self, ids: Sequence[int]) -> list[Fact]:
        return self.store.get_facts(ids)

    # ------------------------------------------------------------------ forget
    def forget_candidates(self, query: str, limit: int = 3) -> list[Fact]:
        """Preview what "forget <query>" refers to: up to ``limit`` matching current facts.

        Never deletes anything. The caller reads these back to the user and then calls
        :meth:`forget` with the confirmed ids (decisions D-012, D-020).
        """
        return [sf.fact for sf in self.search(query, limit=limit)]

    def forget(self, fact_ids: Sequence[int], *, reason: str = "user request") -> ForgetResult:
        """Hard-delete exactly ``fact_ids`` (HANDOFF §10.5), and redact every logged turn that
        carries them (D-056). Returns the facts that were deleted; ``.report`` counts the turns.

        There is deliberately no query-based delete: matching is fuzzy, and a hard delete must
        only ever act on ids the user has confirmed.
        """
        if isinstance(fact_ids, str | bytes):
            raise HearthError("forget takes fact ids; use forget_candidates(query) to find them")
        targets = self.store.get_facts([int(i) for i in fact_ids])
        ids = [f.id for f in targets if f.id is not None]
        result = ForgetResult(targets)
        if ids:
            result.report = self.store.forget(ids, reason, self.self_names())
            self._self_names = None  # a name taught only by a forgotten fact is gone
            self.rebuild_profile()
            self.store.checkpoint()  # the old profile text was in the file until now
            if self.config.obsidian_vault is not None:
                # the vault is a copy: re-export so the forgotten text leaves it too (D-051)
                from .obsidian import export_if_configured

                self.writer.submit(lambda: export_if_configured(self))
        return result

    # ------------------------------------------------------------------ consolidation
    def consolidate(
        self, *, dry_run: bool = False, trigger: str = "manual"
    ) -> _consolidate.ConsolidationReport:
        """Run consolidation now, on the calling thread (CLI, tests). See :mod:`.consolidate`."""
        report = _consolidate.consolidate(self, trigger=trigger, dry_run=dry_run)
        if not dry_run:
            self._consolidated_window = self._window()
        return report

    def maybe_consolidate(self) -> None:
        """Queue the nightly run if this consolidation day hasn't had one. Never blocks and never
        writes here: one clock read and a comparison, plus at most one queue put a day."""
        if not self._auto_consolidate or self._closed or self._consolidate_queued:
            return
        if self._consolidated_window == self._window():
            return
        self._consolidate_queued = True
        if not self.writer.submit(self._consolidate_job):
            self._consolidate_queued = False

    def _window(self) -> datetime:
        return _consolidate.window_start(self.now().astimezone(), self.config.consolidate_hour)

    def _consolidate_job(self) -> None:
        window = self._window()
        try:
            last = _consolidate.last_run(self)
            if _consolidate.is_due(last, self.now(), self.config.consolidate_hour):
                _consolidate.consolidate(self, trigger="auto")
        except Exception:
            log.warning(
                "hearth: nightly consolidation failed; memory still works, next try after "
                "%02d:00 tomorrow (or run `hearth consolidate`)",
                self.config.consolidate_hour,
                exc_info=True,
            )
        finally:
            # also after a failure: one try per day, never a retry loop on every recall
            self._consolidated_window = window
            self._consolidate_queued = False

    # ------------------------------------------------------------------ maintenance
    def reindex(self, batch_size: int = 64) -> int:
        """Re-embed every fact with the current embedder. Returns the number of facts."""
        facts = self.store.all_facts()
        vectors: dict[int, Any] = {}
        for i in range(0, len(facts), batch_size):
            chunk = facts[i : i + batch_size]
            embs = self.embedder.embed_passages([f.text for f in chunk])
            for fact, emb in zip(chunk, embs, strict=True):
                if fact.id is not None:
                    vectors[fact.id] = emb
        self.store.reset_embeddings(self.embedder.model_name, self.embedder.dim, vectors)
        self.retriever.cache = type(self.retriever.cache)(self.config.query_cache_size)
        return len(vectors)

    def stats(self) -> dict[str, Any]:
        out = self.store.stats()
        out["query_cache"] = {
            "size": len(self.retriever.cache),
            "hits": self.retriever.cache.hits,
            "misses": self.retriever.cache.misses,
        }
        out["writer_pending"] = self.writer.pending
        status = read_status(self.store)
        if status is not None:
            out["hermes_status"] = status
        last = _consolidate.last_run(self)
        if last is not None:
            out["consolidation"] = last
        return out

    # ------------------------------------------------------------------ internals
    def _queue_recall_metric(self, res: RecallResult) -> None:
        """Timing and count of one prefetch recall, for ``hearth report``. Queued to the writer:
        never a write on the read path."""
        t = res.timings_ms
        if res.facts:
            status = "injected"
        elif "gate" in t:
            status = "gated"  # not about the user: no search ran (D-029)
        elif set(t) == {"total"}:
            status = "short"  # under 2 words
        else:
            status = "empty"  # searched, nothing relevant
        store, ms, n, ts = self.store, t.get("total"), len(res.facts), format_ts(self.now())

        def job() -> None:
            try:
                store.add_metric("recall", ms, n, status, ts)
            except Exception:  # bookkeeping must never be noisy or break anything
                log.debug("could not record a recall metric", exc_info=True)

        self.writer.submit(job)

    def _queue_mark_recalled(self, ids: list[int]) -> None:
        store = self.store
        self.writer.submit(lambda: store.mark_recalled(ids))
