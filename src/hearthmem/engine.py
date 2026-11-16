"""HearthEngine: the only thing adapters (CLI, MCP, Hermes, API) talk to."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import datetime
from types import TracebackType
from typing import Any

from .config import Config
from .embed import Embedder, FastEmbedEmbedder
from .errors import HearthError
from .models import (
    ENTITY_TYPES,
    FACT_KINDS,
    SELF_ENTITY,
    AboutResult,
    Entity,
    Fact,
    FactKind,
    RecallResult,
    RememberResult,
    ScoredFact,
)
from .models import norm_name as _norm_name
from .retrieve import Retriever
from .store.base import MemoryStore
from .store.sqlite import SQLiteStore
from .writer import BackgroundWriter, ThreadFactory

log = logging.getLogger(__name__)

#: Words that mean "the primary user" when used as a subject or entity name.
SELF_WORDS = frozenset({"user", "me", "myself", "i", "self", "the user"})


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
    ) -> None:
        self.config = config or Config.load()
        self.embedder: Embedder = embedder or FastEmbedEmbedder(
            self.config.embedding_model,
            dim=self.config.embedding_dim,
            cache_dir=self.config.resolved_model_cache_dir,
            threads=self.config.embed_threads,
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
        self._closed = False

    # ------------------------------------------------------------------ lifecycle
    def close(self, timeout: float = 5.0) -> None:
        """Drain background writes (bounded) and close the store."""
        if self._closed:
            return
        self._closed = True
        self.writer.close(timeout)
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

    # ------------------------------------------------------------------ entities
    def resolve_entity(self, name: str) -> Entity | None:
        """Find an existing entity by exact name or alias (case-insensitive). Never creates one."""
        key = _norm_name(name)
        if not key:
            return None
        if key in SELF_WORDS:
            key = SELF_ENTITY
        for ent in self.store.find_entities(key, limit=20):
            if key in {_norm_name(n) for n in (ent.name, *ent.aliases)}:
                return ent
        return None

    def _subject_id(self, subject: str, subject_type: str | None) -> tuple[int, str]:
        name = " ".join(subject.split()) or SELF_ENTITY
        if _norm_name(name) in SELF_WORDS:
            return self.store.upsert_entity(SELF_ENTITY, "self"), SELF_ENTITY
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
    ) -> RememberResult:
        """Store one fact directly (plain ADD, no LLM). Exact duplicates are not re-added.

        v0.2 adds the LLM decision step (ADD / UPDATE / DELETE / NONE) when an LLM is configured.
        """
        clean = " ".join(text.split())
        if not clean:
            raise HearthError("cannot remember an empty fact")
        if kind not in FACT_KINDS:
            raise HearthError(f"unknown fact kind {kind!r}; use one of {FACT_KINDS}")
        subject_id, subject_name = self._subject_id(subject, subject_type)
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
        log.debug("remembered fact %s: %s", fact.id, clean)
        return RememberResult(fact, "added", subject_name)

    # ------------------------------------------------------------------ read
    def recall(
        self, query: str, *, top_k: int | None = None, max_tokens: int | None = None
    ) -> RecallResult:
        """Prefetch-style recall: ranked facts plus a prompt block, with per-step timings."""
        return self.retriever.recall(query, top_k=top_k, max_tokens=max_tokens)

    def search(self, query: str, limit: int = 8) -> list[ScoredFact]:
        """Ranked current facts for tool calls (no token budget; one-word queries allowed)."""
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
    def forget(
        self,
        query: str | None = None,
        *,
        fact_ids: Sequence[int] | None = None,
        confirm: bool = False,
        reason: str = "user request",
    ) -> list[Fact]:
        """Hard-delete facts (HANDOFF §10.5).

        * ``fact_ids`` given: delete exactly those and return what was deleted.
        * ``query`` with ``confirm=False``: return up to 3 matching current facts to read back.
        * ``query`` with ``confirm=True``: delete those matches and return them.

        Query matches must share a keyword with the query: vector search always returns
        *some* nearest neighbour, and a destructive operation must not act on a loose
        paraphrase match (decisions D-012). Use ``fact_ids`` for anything else.
        """
        if fact_ids is not None:
            targets = self.store.get_facts(list(fact_ids))
        elif query:
            hits = self.search(query, limit=self.config.candidate_k)
            targets = [sf.fact for sf in hits if "fts" in sf.sources][:3]
            if not confirm:
                return targets
        else:
            raise HearthError("forget needs a query or fact_ids")
        ids = [f.id for f in targets if f.id is not None]
        if ids:
            self.store.forget(ids, reason)
            # profile rebuild after forget arrives with the profile in v0.2
        return targets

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
        return out

    # ------------------------------------------------------------------ internals
    def _queue_mark_recalled(self, ids: list[int]) -> None:
        store = self.store
        self.writer.submit(lambda: store.mark_recalled(ids))
