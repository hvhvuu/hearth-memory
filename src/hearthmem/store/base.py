"""The storage interface. The engine talks only to ``MemoryStore``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import numpy.typing as npt

from ..models import Entity, Episode, Fact, ForgetReport, Relation

Vector = npt.NDArray[np.float32]


class MemoryStore(ABC):
    """Abstract memory store (HANDOFF §7).

    Methods marked *extension* are additions to the spec's interface that v0.1 needed;
    they are listed in docs/decisions.md.
    """

    #: ``"sqlite-vec"`` or ``"numpy"``; reported by ``hearth doctor``.
    vector_backend: str

    # lifecycle
    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # episodes
    @abstractmethod
    def add_episode(self, ep: Episode) -> int: ...
    @abstractmethod
    def add_turn(
        self, session_id: str, user_text: str, assistant_text: str, ts: str | None = None
    ) -> tuple[int, int]:
        """*Extension.* Both turns of one exchange in one transaction: (user_id, user_id + 1)."""

    @abstractmethod
    def get_episodes(self, ids: Sequence[int]) -> list[Episode]:
        """*Extension.* Episodes by id, in the order of ``ids``."""

    @abstractmethod
    def pending_episodes(self, limit: int = 50) -> list[Episode]: ...
    @abstractmethod
    def mark_episode(self, episode_id: int, extracted: int, reason: str | None = None) -> None:
        """Set ``extracted``; ``reason`` records why the gate skipped it (a label, no text)."""

    # entities + graph
    @abstractmethod
    def upsert_entity(self, name: str, type: str = "thing", aliases: Sequence[str] = ()) -> int: ...
    @abstractmethod
    def find_entities(self, text: str, limit: int = 5) -> list[Entity]:
        """Entities whose name or alias appears in ``text`` as a whole word (case-insensitive)."""

    @abstractmethod
    def get_entities(self, ids: Sequence[int]) -> list[Entity]:
        """*Extension.* Entities by id, in no particular order."""

    @abstractmethod
    def upsert_relation(
        self, src_id: int, rel: str, dst_id: int, fact_id: int | None = None
    ) -> int: ...
    @abstractmethod
    def neighbors(
        self, entity_id: int, depth: int = 1, current_only: bool = True
    ) -> list[tuple[Relation, Entity]]: ...

    @abstractmethod
    def all_entities(self) -> list[Entity]:
        """*Extension (v0.3).* Every entity, in id order (exports)."""

    @abstractmethod
    def all_relations(self, current_only: bool = True) -> list[Relation]:
        """*Extension (v0.3).* Every (current) relation, in id order (exports)."""

    @abstractmethod
    def relations_for_facts(self, fact_ids: Sequence[int]) -> list[Relation]:
        """*Extension (v0.3).* Current relations backed by any of these facts."""

    @abstractmethod
    def current_facts_for(self, entity_ids: Sequence[int]) -> list[Fact]:
        """*Extension (v0.3).* Current facts whose subject is any of these entities."""

    # facts
    @abstractmethod
    def add_fact(self, fact: Fact, embedding: Vector) -> int: ...
    @abstractmethod
    def supersede(self, old_id: int, new: Fact, embedding: Vector, reason: str) -> int: ...
    @abstractmethod
    def retract(self, fact_id: int, reason: str) -> None:
        """Soft delete: sets ``valid_to``. The fact stays in ``timeline``."""

    @abstractmethod
    def forget(
        self, fact_ids: Sequence[int], reason: str, own_names: Sequence[str] = ()
    ) -> ForgetReport:
        """Hard delete: row, FTS entry, vector rows, relations, fact text in ``audit``, and the
        text of every logged turn that carries the fact. ``own_names``: what the user is called,
        which never identifies a fact (D-056)."""

    @abstractmethod
    def checkpoint(self) -> None:
        """*Extension (v0.3.2).* Fold pending writes into the main file, so text that was just
        deleted doesn't linger in a log. Best effort."""

    @abstractmethod
    def get_facts(self, ids: Sequence[int]) -> list[Fact]:
        """Facts by id, in the order of ``ids``; unknown ids are skipped."""

    @abstractmethod
    def find_fact(self, text: str, subject_id: int | None, current_only: bool = True) -> int | None:
        """*Extension.* Id of a fact with exactly this text (case-insensitive) and subject."""

    @abstractmethod
    def facts_about(self, entity_id: int, current_only: bool = True) -> list[Fact]: ...
    @abstractmethod
    def timeline(self, entity_id: int) -> list[Fact]:
        """All versions of facts about the entity, oldest first."""

    @abstractmethod
    def all_facts(self, current_only: bool = False) -> list[Fact]:
        """*Extension.* Every fact (used by ``reindex`` and benchmarks)."""

    @abstractmethod
    def get_embeddings(self, ids: Sequence[int]) -> dict[int, Vector]:
        """*Extension.* Stored (unit) vectors by fact id; unknown ids are skipped."""

    @abstractmethod
    def mark_recalled(self, fact_ids: Sequence[int], ts: str | None = None) -> None:
        """*Extension.* Bump ``recall_count`` / ``last_recalled``. Call from the writer, never inline."""

    # local metrics (v0.3): timings and counts only, never text
    @abstractmethod
    def add_metric(
        self, kind: str, ms: float | None, n: int | None, status: str, ts: str | None = None
    ) -> None:
        """*Extension.* Record one timing row. Call from the writer, never inline."""

    @abstractmethod
    def metrics_since(self, since: str) -> list[tuple[str, str, float | None, int | None, str]]:
        """*Extension.* (ts, kind, ms, n, status) rows since ``since``."""

    @abstractmethod
    def prune_metrics(self, before: str, keep_max: int = 50_000) -> int:
        """*Extension.* Drop old rows; returns how many."""

    @abstractmethod
    def field_counts(self) -> dict[str, Any]:
        """*Extension (v0.3).* Counts for ``hearth report``: numbers only, never text."""

    # consolidation (v0.3)
    @abstractmethod
    def due_expirations(self, now: str | None = None) -> list[Fact]:
        """*Extension.* Facts not closed yet whose ``expires_at`` has passed."""

    @abstractmethod
    def expire_facts(
        self, fact_ids: Sequence[int], reason: str = "expired", now: str | None = None
    ) -> list[int]:
        """*Extension.* ``valid_to = expires_at`` plus an ``expire`` audit row; returns ids done."""

    @abstractmethod
    def backup(self, tag: str) -> Path:
        """Consistent copy of the database next to it; returns its path (D-055)."""

    @abstractmethod
    def repair_self_entity(
        self,
        self_id: int,
        entity_ids: Sequence[int],
        merges: Sequence[tuple[int, int]],
        reason: str,
    ) -> dict[str, Any]:
        """Fold entities that are really the user into ``self_id`` (v0.3.1, D-055)."""

    @abstractmethod
    def self_name_sources(self) -> dict[str, Any]:
        """Learned names of the user and the fact ids that taught them (v0.3.1, D-055)."""

    @abstractmethod
    def learn_self_names(self, self_id: int, found: Mapping[str, Sequence[int]]) -> list[str]:
        """Record names taught by facts as aliases of ``self_id``; returns the new aliases."""

    @abstractmethod
    def remove_self_name(self, self_id: int, name: str) -> bool:
        """Drop a name of the user, and keep the facts that taught it from teaching it again."""

    @abstractmethod
    def merge_fact(self, old_id: int, into_id: int, reason: str) -> bool:
        """*Extension.* Supersede ``old_id`` by the existing current fact ``into_id``."""

    @abstractmethod
    def retention_candidates(self, before: str) -> list[tuple[Episode, list[str]]]:
        """*Extension.* Finished, unsummarized episodes older than ``before``, with the texts of
        the facts each produced."""

    @abstractmethod
    def summarize_episodes(self, summaries: Mapping[int, str]) -> int:
        """*Extension.* Replace episode text with a short summary (never pending episodes)."""

    @abstractmethod
    def delete_episodes(self, episode_ids: Sequence[int]) -> int:
        """*Extension.* Delete finished episodes that produced no facts."""

    # search
    @abstractmethod
    def search_text(self, query: str, k: int, current_only: bool = True) -> list[tuple[int, float]]:
        """(fact_id, bm25) best first. bm25 is lower-is-better, as SQLite returns it."""

    @abstractmethod
    def search_vector(
        self, embedding: Vector, k: int, current_only: bool = True
    ) -> list[tuple[int, float]]:
        """(fact_id, L2 distance) best first."""

    # embeddings
    @abstractmethod
    def reset_embeddings(self, model_name: str, dim: int, embeddings: Mapping[int, Vector]) -> None:
        """*Extension.* Replace every stored vector and the recorded model (``hearth reindex``)."""

    # meta (small key/value records, e.g. provider status)
    @abstractmethod
    def get_meta(self, key: str) -> str | None:
        """*Extension.* A value from the ``meta`` table, or None."""

    @abstractmethod
    def set_meta(self, key: str, value: str) -> None:
        """*Extension.* Write one ``meta`` value (one short transaction)."""

    # profile + audit
    @abstractmethod
    def get_profile(self, key: str = "core") -> str | None: ...
    @abstractmethod
    def set_profile(self, text: str, key: str = "core") -> None: ...
    @abstractmethod
    def stats(self) -> dict[str, Any]: ...
