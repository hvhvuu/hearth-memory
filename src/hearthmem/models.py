"""Plain data classes shared by the store, engine and adapters."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, get_args

FactKind = Literal["attribute", "preference", "event", "plan", "relationship", "instruction"]
EntityType = Literal["person", "place", "org", "device", "project", "pet", "thing", "self"]
#: ``durable``: identity, preferences, relationships, long-term facts. ``temporary``: true for a
#: while (where something is right now, short-term plans, passing states); carries ``expires_at``.
Durability = Literal["durable", "temporary"]

FACT_KINDS: tuple[str, ...] = get_args(FactKind)
ENTITY_TYPES: tuple[str, ...] = get_args(EntityType)
DURABILITIES: tuple[str, ...] = get_args(Durability)

#: Name of the seeded entity that represents the primary user.
SELF_ENTITY = "user"

#: What a redacted turn says instead of its text.
FORGOTTEN = "[forgotten]"
#: How consolidation's summary of an old turn starts.
SUMMARY_PREFIX = "[summary] "

_TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_WORD = re.compile(r"\w+", re.UNICODE)


def norm_name(text: str) -> str:
    """Canonical form for name matching: lowercase word tokens joined by single spaces."""
    return " ".join(_WORD.findall(text.lower().replace("_", " ")))


def utc_now() -> str:
    """Current time as an ISO-8601 UTC string (``2026-11-14T22:30:00Z``)."""
    return datetime.now(UTC).strftime(_TS_FORMAT)


def format_ts(dt: datetime) -> str:
    """A datetime as a stored timestamp (UTC, second precision). Naive values are taken as UTC."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime(_TS_FORMAT)


def parse_ts(value: str | None) -> datetime | None:
    """Parse a stored timestamp. Accepts full ISO strings and partial dates (``2023``, ``2023-05``).

    Returns ``None`` when the value is missing or unparseable.
    """
    if not value:
        return None
    text = value.strip()
    candidates = [text.replace("Z", "+00:00")]
    if len(text) == 4 and text.isdigit():
        candidates.append(f"{text}-01-01")
    elif len(text) == 7:
        candidates.append(f"{text}-01")
    for cand in candidates:
        try:
            dt = datetime.fromisoformat(cand)
        except ValueError:
            continue
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return None


@dataclass(slots=True)
class Fact:
    """One atomic, self-contained statement.

    Current iff ``valid_to`` and ``superseded_by`` are None and it hasn't expired: a temporary
    fact stops being current at ``expires_at`` even before consolidation closes it (schema v2).
    """

    id: int | None
    text: str
    subject_id: int | None
    kind: FactKind = "attribute"
    confidence: float = 1.0
    valid_from: str | None = None
    valid_to: str | None = None
    superseded_by: int | None = None
    source_episode: int | None = None
    created_at: str = ""
    last_recalled: str | None = None
    recall_count: int = 0
    durability: Durability = "durable"
    expires_at: str | None = None  # UTC timestamp; set only for temporary facts

    def is_expired(self, now: str | None = None) -> bool:
        """True once ``expires_at`` has passed (``now``: a stored-format timestamp)."""
        return self.expires_at is not None and self.expires_at <= (now or utc_now())

    @property
    def is_current(self) -> bool:
        return self.valid_to is None and self.superseded_by is None and not self.is_expired()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Entity:
    id: int | None
    name: str
    type: str = "thing"
    aliases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Relation:
    id: int | None
    src_id: int
    rel: str
    dst_id: int
    fact_id: int | None = None
    valid_from: str | None = None
    valid_to: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Episode:
    id: int | None
    session_id: str
    role: str
    text: str
    ts: str
    extracted: int = 0  # 0 = pending, 1 = done, 2 = skipped by the gate


@dataclass(slots=True)
class ScoredFact:
    fact: Fact
    score: float
    sources: list[str]  # e.g. ["fts", "vec", "graph"]
    subject_name: str | None
    similarity: float | None = None  # cosine(query, fact); what the relevance gate used

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.fact.id,
            "text": self.fact.text,
            "kind": self.fact.kind,
            "subject": self.subject_name,
            "valid_from": self.fact.valid_from,
            "durability": self.fact.durability,
            "expires_at": self.fact.expires_at,
            "score": round(self.score, 6),
            "similarity": None if self.similarity is None else round(self.similarity, 4),
            "sources": list(self.sources),
        }


@dataclass(slots=True)
class RecallResult:
    facts: list[ScoredFact]
    block: str  # formatted text ready to inject into a prompt ("" = inject nothing)
    timings_ms: dict[str, float]  # embed, fts, vec, fuse, graph, format, total

    @classmethod
    def empty(cls, timings_ms: dict[str, float] | None = None) -> RecallResult:
        return cls(facts=[], block="", timings_ms=timings_ms or {"total": 0.0})


@dataclass(slots=True)
class RememberResult:
    """Outcome of a direct write. ``action``: ``added``; ``exists`` (duplicate, or the decision
    step said NONE); with an LLM also ``updated`` (fact is the new version) or ``retracted``."""

    fact: Fact
    action: Literal["added", "exists", "updated", "retracted"]
    subject_name: str


@dataclass(slots=True)
class ForgetReport:
    """What a forget did besides deleting the facts. Counts and ids, never text (v0.3.2)."""

    facts: int = 0  # facts deleted
    #: other logged turns (the user's and replies) redacted because they repeated a fact
    turns_redacted: int = 0
    #: facts with too few distinctive words to recognize a restatement safely (D-056)
    thin: list[int] = field(default_factory=list)
    #: user turns that share a word with one of those and were left as they are
    turns_left: int = 0


class ForgetResult(list[Fact]):
    """The facts that were deleted, plus a :class:`ForgetReport`."""

    def __init__(self, facts: Iterable[Fact] = (), report: ForgetReport | None = None) -> None:
        super().__init__(facts)
        self.report = report or ForgetReport()


@dataclass(slots=True)
class AboutResult:
    """Everything Hearth currently knows about one entity."""

    entity: Entity
    facts: list[Fact]
    relations: list[tuple[Relation, Entity]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity": self.entity.to_dict(),
            "facts": [f.to_dict() for f in self.facts],
            "relations": [
                {
                    "rel": r.rel,
                    "direction": "out" if r.src_id == self.entity.id else "in",
                    "other": e.to_dict(),
                    "fact_id": r.fact_id,
                }
                for r, e in self.relations
            ],
        }
