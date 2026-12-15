"""Nightly consolidation (v0.3, HANDOFF §10.4 step 5, D-049).

One pass, in this order:

1. **Expire**: temporary facts whose ``expires_at`` has passed are closed for good
   (``valid_to = expires_at``, an ``expire`` audit row). Recall already hides them the moment they
   expire; this makes it permanent and moves them into history.
2. **Dedupe**: current facts about the same subject whose embeddings are closer than
   ``dedupe_threshold`` are merged, the older superseded by the newer. Two guards keep
   near-identical *contradictions* apart (bge-small puts "parked on level 3" and "level 5" at
   0.93): the older fact may not carry a name or number the newer one lacks, both must name the
   same people or pets ("brother" vs "sister"), and they must agree on negation. A durable fact is never merged into a temporary one, which would make it
   expire.
3. **Episode retention**: finished episodes older than ``episode_retention_days`` are replaced
   by a one-line summary of the facts they produced, or deleted when they produced none.
   Pending episodes are never touched; redacted (``[forgotten]``) ones stay redacted.
4. **Core profile** rebuilt (written only if its text changed).

Running it twice changes nothing the second time. It runs on the engine's writer thread
(:meth:`HearthEngine.maybe_consolidate`) or on demand (``hearth consolidate``).
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from .models import Fact, format_ts, parse_ts

if TYPE_CHECKING:
    from .engine import HearthEngine

log = logging.getLogger(__name__)

CONSOLIDATION_META_KEY = "consolidation"
FORGOTTEN = "[forgotten]"
SUMMARY_PREFIX = "[summary] "
SUMMARY_MAX_CHARS = 300

#: Names and numbers: what tells "brother lives in Boulder" from "... in Denver".
_NUMBER = re.compile(r"\d+(?:[.:,]\d+)*")
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_NEGATION = re.compile(r"\b(?:not|never|no|no longer|nobody|none|nothing)\b|n't\b", re.I)
#: People and pets: "brother lives in Denver" vs "sister lives in Denver" share every name.
ROLE_WORDS = frozenset(
    """
    mom mum mother dad father parent parents brother sister sibling son daughter kid kids child
    children baby wife husband partner spouse girlfriend boyfriend fiance fiancee grandma
    grandpa grandmother grandfather aunt uncle cousin niece nephew friend roommate neighbor
    neighbour boss coworker colleague manager doctor dentist therapist teacher dog cat puppy
    kitten pet horse bird fish
    """.split()
)
#: Capitalized words that aren't names: the subject word and sentence starters.
_NOT_NAMES = frozenset({"user", "user's", "i", "the", "a", "an", "he", "she", "they", "their"})


@dataclass(slots=True)
class ConsolidationReport:
    """What one run did (or, with ``dry_run``, would do). Ids only, never fact text."""

    started_at: str
    trigger: str = "manual"
    dry_run: bool = False
    expired: int = 0
    merged: int = 0
    merges: list[tuple[int, int]] = field(default_factory=list)  # (old id, kept id)
    blocked_merges: int = 0  # above the threshold but stopped by a guard
    episodes_summarized: int = 0
    episodes_deleted: int = 0
    profile_changed: bool = False
    exported: int | None = None  # Obsidian notes written, None = not configured
    duration_ms: float = 0.0

    @property
    def changed(self) -> bool:
        return bool(
            self.expired
            or self.merged
            or self.episodes_summarized
            or self.episodes_deleted
            or self.profile_changed
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["merges"] = [list(pair) for pair in self.merges]
        return out


# ---------------------------------------------------------------------------- dedupe guards
def key_tokens(text: str) -> set[str]:
    """Numbers and capitalized words (names, places) in a fact, lowercased."""
    tokens = {m.group(0).replace(",", "") for m in _NUMBER.finditer(text)}
    for i, m in enumerate(_WORD.finditer(text)):
        word = m.group(0)
        if i == 0 or not word[0].isupper() or word.lower() in _NOT_NAMES:
            continue
        tokens.add(word.lower().removesuffix("'s"))
    return tokens


def role_words(text: str) -> set[str]:
    words = (m.group(0).lower().removesuffix("'s") for m in _WORD.finditer(text))
    return {w for w in words if w in ROLE_WORDS}


def is_negated(text: str) -> bool:
    return _NEGATION.search(text) is not None


def merge_blocker(older: Fact, newer: Fact) -> str | None:
    """Why ``older`` must not be merged into ``newer`` despite being similar, or None."""
    if older.durability == "durable" and newer.durability == "temporary":
        return "durable into temporary"
    if is_negated(older.text) != is_negated(newer.text):
        return "negation differs"
    if not key_tokens(older.text) <= key_tokens(newer.text):
        return "names or numbers differ"
    if role_words(older.text) != role_words(newer.text):
        return "people or pets differ"
    return None


def _unit(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out: np.ndarray = vecs / norms
    return out


def plan_merges(
    facts: list[Fact], vectors: dict[int, Any], threshold: float
) -> tuple[list[tuple[int, int]], int]:
    """(old id, kept id) pairs for one subject's current facts, plus how many were blocked.

    Newest first: each older fact merges into the most similar *kept* newer fact above the
    threshold that no guard blocks. A fact that was merged away is never a merge target, so
    chains collapse onto the newest fact.
    """
    ordered = sorted(
        (f for f in facts if f.id is not None and f.id in vectors),
        key=lambda f: (f.created_at, f.id or 0),
        reverse=True,
    )
    if len(ordered) < 2:
        return [], 0
    mat = _unit(np.asarray([vectors[f.id or 0] for f in ordered], dtype=np.float32))
    sims = mat @ mat.T
    kept: list[int] = []  # indices into ordered
    merges: list[tuple[int, int]] = []
    blocked = 0
    for i, fact in enumerate(ordered):
        best: int | None = None
        best_sim = threshold
        saw_blocked = False
        for j in kept:
            sim = float(sims[i, j])
            if sim <= best_sim:
                continue
            if merge_blocker(fact, ordered[j]) is not None:
                saw_blocked = True
                continue
            best, best_sim = j, sim
        if best is None:
            kept.append(i)
            blocked += saw_blocked
        else:
            merges.append((fact.id or 0, ordered[best].id or 0))
    return merges, blocked


# ---------------------------------------------------------------------------- episodes
def summarize_episode(text: str, produced: list[str]) -> str:
    if text == FORGOTTEN:
        return FORGOTTEN
    body = "; ".join(dict.fromkeys(" ".join(t.split()) for t in produced))
    out = SUMMARY_PREFIX + body
    if len(out) > SUMMARY_MAX_CHARS:
        out = out[: SUMMARY_MAX_CHARS - 1].rstrip() + "…"
    return out


# ---------------------------------------------------------------------------- the run
def consolidate(
    engine: HearthEngine,
    *,
    trigger: str = "manual",
    dry_run: bool = False,
    now: datetime | None = None,
) -> ConsolidationReport:
    """Run one consolidation pass. With ``dry_run`` nothing is written, not even the meta
    record. Safe to run again: a second pass finds nothing to do."""
    cfg = engine.config
    store = engine.store
    when = now or engine.now()
    when_s = format_ts(when)
    report = ConsolidationReport(started_at=when_s, trigger=trigger, dry_run=dry_run)
    t0 = time.perf_counter()

    # 1. expire
    due = store.due_expirations(when_s)
    due_ids = {f.id for f in due if f.id is not None}
    if dry_run:
        report.expired = len(due_ids)
    elif due_ids:
        report.expired = len(store.expire_facts(sorted(due_ids), now=when_s))

    # 2. dedupe
    by_subject: dict[int | None, list[Fact]] = {}
    for f in store.all_facts(current_only=True):
        if f.id is not None and f.id not in due_ids:
            by_subject.setdefault(f.subject_id, []).append(f)
    groups = [g for g in by_subject.values() if len(g) > 1]
    if groups:
        vectors = store.get_embeddings([f.id for g in groups for f in g if f.id is not None])
        for group in groups:
            merges, blocked = plan_merges(group, vectors, cfg.dedupe_threshold)
            report.blocked_merges += blocked
            for old_id, into_id in merges:
                if dry_run or store.merge_fact(old_id, into_id, "consolidation: near-duplicate"):
                    report.merges.append((old_id, into_id))
        report.merged = len(report.merges)

    # 3. episode retention
    cutoff = format_ts(when - timedelta(days=cfg.episode_retention_days))
    summaries: dict[int, str] = {}
    deletions: list[int] = []
    for ep, produced in store.retention_candidates(cutoff):
        if ep.id is None:
            continue
        if produced:
            summaries[ep.id] = summarize_episode(ep.text, produced)
        else:
            deletions.append(ep.id)
    if dry_run:
        report.episodes_summarized, report.episodes_deleted = len(summaries), len(deletions)
    else:
        report.episodes_summarized = store.summarize_episodes(summaries)
        report.episodes_deleted = store.delete_episodes(deletions)

    # 4. core profile
    if dry_run:
        report.profile_changed = engine.profile_text() != (store.get_profile() or "")
    else:
        before = store.get_profile() or ""
        report.profile_changed = engine.rebuild_profile() != before

    report.duration_ms = round((time.perf_counter() - t0) * 1000, 1)
    if not dry_run:
        record_run(engine, report)
    log.info(
        "consolidation (%s%s): expired %d, merged %d (%d blocked by guards), episodes "
        "summarized %d / deleted %d, profile %s, %.0f ms",
        trigger,
        ", dry run" if dry_run else "",
        report.expired,
        report.merged,
        report.blocked_merges,
        report.episodes_summarized,
        report.episodes_deleted,
        "changed" if report.profile_changed else "unchanged",
        report.duration_ms,
    )
    return report


def record_run(engine: HearthEngine, report: ConsolidationReport) -> None:
    data = report.to_dict()
    data.pop("merges")  # ids are in the audit table; keep the record small
    data["last_run"] = data.pop("started_at")
    engine.store.set_meta(CONSOLIDATION_META_KEY, json.dumps(data, sort_keys=True))


def last_run(engine: HearthEngine) -> dict[str, Any] | None:
    raw = engine.store.get_meta(CONSOLIDATION_META_KEY)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------- scheduling
def window_start(now_local: datetime, hour: int) -> datetime:
    """Start of the consolidation day containing ``now_local``: today at ``hour``, or
    yesterday at ``hour`` if it's earlier than that."""
    start = now_local.replace(hour=hour, minute=0, second=0, microsecond=0)
    return start if now_local >= start else start - timedelta(days=1)


def is_due(last: dict[str, Any] | None, now: datetime, hour: int) -> bool:
    """True if no run has happened since the latest ``hour``:00 local time. ``now`` must be
    timezone-aware; it's converted to the machine's local time."""
    start = window_start(now.astimezone(), hour)
    if not last:
        return True
    when = parse_ts(str(last.get("last_run", "")))
    return when is None or when < start
