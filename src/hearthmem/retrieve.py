"""Read path (HANDOFF §8): normalize → embed → FTS + vector → RRF → boosts → cut → format.

Nothing here writes to the store. Recall bookkeeping is handed to ``on_recalled``, which the
engine routes to its background writer.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from .config import Config
from .embed import Embedder, Vector
from .extract import FIRST_PERSON
from .models import SELF_ENTITY, Fact, RecallResult, ScoredFact, parse_ts
from .store.base import MemoryStore

log = logging.getLogger(__name__)

RRF_K = 60
BLOCK_HEADER = "Relevant memories about the user (most relevant first):"
_WORD = re.compile(r"\w+", re.UNICODE)
_PERSONAL_WORD = re.compile(r"[\w']+", re.UNICODE)


def rrf_fuse(*ranked_lists: Sequence[int], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion: ``Σ 1 / (k + rank)``, rank starting at 1."""
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, fid in enumerate(ranked, start=1):
            scores[fid] = scores.get(fid, 0.0) + 1.0 / (k + rank)
    return scores


def keyword_scores(fts: Sequence[tuple[int, float]]) -> dict[int, float]:
    """Per-query keyword strength in (0, 1]: BM25 divided by the best BM25 for this query.

    SQLite's ``bm25()`` is lower-is-better (negative). Dividing by the max keeps every keyword
    hit above 0. Min-max would give the weakest hit 0, the same as no keyword hit at all.
    """
    strengths = {fid: max(-s, 0.0) for fid, s in fts}
    best = max(strengths.values(), default=0.0)
    if best <= 0.0:
        return dict.fromkeys(strengths, 1.0)
    return {fid: v / best for fid, v in strengths.items()}


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


class QueryCache:
    """Thread-safe LRU of normalized query text → embedding."""

    def __init__(self, size: int = 256) -> None:
        self.size = size
        self._data: OrderedDict[str, Vector] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Vector | None:
        with self._lock:
            vec = self._data.get(key)
            if vec is None:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return vec

    def put(self, key: str, vec: Vector) -> None:
        if self.size <= 0:
            return
        with self._lock:
            self._data[key] = vec
            self._data.move_to_end(key)
            while len(self._data) > self.size:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


class Retriever:
    def __init__(
        self,
        store: MemoryStore,
        embedder: Embedder,
        config: Config,
        *,
        on_recalled: Callable[[list[int]], None] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.config = config
        self.on_recalled = on_recalled
        self.clock = clock or (lambda: datetime.now(UTC))
        self.cache = QueryCache(config.query_cache_size)
        phrases = sorted(
            (p.strip() for p in config.wake_phrases if p.strip()), key=len, reverse=True
        )
        self._wake_re = (
            re.compile(
                r"^\s*(?:"
                + "|".join(r"\s+".join(map(re.escape, p.split())) for p in phrases)
                + r")\b[\s,.!?:;\-]*",
                re.IGNORECASE,
            )
            if phrases
            else None
        )

    # ------------------------------------------------------------------ step 1
    def normalize(self, query: str) -> str:
        """Strip a leading wake phrase, trim, and collapse whitespace."""
        text = " ".join(query.split())
        if self._wake_re is not None:
            text = self._wake_re.sub("", text, count=1)
        return text.strip()

    # ------------------------------------------------------------------ step 2
    def embed_query(self, text: str) -> Vector:
        key = text.casefold()
        vec = self.cache.get(key)
        if vec is None:
            vec = self.embedder.embed_query(text)
            self.cache.put(key, vec)
        return vec

    def warm(self, query: str) -> None:
        """Embed a query ahead of time (Hermes ``queue_prefetch``)."""
        text = self.normalize(query)
        if text:
            self.embed_query(text)

    # ------------------------------------------------------------------ pipeline
    def recall(
        self, query: str, *, top_k: int | None = None, max_tokens: int | None = None
    ) -> RecallResult:
        """Full prefetch pipeline. Returns an empty result for queries under 2 words, and (with
        ``prefetch_gate = "personal"``) for queries that aren't about the user (D-029)."""
        if self.config.prefetch_gate == "personal":
            t0 = time.perf_counter()
            if not self.is_personal(self.normalize(query)):
                return RecallResult.empty(
                    {
                        "gate": round((time.perf_counter() - t0) * 1000, 3),
                        "total": round((time.perf_counter() - t0) * 1000, 3),
                    }
                )
        return self._run(
            query,
            top_k=top_k or self.config.top_k,
            max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens,
            min_words=2,
            notify=True,
        )

    def is_personal(self, text: str) -> bool:
        """Does the query refer to the user? A first-person word, or a known entity's name or
        alias (not the seeded ``user`` entity). Cheap: a token check and one entity scan."""
        words = _PERSONAL_WORD.findall(text.lower())
        if any(w in FIRST_PERSON for w in words):
            return True
        return any(e.name != SELF_ENTITY for e in self.store.find_entities(text))

    def search(self, query: str, limit: int = 8) -> list[ScoredFact]:
        """Ranked current facts for tool use (``memory_search``): no token budget, 1-word OK."""
        return self._run(query, top_k=limit, max_tokens=None, min_words=1, notify=False).facts

    def _run(
        self,
        query: str,
        *,
        top_k: int,
        max_tokens: int | None,
        min_words: int,
        notify: bool,
    ) -> RecallResult:
        t: dict[str, float] = {}
        t_start = time.perf_counter()

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            t[name] = round((now - since) * 1000, 3)
            return now

        text = self.normalize(query)
        if len(_WORD.findall(text)) < min_words:
            return RecallResult.empty({"total": round((time.perf_counter() - t_start) * 1000, 3)})
        cfg = self.config
        mark = time.perf_counter()

        emb = self.embed_query(text)
        mark = lap("embed", mark)
        fts = self.store.search_text(text, k=cfg.candidate_k)
        mark = lap("fts", mark)
        vec = self.store.search_vector(emb, k=cfg.candidate_k)
        mark = lap("vec", mark)

        fts_ids = [fid for fid, _ in fts]
        vec_ids = [fid for fid, _ in vec]
        candidates = list(dict.fromkeys(fts_ids + vec_ids))
        sources: dict[int, list[str]] = {}
        for name, ids in (("fts", fts_ids), ("vec", vec_ids)):
            for fid in ids:
                sources.setdefault(fid, []).append(name)
        mentioned = {e.id for e in self.store.find_entities(text) if e.id is not None}
        mark = lap("entities", mark)
        facts = {f.id: f for f in self.store.get_facts(candidates) if f.id is not None}
        embs = self.store.get_embeddings(candidates)
        mark = lap("load", mark)

        # Exact cosine for every candidate, so keyword-only hits are judged on meaning too.
        cos = {fid: float(embs[fid] @ emb) for fid in candidates if fid in embs}
        kw = keyword_scores(fts)
        rrf = rrf_fuse(fts_ids, vec_ids) if cfg.fusion == "rrf" else None
        now = self.clock()
        # Relative cutoff (D-029): drop facts far below this query's best match.
        floor = max(cos.values(), default=0.0) - cfg.max_cos_drop if cfg.max_cos_drop > 0 else None
        scores: dict[int, float] = {}
        for fid in candidates:
            fact = facts.get(fid)
            if fact is None:  # forgotten between search and load
                continue
            sim = cos.get(fid, 0.0)
            if not self._relevant(sim, fid in kw):
                continue  # D-015: inject nothing rather than the best of a bad bunch
            if floor is not None and sim < floor:
                continue
            boost = cfg.entity_boost if fact.subject_id in mentioned else 0.0
            recency = self._recency(fact, now)
            if rrf is not None:  # spec §8 behaviour, kept for the v0.4 ablation
                scores[fid] = rrf[fid] + boost + cfg.recency_weight * recency
            else:  # D-016: score-based fusion
                base = cfg.fusion_alpha * sim + (1.0 - cfg.fusion_alpha) * kw.get(fid, 0.0)
                scores[fid] = (base + boost) * (1.0 + cfg.recency_boost * recency)
        mark = lap("fuse", mark)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        ranked = self._graph_hop(ranked)
        mark = lap("graph", mark)

        ranked = [(fid, s) for fid, s in ranked if s >= cfg.min_score][:top_k]
        subjects = self._subject_names([facts[fid] for fid, _ in ranked])
        scored = [
            ScoredFact(
                fact=facts[fid],
                score=s,
                sources=sources.get(fid, []),
                subject_name=subjects.get(facts[fid].subject_id or -1),
                similarity=cos.get(fid),
            )
            for fid, s in ranked
        ]
        if max_tokens is not None:
            scored = self._trim(scored, max_tokens)
        block = format_block(scored)
        mark = lap("format", mark)
        t["total"] = round((time.perf_counter() - t_start) * 1000, 3)

        if notify and scored and self.on_recalled is not None:
            try:
                self.on_recalled([sf.fact.id for sf in scored if sf.fact.id is not None])
            except Exception:  # bookkeeping must never break recall
                log.debug("on_recalled callback failed", exc_info=True)
        return RecallResult(facts=scored, block=block, timings_ms=t)

    # ------------------------------------------------------------------ helpers
    def _relevant(self, sim: float, keyword_hit: bool) -> bool:
        cfg = self.config
        return sim >= cfg.min_cos or (keyword_hit and sim >= cfg.min_cos_keyword)

    def _recency(self, fact: Fact, now: datetime) -> float:
        """1.0 for a fact from today, 0.5 at ``recency_half_life_days``, and so on."""
        ts = parse_ts(fact.valid_from) or parse_ts(fact.created_at)
        if ts is None:
            return 0.0
        age_days = max(0.0, (now - ts).total_seconds() / 86400.0)
        # A true half-life. The spec's exp(-age/h) is an e-folding time (review, should-fix).
        return float(2.0 ** (-age_days / self.config.recency_half_life_days))

    def _graph_hop(self, ranked: list[tuple[int, float]]) -> list[tuple[int, float]]:
        # Step 7 (1-hop graph expansion) lands in v0.3; see HANDOFF §14.
        return ranked

    def _subject_names(self, facts: Sequence[Fact]) -> dict[int, str]:
        ids = {f.subject_id for f in facts if f.subject_id is not None}
        if not ids:
            return {}
        return {e.id: e.name for e in self.store.get_entities(list(ids)) if e.id is not None}

    @staticmethod
    def _trim(scored: list[ScoredFact], max_tokens: int) -> list[ScoredFact]:
        out: list[ScoredFact] = []
        used = 0
        for sf in scored:
            cost = estimate_tokens(format_line(sf))
            if used + cost > max_tokens:
                break
            out.append(sf)
            used += cost
        return out


def format_line(sf: ScoredFact) -> str:
    fact = sf.fact
    text = fact.text
    subj = sf.subject_name
    if subj and subj != SELF_ENTITY and subj.lower() not in text.lower():
        text = f"{subj}: {text}"
    notes: list[str] = []
    if fact.kind != "attribute":
        notes.append(fact.kind)
    if fact.valid_from:
        date = fact.valid_from[:10]
        notes.append(date if fact.kind in ("event", "plan") else f"since {date}")
    return f"- {text}" + (f" ({', '.join(notes)})" if notes else "")


def format_block(scored: Sequence[ScoredFact]) -> str:
    """Plain prompt block: no ids, no scores. Empty string when there is nothing to inject."""
    if not scored:
        return ""
    return "\n".join([BLOCK_HEADER, *(format_line(sf) for sf in scored)])
