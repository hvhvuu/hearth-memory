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
from .text import WakePhrases, role_words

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
        self.wake = WakePhrases(config.wake_phrases)
        self._self_entity: int | None = None  # id of the seeded user entity, -1 if absent

    # ------------------------------------------------------------------ step 1
    def normalize(self, query: str) -> str:
        """Strip a leading wake phrase, trim, and collapse whitespace (shared with the gate)."""
        return self.wake.normalize(query)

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
        if cfg.graph_hop:
            ranked = self._graph_hop(
                text, ranked[:top_k], ranked, facts, cos, sources, emb, mentioned
            )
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

    def _self_id(self) -> int | None:
        if self._self_entity is None:
            found = [e.id for e in self.store.find_entities(SELF_ENTITY) if e.name == SELF_ENTITY]
            self._self_entity = found[0] if found and found[0] is not None else -1
        return None if self._self_entity < 0 else self._self_entity

    def _graph_hop(
        self,
        text: str,
        top: list[tuple[int, float]],
        ranked: list[tuple[int, float]],
        facts: dict[int, Fact],
        cos: dict[int, float],
        sources: dict[int, list[str]],
        emb: Vector,
        mentioned: set[int],
    ) -> list[tuple[int, float]]:
        """Step 7 (v0.3, D-050): add current facts one relation away from the query's entities.

        Seeds are the entities the query names plus the top 3 subjects among the fused results.
        From a seed, each current 1-hop relation leads to a neighbor whose best-matching facts
        (``graph_facts_per_entity``, by cosine to the query, at least ``graph_min_cos``) join
        the ranking at ``graph_decay`` x the parent's score, with source ``graph``.

        The user is the hub of almost every relation, so the user entity is never a seed and
        the user's own facts are never added. Instead, a ranked fact that *backs* a relation
        is a link: "The user's brother is Sam" (user -brother-> Sam) leads to Sam's facts, but
        only when the query names that relationship ("my brother") or Sam. Relationship facts
        rank for many unrelated queries ("lives in ..."), and following them unasked crowded
        out the user's own answers in the eval (D-050). Writes nothing.
        """
        cfg = self.config
        if not top and not mentioned:
            return ranked
        self_id = self._self_id()
        hop: dict[int, float] = {}  # neighbor entity -> best parent score
        links: dict[int, float] = {}  # fact backing a seed's relation -> parent score

        def offer(entity: int | None, score: float) -> None:
            if entity is not None and entity != self_id and score > hop.get(entity, -1e9):
                hop[entity] = score

        # 1. ranked facts that back a relation lead to its far end, if the query asks for it
        top_score = dict(top)
        asked = role_words(text)
        for rel in self.store.relations_for_facts(list(top_score)):
            fact = facts.get(rel.fact_id or -1)
            if fact is None:
                continue
            named = asked & (role_words(fact.text) | role_words(rel.rel.replace("_", " ")))
            for end in (rel.src_id, rel.dst_id):
                if end != fact.subject_id and (named or end in mentioned):
                    offer(end, top_score[fact.id or -1])
        # 2. seeds: the top 3 subjects of the results, then entities the query names (a named
        #    entity with no hit of its own gets the lowest score in the top list)
        seeds: dict[int, float] = {}
        for fid, score in top:
            subj = facts[fid].subject_id
            if subj is not None and subj != self_id and subj not in seeds and len(seeds) < 3:
                seeds[subj] = score
        floor = top[-1][1] if top else 0.0
        for eid in mentioned - {self_id}:
            seeds.setdefault(eid, floor)
        for eid, score in seeds.items():
            for rel, other in self.store.neighbors(eid, depth=1):
                offer(other.id, score)
                if rel.fact_id is not None and rel.fact_id not in top_score:
                    links[rel.fact_id] = max(score, links.get(rel.fact_id, -1e9))
        if not hop and not links:
            return ranked

        # 3. load the neighbors' current facts (8 best-scored neighbors at most)
        targets = sorted(hop, key=lambda e: -hop[e])[:8]
        pool = self.store.current_facts_for(targets)
        pool += [f for f in self.store.get_facts(list(links)) if f.is_current]
        embs = self.store.get_embeddings([f.id for f in pool if f.id not in facts and f.id])
        for f in pool:
            if f.id is not None and f.id not in facts and f.id in embs:
                facts[f.id] = f
                cos[f.id] = float(embs[f.id] @ emb)

        # 4. per neighbor, its best matches by cosine; links at their parent's score
        by_entity: dict[int, list[int]] = {}
        for f in pool:
            if f.id in cos and f.subject_id in hop and f.subject_id is not None:
                by_entity.setdefault(f.subject_id, []).append(f.id)
        offers: list[tuple[int, float]] = [(fid, s) for fid, s in links.items() if fid in cos]
        for eid, ids in by_entity.items():
            ids.sort(key=lambda i: -cos[i])
            offers += [(fid, hop[eid]) for fid in ids[: cfg.graph_facts_per_entity]]
        scores = dict(ranked)
        for fid, parent_score in offers:
            if cos[fid] < cfg.graph_min_cos:
                continue
            score = parent_score * cfg.graph_decay
            if score > scores.get(fid, -1e9):
                if fid not in scores:
                    sources[fid] = ["graph"]
                scores[fid] = score
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))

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
