"""Write path (HANDOFF §10): gate, extraction prompt, decision prompt, and the commit pipeline.

Everything here runs on the background writer thread, never on the reply path.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, field_validator

from .embed import Vector
from .errors import HearthError, LLMError
from .llm import LLMClient
from .models import ENTITY_TYPES, FACT_KINDS, SELF_ENTITY, Fact
from .scrub import scrub
from .text import WakePhrases

if TYPE_CHECKING:
    from .engine import HearthEngine

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- gate (§10.1 step 2)
#: Home Assistant intents and chit-chat that never carry durable facts. Configurable via
#: ``Config.gate_patterns`` (these are the defaults). Matched (case-insensitively) against the
#: turn *after* the wake phrase is stripped. Device patterns are prefix matches narrowed to real
#: device verbs/objects, so "set the record straight, I ..." isn't caught; chit-chat must be the
#: whole utterance, so "hi, I just adopted a cat" isn't caught either (D-032).
DEFAULT_GATE_PATTERNS: tuple[str, ...] = (
    # device control
    r"^(?:please\s+)?(?:turn|switch)\s+(?:on|off|up|down)\b",
    r"^(?:please\s+)?(?:turn|switch)\s+(?:the\s+|my\s+|all\s+(?:the\s+)?)?[\w\s'-]+?\s+(?:on|off|up|down)\b",
    r"^(?:please\s+)?set\s+(?:a|an|the|my)?\s*(?:timer|alarm|reminder)\b",
    r"^(?:please\s+)?set\s+(?:the\s+|my\s+)?[\w\s'-]+?\s+to\s+\S+",
    r"^(?:please\s+)?(?:play|shuffle|put\s+on)\s+(?:some\s+|the\s+|my\s+|a\s+)?[\w\s'-]*?\b"
    r"(?:music|songs?|album|playlist|radio|station|podcast|episode|jazz|rock|pop|classical)\b",
    r"^(?:pause|resume|skip|stop|next|previous)(?:\s+(?:the\s+)?(?:music|song|track|playback|it|this))?[\s.!]*$",
    r"^(?:please\s+)?(?:lock|unlock|open|close|dim|brighten|start|stop)\s+(?:the|my)\b",
    r"^(?:turn\s+(?:it\s+|the\s+)?volume|volume|louder|quieter|mute|unmute)\b",
    # time / weather
    r"\bwhat(?:'s|\s+is)\s+the\s+time\b|\bwhat\s+time\s+is\s+it\b",
    r"\bwhat(?:'s|\s+is)\s+the\s+weather\b|\bweather\s+(?:today|tomorrow|like)\b",
    r"^(?:will|is)\s+it\s+(?:going\s+to\s+)?(?:rain|snow)\b",
    # chit-chat: the whole utterance, nothing else
    r"^(?:thanks|thank\s+you(?:\s+so\s+much)?|ok(?:ay)?|cool|great|nice|awesome|perfect|hello|hi|hey"
    r"|yes|yeah|yep|no|nope|sure|good\s+(?:morning|night|evening|afternoon)|bye|goodbye|never\s*mind"
    r"|that's\s+all)(?:[\s,]+(?:thanks|thank\s+you))?[\s,.!?]*$",
)

FIRST_PERSON = frozenset(
    "i i'm im i've ive i'd id i'll me my mine myself we we're our ours us".split()
)
_WORD = re.compile(r"[\w']+")
_PROPER = re.compile(r"\b[A-Z][a-z]{2,}")
_CONTRACTION = re.compile(r"^\w+'(?:m|re|ve|ll|d)$|n't$")
_QUESTION = re.compile(
    r"^(?:what|what's|whats|who|who's|whom|whose|where|where's|when|why|how|how's|which|"
    r"is|are|am|do|does|did|can|could|will|would|should|shall|was|were|has|have|had|may|might)\b",
    re.IGNORECASE,
)
#: "tell me a joke", "remind me to ...", "can you find me ...": "me" here is the object of a
#: request, not a statement about the user. Removed before the first-person check.
_REQUEST_ME = re.compile(
    r"^(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
    r"(?:tell|give|show|remind|help|let|find|get|send|read|text|call|wake|ping|email|book|order|buy)"
    r"\s+(?:me|us)\b",
    re.IGNORECASE,
)


#: Standing rules for the assistant (v0.2 re-review follow-up 1, D-039). Instructions change
#: Jarvis's behaviour most, so they mustn't depend on the user saying "I".
_LEADING_RULE = re.compile(
    r"^(?:please\s+)?(?:always|never|from\s+now\s+on|going\s+forward)\b|^(?:please\s+)?call\s+me\b",
    re.IGNORECASE,
)
_SECOND_PERSON = re.compile(r"\b(?:you|your|yours|yourself)\b", re.IGNORECASE)
_RULE_MARKER = re.compile(
    r"\b(?:from\s+now\s+on|going\s+forward|always|never|don't|do\s+not|keep|remember|"
    r"stop\s+\w+ing)\b",
    re.IGNORECASE,
)
_POLITE_REQUEST = re.compile(r"^(?:can|could|would|will)\s+you\b", re.IGNORECASE)
#: Lookups ("tell me a joke about Seattle", "look up Denver weather") are treated like questions
#: for the proper-noun path: a name alone in them isn't a fact (follow-up 2, D-039).
_LOOKUP = re.compile(
    r"^(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
    r"(?:(?:tell|show|give|find|get|read)\s+(?:me|us)\b|look\s+up\b|search\b|google\b|find\b|check\b)",
    re.IGNORECASE,
)


def is_instruction(text: str) -> bool:
    """A standing rule for the assistant ("keep your answers short from now on", "call me Ish",
    "could you always use metric units"). Plain questions to the assistant don't count."""
    if _LEADING_RULE.search(text):
        return True
    if _SECOND_PERSON.search(text) and _RULE_MARKER.search(text):
        return not is_question(text) or _POLITE_REQUEST.match(text) is not None
    return False


@dataclass(frozen=True, slots=True)
class GateDecision:
    extract: bool
    reason: str


def word_count(text: str) -> int:
    """Words, with contractions counted as two ("I'm vegetarian" is 3: I am vegetarian)."""
    return sum(2 if _CONTRACTION.search(w) else 1 for w in _WORD.findall(text.lower()))


def is_question(text: str) -> bool:
    return text.rstrip().endswith("?") or _QUESTION.match(text.strip()) is not None


def gate(
    text: str,
    *,
    patterns: Sequence[re.Pattern[str]],
    min_words: int,
    known_entity: Callable[[str], bool] | None = None,
    ignore_names: frozenset[str] = frozenset(),
) -> GateDecision:
    """Decide whether a user turn is worth an LLM extraction call (most turns aren't).

    ``text`` must already be normalized (wake phrase stripped, see ``hearthmem.text``).
    Order: too short → device command / chit-chat → first person → known entity →
    proper noun in a statement (not a question). ``ignore_names``: wake words like "jarvis".
    """
    clean = " ".join(text.split())
    if word_count(clean) < min_words:
        return GateDecision(False, "too short")
    lower = clean.lower()
    for pat in patterns:
        if pat.search(lower):
            return GateDecision(False, "device command or chit-chat")
    if is_instruction(clean):
        return GateDecision(True, "instruction to the assistant")
    personal = _REQUEST_ME.sub("", clean, count=1)
    if any(w in FIRST_PERSON for w in _WORD.findall(personal.lower())):
        return GateDecision(True, "first person")
    if known_entity is not None and known_entity(clean):
        return GateDecision(True, "known entity")
    if not is_question(clean) and _LOOKUP.match(clean) is None:
        words = clean.split()
        # a capitalized word that isn't the first word and isn't the wake word
        for w in words[1:]:
            token = w.strip(".,!?;:'\"")
            if _PROPER.fullmatch(token) and token.lower() not in ignore_names:
                return GateDecision(True, "named entity in a statement")
    return GateDecision(False, "no personal reference")


def compile_patterns(patterns: Sequence[str]) -> list[re.Pattern[str]]:
    out = []
    for p in patterns:
        try:
            out.append(re.compile(p, re.IGNORECASE))
        except re.error as exc:
            raise HearthError(f"invalid gate pattern {p!r}: {exc}") from exc
    return out


# ---------------------------------------------------------------- schemas
Action = Literal["ADD", "UPDATE", "DELETE", "NONE"]


class ExtractedRelation(BaseModel):
    rel: str = Field(min_length=1)
    object: str = Field(min_length=1)
    object_type: str = "thing"

    @field_validator("object_type")
    @classmethod
    def _otype(cls, v: str) -> str:
        v = v.strip().lower()
        return v if v in ENTITY_TYPES else "thing"


class ExtractedFact(BaseModel):
    text: str = Field(min_length=3)
    subject: str = SELF_ENTITY
    subject_type: str = "thing"
    kind: str = "attribute"
    valid_from: str | None = None
    relations: list[ExtractedRelation] = Field(default_factory=list)

    @field_validator("kind")
    @classmethod
    def _kind(cls, v: str) -> str:
        v = v.strip().lower()
        return v if v in FACT_KINDS else "attribute"

    @field_validator("subject_type")
    @classmethod
    def _stype(cls, v: str) -> str:
        v = v.strip().lower()
        return v if v in ENTITY_TYPES else "thing"


class ExtractionResponse(BaseModel):
    facts: list[ExtractedFact] = Field(default_factory=list)


class Decision(BaseModel):
    new_index: int
    action: str
    target_id: int | None = None
    reason: str = ""

    @field_validator("action")
    @classmethod
    def _action(cls, v: str) -> str:
        return v.strip().upper()


class DecisionResponse(BaseModel):
    decisions: list[Decision] = Field(default_factory=list)


# ---------------------------------------------------------------- prompts (§10.2, §10.3)
EXTRACTION_SYSTEM = """You extract durable facts about the user from one conversation turn with their voice assistant.
Return JSON: {{"facts": [ {{"text": str, "subject": str, "subject_type": str, "kind": str,
  "valid_from": str|null, "relations": [{{"rel": str, "object": str, "object_type": str}}] }} ]}}

Rules:
- Only facts the USER stated or clearly confirmed. Never facts from the assistant's suggestions.
- Each "text" is one short, self-contained sentence in third person ("The user's brother lives in Seattle.").
- "subject" is "user" for facts about the user; otherwise the person/place/thing's name as the user calls it.
- subject_type / object_type is one of: person, place, org, device, project, pet, thing.
- kind is one of: attribute, preference, event, plan, relationship, instruction.
  instruction = how the user wants the assistant to behave ("keep answers short").
- If the user says something stopped being true ("I don't play cello anymore"), still extract it as a fact
  ("The user no longer plays the cello.") so it can be compared with what is already known.
- Skip small talk, device commands, questions, one-off moods, and anything temporary.
- Never extract passwords, codes, account numbers, or other secrets.
- Resolve relative dates against today's date: {today}.
- If nothing qualifies, return {{"facts": []}}."""

DECISION_SYSTEM = """You maintain a memory of facts about a user. For each NEW fact, compare it with the EXISTING facts
listed under it and choose one action:
- ADD: new information not covered by any existing fact.
- UPDATE: replaces an existing fact that is now outdated or more specific (give its id).
- DELETE: the user retracted or contradicted an existing fact without a replacement (give its id).
- NONE: already known; nothing to change.
Return JSON: {"decisions": [{"new_index": int, "action": "ADD|UPDATE|DELETE|NONE", "target_id": int|null, "reason": str}]}"""


def extraction_user_message(user_text: str, assistant_text: str) -> str:
    msg = f"USER TURN:\n{user_text}"
    if assistant_text:
        msg += f"\n\nASSISTANT REPLY (context only, never a source of facts):\n{assistant_text}"
    return msg


def decision_user_message(
    candidates: Sequence[ExtractedFact], existing: Sequence[Sequence[Fact]]
) -> str:
    parts: list[str] = []
    for i, (cand, olds) in enumerate(zip(candidates, existing, strict=True)):
        parts.append(f"NEW FACT {i}: {cand.text}")
        if olds:
            parts.extend(f"  EXISTING [id={f.id}]: {f.text}" for f in olds)
        else:
            parts.append("  EXISTING: (none)")
    return "\n".join(parts)


# ---------------------------------------------------------------- pipeline
@dataclass
class ExtractionOutcome:
    episode_id: int
    status: Literal["done", "skipped", "failed", "missing", "deferred", "already"]
    reason: str = ""
    added: list[int] = field(default_factory=list)
    updated: list[tuple[int, int]] = field(default_factory=list)  # (old_id, new_id)
    retracted: list[int] = field(default_factory=list)
    unchanged: list[int] = field(default_factory=list)  # candidate indexes with NONE / duplicates
    llm_calls: int = 0


class RateLimiter:
    """Sliding one-hour window of LLM extraction calls (D-034). ``max_per_hour <= 0``: no cap.

    Keeps a chatty session from burning through a subscription's limits; deferred turns stay
    pending and are swept up once the window has room.
    """

    def __init__(self, max_per_hour: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_per_hour = max_per_hour
        self.clock = clock
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()
        self._warned_at: float | None = None

    def _prune(self, now: float) -> None:
        while self._calls and now - self._calls[0] >= 3600.0:
            self._calls.popleft()

    def has_room(self) -> bool:
        if self.max_per_hour <= 0:
            return True
        with self._lock:
            self._prune(self.clock())
            return len(self._calls) < self.max_per_hour

    def allow(self) -> bool:
        """Record one call if under the cap; False (and one warning per window) if not."""
        if self.max_per_hour <= 0:
            return True
        with self._lock:
            now = self.clock()
            self._prune(now)
            if len(self._calls) < self.max_per_hour:
                self._calls.append(now)
                return True
            if self._warned_at is None or now - self._warned_at >= 3600.0:
                self._warned_at = now
                log.warning(
                    "extraction cap of %d/hour reached; new turns stay pending and are "
                    "extracted when the window frees up",
                    self.max_per_hour,
                )
            return False


class Extractor:
    """Runs §10.1 steps 1–8 for one user episode. Owned by ``HearthEngine``; call via its writer."""

    def __init__(
        self,
        engine: HearthEngine,
        llm: LLMClient,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.engine = engine
        self.llm = llm
        self.clock = clock or (lambda: datetime.now(UTC))
        cfg = engine.config
        self.patterns = compile_patterns(cfg.gate_patterns)
        self.wake = WakePhrases(cfg.wake_phrases)
        self.limiter = RateLimiter(cfg.max_extractions_per_hour)

    # -- step 2
    def gate(self, text: str) -> GateDecision:
        """Gate a raw user turn: the wake phrase is stripped first, as on the read path."""
        store = self.engine.store

        def known(t: str) -> bool:
            return any(e.name != SELF_ENTITY for e in store.find_entities(t))

        return gate(
            self.wake.normalize(text),
            patterns=self.patterns,
            min_words=self.engine.config.gate_min_words,
            known_entity=known,
            ignore_names=self.wake.words,
        )

    def process(self, episode_id: int) -> ExtractionOutcome:
        """Never raises: failures are logged and leave the episode pending for a later pass."""
        try:
            return self._process(episode_id)
        except LLMError as exc:
            log.warning("extraction for episode %d failed, will retry later: %s", episode_id, exc)
            return ExtractionOutcome(episode_id, "failed", str(exc))
        except Exception as exc:  # never kill the writer thread
            log.exception("extraction for episode %d crashed", episode_id)
            return ExtractionOutcome(episode_id, "failed", repr(exc))

    def _process(self, episode_id: int) -> ExtractionOutcome:
        store = self.engine.store
        # Invariant: the paired assistant turn is always episode_id + 1, because store.add_turn
        # inserts both in one transaction under the write lock (pinned by a store test).
        eps = store.get_episodes([episode_id, episode_id + 1])
        user = next((e for e in eps if e.id == episode_id and e.role == "user"), None)
        if user is None:
            return ExtractionOutcome(episode_id, "missing", "no such user episode")
        if user.extracted != 0:
            # already handled: backlog sweeps may queue an episode twice (D-034)
            return ExtractionOutcome(episode_id, "already", "not pending")
        assistant = next(
            (
                e
                for e in eps
                if e.id == episode_id + 1
                and e.role == "assistant"
                and e.session_id == user.session_id
            ),
            None,
        )
        out = ExtractionOutcome(episode_id, "done")

        # 1. scrub
        u = scrub(self.wake.normalize(user.text))
        if u.mostly_secret:
            store.mark_episode(episode_id, 2)
            return ExtractionOutcome(episode_id, "skipped", "mostly secret material")
        a_text = scrub(assistant.text).text if assistant else ""

        # 2. gate
        g = self.gate(u.text)
        if not g.extract:
            store.mark_episode(episode_id, 2)
            return ExtractionOutcome(episode_id, "skipped", g.reason)

        # rate cap (D-034): over budget, the turn stays pending and drains later
        if not self.limiter.allow():
            return ExtractionOutcome(episode_id, "deferred", "hourly extraction cap reached")

        # 3. extract
        timeout = self.engine.config.llm_timeout_s
        system = EXTRACTION_SYSTEM.format(today=self.clock().strftime("%Y-%m-%d"))
        resp = self.llm.complete_json(
            system, extraction_user_message(u.text, a_text), ExtractionResponse, timeout_s=timeout
        )
        out.llm_calls += 1
        candidates = [c for c in resp.facts if scrub(c.text).redactions == 0]
        if not candidates:
            store.mark_episode(episode_id, 1)
            out.reason = "nothing to extract"
            return out

        return self.commit_candidates(candidates, source_episode=episode_id, outcome=out)

    def commit_candidates(
        self,
        candidates: Sequence[ExtractedFact],
        *,
        source_episode: int | None = None,
        outcome: ExtractionOutcome | None = None,
    ) -> ExtractionOutcome:
        """Steps 4–8: compare, decide (one LLM call per batch), commit, rebuild the profile.

        Also used by ``HearthEngine.remember`` for direct writes when an LLM is configured.
        """
        store = self.engine.store
        out = outcome or ExtractionOutcome(source_episode or 0, "done")
        timeout = self.engine.config.llm_timeout_s

        # 4. compare
        # Resolve subjects WITHOUT creating them: a candidate that ends up NONE, gets dropped, or
        # whose batch fails mid-way must not leave a junk entity behind (v0.2 review). Entities
        # are created only when a fact is actually written (ADD/UPDATE below).
        subjects = [self.engine.resolve_subject(c.subject, _stype(c)) for c in candidates]
        vectors = self.engine.embedder.embed_passages([c.text for c in candidates])
        existing = [
            self._similar(c.text, vec, sid) if sid is not None else []
            for c, vec, sid in zip(candidates, vectors, subjects, strict=True)
        ]

        # 5. decide (skip the call when nothing similar exists: everything is an ADD)
        if any(existing):
            dresp = self.llm.complete_json(
                DECISION_SYSTEM,
                decision_user_message(candidates, existing),
                DecisionResponse,
                timeout_s=timeout,
            )
            out.llm_calls += 1
            decisions = self._validate(dresp.decisions, candidates, existing)
        else:
            decisions = {i: Decision(new_index=i, action="ADD") for i in range(len(candidates))}

        # 6. commit, each decision in its own transaction
        profile_dirty = False
        self_id = self.engine.self_entity_id()
        for i, cand in enumerate(candidates):
            d = decisions.get(i)
            if d is None or d.action == "NONE":
                out.unchanged.append(i)
                continue
            if d.action == "DELETE" and d.target_id is not None:
                store.retract(d.target_id, d.reason or "retracted by user")
                out.retracted.append(d.target_id)
                profile_dirty = True
                continue
            if d.action not in ("ADD", "UPDATE") or (d.action == "UPDATE" and d.target_id is None):
                continue
            resolved = subjects[i]
            sid = (
                resolved
                if resolved is not None
                else self.engine.subject_id_for(cand.subject, _stype(cand))[0]
            )
            fact = Fact(
                id=None,
                text=" ".join(cand.text.split()),
                subject_id=sid,
                kind=cand.kind,  # type: ignore[arg-type]  # validated against FACT_KINDS
                valid_from=cand.valid_from,
                source_episode=source_episode,
            )
            if d.action == "ADD":
                if store.find_fact(fact.text, sid) is not None:
                    out.unchanged.append(i)
                    continue
                store.add_fact(fact, vectors[i])
                out.added.append(int(fact.id or 0))
            else:  # UPDATE with a validated target
                assert d.target_id is not None
                new_id = store.supersede(d.target_id, fact, vectors[i], d.reason or "update")
                out.updated.append((d.target_id, new_id))
            for r in cand.relations:
                obj = self.engine.subject_id_for(r.object, r.object_type)[0]
                store.upsert_relation(sid, r.rel, obj, fact_id=fact.id)
            if sid == self_id and cand.kind in _PROFILE_KINDS:
                profile_dirty = True

        # 7. profile  8. mark done
        if profile_dirty:
            self.engine.rebuild_profile()
        if source_episode is not None:
            store.mark_episode(source_episode, 1)
        return out

    def _similar(self, text: str, vec: Vector, subject_id: int) -> list[Fact]:
        """Current facts most like ``text``, about the same subject: top 5 (§10.1 step 4)."""
        store = self.engine.store
        k = self.engine.config.candidate_k
        ids = [fid for fid, _ in store.search_vector(vec, k=k)]
        ids += [fid for fid, _ in store.search_text(text, k=k) if fid not in ids]
        facts = [f for f in store.get_facts(ids) if f.subject_id == subject_id and f.is_current]
        return facts[:5]

    @staticmethod
    def _validate(
        decisions: Sequence[Decision],
        candidates: Sequence[ExtractedFact],
        existing: Sequence[Sequence[Fact]],
    ) -> dict[int, Decision]:
        """Drop invalid actions and unknown target ids, with a log line each (§10.3)."""
        out: dict[int, Decision] = {}
        for d in decisions:
            if not 0 <= d.new_index < len(candidates):
                log.info("dropping decision for unknown new_index %s", d.new_index)
                continue
            if d.action not in ("ADD", "UPDATE", "DELETE", "NONE"):
                log.info("dropping decision with invalid action %r", d.action)
                continue
            allowed = {f.id for f in existing[d.new_index]}
            if d.action in ("UPDATE", "DELETE") and d.target_id not in allowed:
                log.info(
                    "dropping %s with target_id %s not among the candidates", d.action, d.target_id
                )
                continue
            out.setdefault(d.new_index, d)
        for i in range(len(candidates)):
            # a candidate the model forgot about, with no similar facts at all, is plainly new
            if i not in out and not existing[i]:
                out[i] = Decision(new_index=i, action="ADD")
        return out


_PROFILE_KINDS = frozenset({"attribute", "preference", "instruction"})


def _stype(c: ExtractedFact) -> str | None:
    return None if c.subject.strip().lower() in ("user", "me", "i") else c.subject_type
