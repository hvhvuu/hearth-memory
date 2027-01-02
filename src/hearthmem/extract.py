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
from datetime import UTC, datetime, timedelta, tzinfo
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from .consolidate import key_tokens, subject_names
from .embed import Vector
from .errors import HearthError, LLMError, TurnForgottenError
from .identity import is_about_user, restated_by, to_user_subject
from .llm import LLMClient
from .models import (
    ENTITY_TYPES,
    FACT_KINDS,
    FORGOTTEN,
    SELF_ENTITY,
    SUMMARY_PREFIX,
    Fact,
    format_ts,
    parse_ts,
)
from .scrub import scrub
from .text import WakePhrases, strip_injected_memory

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


# ---------------------------------------------------------------- device actions (v0.3, D-045)
#: Polite or filler openers before a command: "can you please", "I want you to", "go ahead and".
_REQUEST_PREFIX = re.compile(
    r"^(?:(?:ok(?:ay)?|so|um+|uh+|and|also|now|alright|hey)[\s,]+)*"
    r"(?:(?:(?:can|could|would|will)\s+you|please|kindly|i\s+(?:want|need)\s+you\s+to|"
    r"i'?d\s+like\s+you\s+to|go\s+ahead\s+and|let'?s|just|quickly)[\s,]+)*",
    re.IGNORECASE,
)
#: Verbs that, at the start of a request, are a device or media action whatever follows.
_DEVICE_VERB = re.compile(
    r"^(?:dim|brighten|mute|unmute|pause|resume|unpause|skip|shuffle|snooze|lock|unlock|"
    r"switch\s+(?:on|off)|turn\s+(?:on|off|up|down))\b",
    re.IGNORECASE,
)
#: "play ..." is a media request, except a few idioms ("play it cool, my partner is ...").
_PLAY = re.compile(r"^play\b(?!\s+(?:it\s+(?:cool|safe|by\s+ear)|along|fair|nice|dumb|hard))", re.I)
#: Verbs that are a device action only with a device word somewhere in the turn.
_AMBIGUOUS_VERB = re.compile(
    r"^(?:turn|switch|set|change|adjust|put|start|stop|cancel|open|close|raise|lower|increase|"
    r"decrease|reduce|bump|crank|make|run|activate|deactivate|arm|disarm|boost|dial|cool|heat|"
    r"warm|silence|restart|reset)\b",
    re.IGNORECASE,
)
DEVICE_WORDS = re.compile(
    r"\b(?:volume|sound|music|songs?|tracks?|album|playlist|podcast|radio|station|audiobook|"
    r"media(?:\s+player)?|speakers?|tv|television|lights?|lamps?|bulbs?|switch(?:es)?|plugs?|"
    r"outlets?|fans?|thermostat|temperature|heat(?:er|ing)?|ac|a/c|air\s*con(?:ditioning|ditioner)?|"
    r"furnace|timers?|alarms?|blinds|shades|curtains|garage|door|vacuum|roomba|brightness|scene|"
    r"sprinklers?|kettle|cameras?|doorbell|louder|quieter|softer|brighter|dimmer|warmer|cooler|"
    r"percent|degrees)\b|\d+\s*%",
    re.IGNORECASE,
)
#: "I want the volume at 15", "I'd like the lights dimmer": a device state wanted right now.
_WANT_STATE = re.compile(
    r"^i\s+(?:want|need)\s+|^i'?d\s+like\s+|^i\s+would\s+like\s+", re.IGNORECASE
)
_STATE_TARGET = re.compile(
    r"\b(?:on|off|up|down|at\s+\d+|to\s+\d+|louder|quieter|softer|brighter|dimmer|warmer|cooler)\b",
    re.IGNORECASE,
)
#: A standing rule ("always ...", "every night ...") is never a one-off device action.
_HABIT = re.compile(
    r"\b(?:always|never|every|usually|whenever|from\s+now\s+on|by\s+default|going\s+forward)\b",
    re.IGNORECASE,
)


def strip_request_prefix(text: str) -> str:
    """Drop polite/filler openers: "can you please turn ..." -> "turn ..."."""
    return _REQUEST_PREFIX.sub("", text.strip(), count=1).strip()


def is_device_action(text: str) -> bool:
    """A request to operate a device or media right now, even when phrased with "my"/"I":
    "set my speaker to 15", "turn off my lights", "play my playlist", "can you dim the lamp",
    "I want the volume at 15", "is my garage door open". Never a fact (v0.3 brief, stage 1)."""
    clean = " ".join(text.split())
    if not clean or _HABIT.search(clean):
        return False
    core = strip_request_prefix(clean)
    if _DEVICE_VERB.match(core) or _PLAY.match(core):
        return True
    has_device = DEVICE_WORDS.search(core) is not None
    if _AMBIGUOUS_VERB.match(core) and has_device:
        return True
    if _WANT_STATE.match(core) and has_device and _STATE_TARGET.search(core):
        return True
    # questions about a device's state ("is my garage door open", "what's my thermostat at")
    return is_question(clean) and has_device


#: Past-tense device verbs in an extracted fact ("The user set the volume to 15%"): an action
#: the extractor mislabeled as a fact. Dropped unless the turn was a standing rule.
_DEVICE_FACT = re.compile(
    r"\b(?:set|turned|switched|played|paused|dimmed|muted|unmuted|skipped|adjusted|changed|"
    r"asked\s+(?:the\s+assistant|jarvis)\s+to)\b",
    re.IGNORECASE,
)


def is_device_action_fact(fact_text: str, turn_text: str) -> bool:
    """An extracted "fact" that only records a device action from this turn."""
    if is_instruction(turn_text) or _HABIT.search(turn_text):
        return False
    return bool(DEVICE_WORDS.search(fact_text) and _DEVICE_FACT.search(fact_text))


# ---------------------------------------------------------------- questions (v0.3.1, D-055)
#: "tell me about myself", "remind me what my sister's name is"; not "remind me to ...".
_ASK_ME = re.compile(
    r"^(?:tell|show|give|remind)\s+(?:me|us)\b(?!\s+to\b)|^what\s+do\s+you\s+(?:know|remember)\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[^.?!;]+[.?!;]*")
_AUX = frozenset(
    "am is are was were do does did can could should would will shall may might must have has "
    "had".split()
)
_WH = frozenset(
    "what what's whats where where's when who who's whom whose why how how's which whether "
    "if".split()
)
_SUBJECT = frozenset("i i'm im i've ive i'd i'll we we're we've we'd we'll".split())
#: "my sister's name is Priya" inside a question; not "what is my sister's name".
_MY_COPULA = re.compile(
    r"\b(?:my|our)\s+(?:[\w']+\s+){0,3}?(?:is|are|was|were|has|have|had)\b", re.IGNORECASE
)
#: Openers that carry news in question form: "did you know Sam moved", "guess what".
_TELLS = re.compile(
    r"\b(?:did\s+you\s+know|do\s+you\s+know\s+that|guess\s+what|(?<!do\s)(?<!did\s)you\s+know\s+what|"
    r"have\s+you\s+heard|just\s+so\s+you\s+know|for\s+the\s+record|by\s+the\s+way|fyi|"
    r"remember\s+that|note\s+that|keep\s+in\s+mind)\b",
    re.IGNORECASE,
)
_THAT_CLAUSE = re.compile(
    r"\bthat\s+(?:(?i:i|i'm|i've|we|we're|my|our|he|she|they)\b|[A-Z][a-z]+\s+\w+)"
)


def _asserts(sentence: str) -> bool:
    """Does this sentence state something, even inside a question? "where am I from" doesn't;
    "where's my umbrella, I'm going out" and "did you know I moved" do."""
    if _TELLS.search(sentence) or _THAT_CLAUSE.search(sentence):
        return True
    tokens = _WORD.findall(sentence.lower())
    for i, tok in enumerate(tokens):
        if tok in _SUBJECT:
            prev = tokens[i - 1] if i else ""
            if prev not in _AUX and prev not in _WH:  # not "am I", not "where I live"
                return True
    for m in _MY_COPULA.finditer(sentence):
        before = _WORD.findall(sentence[: m.start()].lower())
        if not before or before[-1] not in _WH:  # not "what my sister's name is"
            return True
    return False


def is_question_only(text: str) -> bool:
    """Every sentence asks something (a question, or "tell me about ...") and none states
    anything: "tell me something about myself", "what do you know about me", "where am I from?".
    Such a turn can't teach memory anything; at most the reply recites it (v0.3.1, D-055).
    "where am I from? I moved to Portland" is not question-only."""
    sentences = [x.strip() for x in _SENTENCE.findall(text) if x.strip(" .?!;,")]
    if not sentences or is_instruction(text):  # "could you always call me Ish?" is a rule
        return False
    for sentence in sentences:
        core = strip_request_prefix(sentence)
        asks = is_question(sentence) or _ASK_ME.match(core) is not None
        if not asks or _asserts(sentence):
            return False
    return True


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
    Order: too short → device command / chit-chat → instruction → first person → known
    entity → proper noun in a statement (not a question). A first-person or known-entity turn
    that only asks and asserts nothing is skipped (v0.3.1). ``ignore_names``: wake words.
    """
    clean = " ".join(text.split())
    if word_count(clean) < min_words:
        return GateDecision(False, "too short")
    lower = clean.lower()
    for pat in patterns:
        if pat.search(lower):
            return GateDecision(False, "device command or chit-chat")
    if is_device_action(clean):
        return GateDecision(False, "device action")
    if is_instruction(clean):
        return GateDecision(True, "instruction to the assistant")
    personal = _REQUEST_ME.sub("", clean, count=1)
    if any(w in FIRST_PERSON for w in _WORD.findall(personal.lower())):
        if is_question_only(clean):
            return GateDecision(False, QUESTION_ONLY)
        return GateDecision(True, "first person")
    if known_entity is not None and known_entity(clean):
        if is_question_only(clean):
            return GateDecision(False, QUESTION_ONLY)
        return GateDecision(True, "known entity")
    if not is_question(clean) and _LOOKUP.match(clean) is None:
        words = clean.split()
        # a capitalized word that isn't the first word and isn't the wake word
        for w in words[1:]:
            token = w.strip(".,!?;:'\"")
            if _PROPER.fullmatch(token) and token.lower() not in ignore_names:
                return GateDecision(True, "named entity in a statement")
    return GateDecision(False, "no personal reference")


#: Gate reason for a turn that only asks (v0.3.1).
QUESTION_ONLY = "question, nothing asserted"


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
    durability: str = "durable"
    expires_at: str | None = None
    valid_from: str | None = None
    relations: list[ExtractedRelation] = Field(default_factory=list)

    @field_validator("durability", mode="before")
    @classmethod
    def _durability(cls, v: object) -> str:
        return "temporary" if str(v or "").strip().lower().startswith("temp") else "durable"

    @field_validator("expires_at", "valid_from", mode="before")
    @classmethod
    def _optional_text(cls, v: object) -> str | None:
        text = str(v).strip() if v is not None else ""
        return None if text.lower() in ("", "null", "none", "n/a", "unknown") else text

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
#: Prompt v2 (v0.3, D-046), written for a 9B local model (Qwen3.5-9B through Hermes): short rules,
#: one example per field, a flat schema. v1 was the spec's §10.2 starting point.
#: v0.3.1 keeps v2: a v3 that also told the model to ignore recited memory made Qwen drop real
#: facts (D-055); the reply and recalled memory now never reach the model at all.
EXTRACTION_PROMPT_VERSION = 2
EXTRACTION_SYSTEM = """You save facts about the user from what the user tells their voice assistant.
Today is {weekday} {today}, {time} local time.

Save a fact only when the user tells the assistant something about themselves or their life:
who they are, what they like, the people, pets and places in their life, their plans, and
standing rules for how the assistant should behave. Short-lived facts count too: where the user
parked, where they are right now, that they are sick this week. Save those as temporary.

Save nothing for:
- requests for the assistant to do something now: play music, volume, lights, thermostat,
  timers, alarms, questions, searches. An action is never a fact.
- speech not addressed to the assistant: TV or radio, quotes, narration, song lyrics, other
  people talking.
- small talk, one-off moods, and secrets (passwords, codes, account numbers).

Reply with JSON only: {{"facts": [...]}}, or {{"facts": []}} when there is nothing to save.
Each fact has these fields (example values in quotes):
- "text": one short third-person sentence. "The user's brother Sam lives in Denver."
- "subject": "user", or the name the user uses for the person, pet, place or thing. "Sam"
- "subject_type": person, place, org, device, project, pet or thing. "person"
- "kind": attribute, preference, relationship, event, plan or instruction. "relationship"
  instruction means a standing rule for how the assistant should behave from now on, often with
  "always", "never" or "from now on": "The user wants short answers." A one-time request is
  never an instruction.
- "durability": "temporary" only if it will stop being true on its own within days or weeks:
  where something or someone is right now, a short-term plan, a passing state such as a cold.
  Everything else is "durable": identity, preferences, relationships, birthdays, jobs, and
  things that stopped being true. "durable"
- "expires_at": when a temporary fact stops being true, if the user says or implies it, as
  YYYY-MM-DD or YYYY-MM-DDTHH:MM; otherwise null. "2026-03-14"
- "valid_from": the date it became or becomes true, YYYY-MM-DD, or null. "2026-03-12"
- "relations": links to other named things, or [].
  [{{"rel": "lives_in", "object": "Denver", "object_type": "place"}}]

If the user says something stopped being true ("I don't play cello anymore"), save
"The user no longer plays the cello." so it can replace what is already known."""

DECISION_SYSTEM = """You maintain a memory of facts about a user. For each NEW fact, compare it with the EXISTING facts
listed under it and choose one action:
- ADD: new information not covered by any existing fact.
- UPDATE: replaces an existing fact that is now outdated or more specific (give its id).
- DELETE: the user retracted or contradicted an existing fact without a replacement (give its id).
- NONE: already known; nothing to change.
Return JSON: {"decisions": [{"new_index": int, "action": "ADD|UPDATE|DELETE|NONE", "target_id": int|null, "reason": str}]}"""


def extraction_system(when: datetime) -> str:
    """The extraction prompt for a turn spoken at ``when`` (an aware local datetime)."""
    return EXTRACTION_SYSTEM.format(
        weekday=when.strftime("%A"), today=when.strftime("%Y-%m-%d"), time=when.strftime("%H:%M")
    )


# ---------------------------------------------------------------- expiry (v0.3, D-047)
#: Defaults when a temporary fact has no usable ``expires_at`` (v0.3 brief, stage 1).
EXPIRY_LOCATION_NOW = timedelta(hours=12)  # where something is right now
EXPIRY_TRANSIENT = timedelta(days=3)  # any other passing state
EXPIRY_UNDATED_PLAN = timedelta(days=7)  # "dinner with Priya on Friday" that the model didn't date
_LOCATION_NOW = re.compile(
    r"\b(?:parked|right\s+now|currently|at\s+the\s+moment|for\s+now|today|tonight|this\s+"
    r"(?:morning|afternoon|evening))\b|\b(?:is|are|am)\s+(?:at|in|on)\s+(?:the|a|an|my|his|her|"
    r"their|our)\b|\bleft\b.*\b(?:at|in|on)\b",
    re.IGNORECASE,
)


def _local_midnight_after(day: datetime, tz: tzinfo) -> datetime:
    """00:00 local time on the day after ``day``'s local date."""
    local = day.astimezone(tz) if day.tzinfo else day.replace(tzinfo=tz)
    nxt = local.date() + timedelta(days=1)
    return datetime(nxt.year, nxt.month, nxt.day, tzinfo=tz)


def _parse_local(value: str | None, tz: tzinfo) -> tuple[datetime, bool] | None:
    """A model-written date or date-time, read as local time. Returns (when, date_only)."""
    if not value:
        return None
    text = value.strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    date_only = len(text) <= 10
    return (dt if dt.tzinfo else dt.replace(tzinfo=tz)), date_only


def resolve_expiry(
    cand: ExtractedFact, said_at: datetime, tz: tzinfo | None = None
) -> tuple[str, str | None]:
    """(durability, expires_at as a stored UTC timestamp) for an extracted fact.

    Durable facts never expire. A temporary fact uses the model's ``expires_at`` when it is a
    date or time after the turn (a bare date means "through that day"); otherwise a plan ends the
    day after its date (7 days if it has none), something located "right now" after 12 hours,
    and any other passing state after 3 days. Times are local (``tz``, default the machine's zone).
    """
    if cand.durability != "temporary":
        return "durable", None
    zone = tz or said_at.astimezone().tzinfo or UTC
    parsed = _parse_local(cand.expires_at, zone)
    if parsed is not None:
        when, date_only = parsed
        end = _local_midnight_after(when, zone) if date_only else when
        if end > said_at:
            return "temporary", format_ts(end)
    if cand.kind == "plan":
        start = _parse_local(cand.valid_from, zone)
        if start is not None:
            end = _local_midnight_after(start[0], zone)
            if end > said_at:
                return "temporary", format_ts(end)
        return "temporary", format_ts(said_at + EXPIRY_UNDATED_PLAN)
    if _LOCATION_NOW.search(cand.text):
        return "temporary", format_ts(said_at + EXPIRY_LOCATION_NOW)
    return "temporary", format_ts(said_at + EXPIRY_TRANSIENT)


def extraction_user_message(user_text: str, context: str = "") -> str:
    """``context``: the assistant's message *before* this turn (what the user may be answering),
    never the reply to it, which is where recalled memory gets recited (v0.3.1, D-055)."""
    msg = f"USER TURN:\n{user_text}"
    if context:
        msg += "\n\nEARLIER ASSISTANT MESSAGE (context only, never a source of facts):\n" + context
    return msg


def is_ungrounded(fact_text: str, user_text: str, context: str, ignore: frozenset[str]) -> bool:
    """An extracted fact naming something (a name, a number) that the user never said but the
    assistant's context did: it came from the context, not the user (v0.3.1, D-055)."""
    if not context:
        return False
    missing = key_tokens(fact_text, ignore) - _said(user_text)
    return bool(missing) and missing <= _said(context)


def _said(text: str) -> set[str]:
    out = {w.lower().removesuffix("'s") for w in _WORD.findall(text)}
    out.update(m.group(0).replace(",", "") for m in re.finditer(r"\d+(?:[.:,]\d+)*", text))
    return out


def decision_user_message(
    candidates: Sequence[ExtractedFact],
    existing: Sequence[Sequence[Fact]],
    indexes: Sequence[int] | None = None,
) -> str:
    """``indexes``: only these candidates (the others were already decided)."""
    parts: list[str] = []
    for i, (cand, olds) in enumerate(zip(candidates, existing, strict=True)):
        if indexes is not None and i not in indexes:
            continue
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
    dropped: int = 0  # candidates discarded after extraction (device actions recorded as facts)
    ungrounded: int = 0  # candidates whose names/numbers came from the assistant, not the user
    known: int = 0  # candidates that only restated a known fact (NONE without an LLM call)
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
        tz: tzinfo | None = None,
    ) -> None:
        self.engine = engine
        self.llm = llm
        self.clock = clock or (lambda: datetime.now(UTC))
        #: Local time zone for "today" in the prompt and for expiry defaults (None: the machine's).
        self.tz = tz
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
        except TurnForgottenError:
            log.info("episode %d was forgotten during extraction; nothing stored", episode_id)
            return ExtractionOutcome(episode_id, "done", "forgotten")
        except LLMError as exc:
            log.warning("extraction for episode %d failed, will retry later: %s", episode_id, exc)
            return ExtractionOutcome(episode_id, "failed", str(exc))
        except Exception as exc:  # never kill the writer thread
            log.exception("extraction for episode %d crashed", episode_id)
            return ExtractionOutcome(episode_id, "failed", repr(exc))

    def _process(self, episode_id: int) -> ExtractionOutcome:
        store = self.engine.store
        # Invariant: add_turn stores each exchange as (user, assistant) with consecutive ids in
        # one transaction, so the assistant message *before* this turn is episode_id - 1.
        eps = store.get_episodes([episode_id - 1, episode_id])
        user = next((e for e in eps if e.id == episode_id and e.role == "user"), None)
        if user is None:
            return ExtractionOutcome(episode_id, "missing", "no such user episode")
        if user.extracted != 0:
            # already handled: backlog sweeps may queue an episode twice (D-034)
            return ExtractionOutcome(episode_id, "already", "not pending")
        # Context is what the assistant said before the user spoke (a question the user may be
        # answering), never its reply to this turn: that reply is where recalled memory gets
        # recited back, and facts may only come from the user's own words (v0.3.1, D-055).
        before = next(
            (
                e
                for e in eps
                if e.id == episode_id - 1
                and e.role == "assistant"
                and e.session_id == user.session_id
                and not e.text.startswith((FORGOTTEN, SUMMARY_PREFIX))
            ),
            None,
        )
        out = ExtractionOutcome(episode_id, "done")

        # 1. scrub (and drop any recalled-memory block a host pasted into the turn)
        u = scrub(self.wake.normalize(strip_injected_memory(user.text)))
        if u.mostly_secret:
            return self._skip(episode_id, "mostly secret material")
        context = scrub(strip_injected_memory(before.text)).text if before else ""

        # 2. gate
        g = self.gate(u.text)
        if not g.extract:
            return self._skip(episode_id, g.reason)

        # rate cap (D-034): over budget, the turn stays pending and drains later
        if not self.limiter.allow():
            return ExtractionOutcome(episode_id, "deferred", "hourly extraction cap reached")

        # 3. extract
        timeout = self.engine.config.llm_timeout_s
        # "Today" is when the turn was said, not when the backlog got to it (D-047).
        said_at = parse_ts(user.ts) or self.clock()
        resp = self.llm.complete_json(
            extraction_system(self._local(said_at)),
            extraction_user_message(u.text, context),
            ExtractionResponse,
            timeout_s=timeout,
        )
        out.llm_calls += 1
        ignore = subject_names(self.engine, [self.engine.self_entity_id()]).get(
            self.engine.self_entity_id(), frozenset()
        )
        candidates = []
        for c in resp.facts:
            if scrub(c.text).redactions:
                continue
            if is_device_action_fact(c.text, u.text):
                log.debug("episode %d: dropped a device action extracted as a fact", episode_id)
                out.dropped += 1
                continue
            if is_ungrounded(c.text, u.text, context, ignore):
                log.debug("episode %d: dropped a fact taken from the assistant's words", episode_id)
                out.ungrounded += 1
                continue
            candidates.append(c)
        if not candidates:
            store.mark_episode(episode_id, 1)
            out.reason = "nothing to extract"
            return out

        # The user may have forgotten this turn while the model was reading it. The store checks
        # again inside each write; checking here keeps its entities from being created too.
        if any(e.text == FORGOTTEN for e in store.get_episodes([episode_id])):
            raise TurnForgottenError(f"episode {episode_id} was forgotten")
        return self.commit_candidates(
            candidates,
            source_episode=episode_id,
            outcome=out,
            said_at=said_at,
            recalled=self.engine.recalled_for(user.text),
        )

    def _skip(self, episode_id: int, reason: str) -> ExtractionOutcome:
        """Gate skip: ``extracted = 2`` with the reason on the episode (a label, never text)."""
        log.debug("episode %d skipped by the gate: %s", episode_id, reason)
        self.engine.store.mark_episode(episode_id, 2, reason=reason)
        return ExtractionOutcome(episode_id, "skipped", reason)

    def _local(self, when: datetime) -> datetime:
        aware = when if when.tzinfo else when.replace(tzinfo=UTC)
        return aware.astimezone(self.tz) if self.tz is not None else aware.astimezone()

    def commit_candidates(
        self,
        candidates: Sequence[ExtractedFact],
        *,
        source_episode: int | None = None,
        outcome: ExtractionOutcome | None = None,
        said_at: datetime | None = None,
        recalled: Sequence[int] = (),
    ) -> ExtractionOutcome:
        """Steps 4–8: compare, decide (one LLM call per batch), commit, rebuild the profile.

        ``recalled``: ids of the facts recalled for this turn; a candidate is also checked
        against them (v0.3.1). Also used by ``HearthEngine.remember`` for direct writes when an
        LLM is configured.
        """
        store = self.engine.store
        out = outcome or ExtractionOutcome(source_episode or 0, "done")
        cfg = self.engine.config
        timeout = cfg.llm_timeout_s
        when = said_at or self.clock()
        self_id = self.engine.self_entity_id()
        names = self.engine.self_names()

        # 4. compare
        # Resolve subjects WITHOUT creating them: a candidate that ends up NONE, gets dropped, or
        # whose batch fails mid-way must not leave a junk entity behind (v0.2 review). Entities
        # are created only when a fact is actually written (ADD/UPDATE below). Any name for the
        # user resolves to the user, and such a fact is worded "The user ..." (v0.3.1, D-055).
        # A fact worded "The user ..." is about the user, whatever subject the model gave it
        # (Qwen files "The user moved to Portland." under "Portland").
        candidates = [
            c.model_copy(update={"subject": SELF_ENTITY})
            if not self.engine.is_self_name(c.subject) and is_about_user(c.text)
            else c
            for c in candidates
        ]
        subjects = [self.engine.resolve_subject(c.subject, _stype(c)) for c in candidates]
        candidates = [
            c.model_copy(update={"text": to_user_subject(c.text, names)}) if sid == self_id else c
            for c, sid in zip(candidates, subjects, strict=True)
        ]
        vectors = self.engine.embedder.embed_passages([c.text for c in candidates])
        existing = [
            self._similar(c.text, vec, sid) if sid is not None else []
            for c, vec, sid in zip(candidates, vectors, subjects, strict=True)
        ]

        # 4b. known facts (v0.3.1 layer 3): a candidate that only restates a current fact, about
        # any subject or recalled for this turn, is NONE without asking the model.
        recalled_facts = [f for f in store.get_facts(list(recalled)) if f.is_current]
        ignores = subject_names(self.engine, [sid for sid in subjects if sid is not None])
        decisions: dict[int, Decision] = {}
        for i, (cand, vec, sid) in enumerate(zip(candidates, vectors, subjects, strict=True)):
            pool = self._known_pool(cand.text, vec, existing[i], recalled_facts)
            vecs = store.get_embeddings([f.id for f in pool if f.id is not None])
            known = restated_by(
                cand.text,
                vec,
                pool,
                vecs,
                threshold=cfg.dedupe_threshold,
                ignore=ignores.get(sid, frozenset()) | ignores.get(self_id, frozenset()),
                names=names,
            )
            if known is not None:
                decisions[i] = Decision(new_index=i, action="NONE", reason="already known")
                out.known += 1
                continue
            # recalled facts close to the candidate go to the decision step too, so a change to
            # one of them can become an UPDATE
            extra = [
                f
                for f in recalled_facts
                if f.id in vecs
                and f not in existing[i]
                and _cos(vec, vecs[f.id or 0]) >= cfg.min_cos
            ]
            existing[i] = [*existing[i], *extra][:6]

        # 5. decide (skip the call when nothing similar exists: everything is an ADD)
        undecided = [i for i in range(len(candidates)) if i not in decisions]
        if any(existing[i] for i in undecided):
            dresp = self.llm.complete_json(
                DECISION_SYSTEM,
                decision_user_message(candidates, existing, undecided),
                DecisionResponse,
                timeout_s=timeout,
            )
            out.llm_calls += 1
            for i, decided in self._validate(dresp.decisions, candidates, existing).items():
                if i in undecided:
                    decisions[i] = decided
        else:
            decisions.update({i: Decision(new_index=i, action="ADD") for i in undecided})

        # 6. commit, each decision in its own transaction
        profile_dirty = False
        about_self: list[tuple[int, str]] = []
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
            durability, expires_at = resolve_expiry(cand, when, self.tz)
            fact = Fact(
                id=None,
                text=" ".join(cand.text.split()),
                subject_id=sid,
                kind=cand.kind,  # type: ignore[arg-type]  # validated against FACT_KINDS
                valid_from=cand.valid_from,
                source_episode=source_episode,
                durability=durability,  # type: ignore[arg-type]  # validated in ExtractedFact
                expires_at=expires_at,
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
            if sid == self_id:
                about_self.append((int(fact.id or 0), fact.text))
                profile_dirty = profile_dirty or cand.kind in _PROFILE_KINDS

        # 7. profile  8. mark done
        if profile_dirty:
            self.engine.rebuild_profile()
        if about_self:
            self.engine.note_self_facts(about_self)  # "The user's name is ..." -> an alias
        if source_episode is not None:
            store.mark_episode(source_episode, 1)
        return out

    def _known_pool(
        self, text: str, vec: Vector, same_subject: Sequence[Fact], recalled: Sequence[Fact]
    ) -> list[Fact]:
        """Current facts a candidate might restate: similar facts about its subject, the most
        similar facts about anything (the model doesn't always pick the same subject), and the
        facts recalled for this turn."""
        store = self.engine.store
        k = self.engine.config.candidate_k
        ids = [fid for fid, _ in store.search_vector(vec, k=k)]
        ids += [fid for fid, _ in store.search_text(text, k=k) if fid not in ids]
        pool = {f.id: f for f in [*same_subject, *recalled] if f.id is not None}
        for f in store.get_facts(ids):
            if f.id is not None and f.is_current:
                pool.setdefault(f.id, f)
        return list(pool.values())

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


def _cos(a: Vector, b: Vector) -> float:
    x, y = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(x @ y) / max(float(np.linalg.norm(x)) * float(np.linalg.norm(y)), 1e-9)


def _stype(c: ExtractedFact) -> str | None:
    return None if c.subject.strip().lower() in ("user", "me", "i") else c.subject_type
