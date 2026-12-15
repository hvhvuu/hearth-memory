"""The user's own entity (v0.3.1, D-055): "user", "the user", "me" and the owner's names are one.

Names for the user come from three places: ``Config.owner_names``, the aliases stored on the
``user`` entity, and the user's own facts ("The user's name is Ishaan", "The user wants to be
called Ish"). Any of them, used as a subject, resolves to the ``user`` entity; a fact that starts
with one is stored as "The user ..."; and dedupe ignores them when it compares two facts.

:func:`plan_self_repair` finds the damage done before this existed: entities named after the user
(the live case was "Ishaan", holding word-for-word copies of facts about "user"), which
:meth:`HearthEngine.repair_self_entity` folds back into ``user`` after backing the file up.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .consolidate import restatement_blocker
from .models import Fact, norm_name
from .text import ROLE_WORDS

if TYPE_CHECKING:
    from .engine import HearthEngine

#: Words that mean the primary user when they are a subject or an entity name.
SELF_WORDS = frozenset({"user", "the user", "me", "myself", "i", "self", "the user s"})

#: A name: one to three capitalized words ("Ish", "Ishaan", "Ishaan Verma").
_NAME = r"([A-Z][\w'\-]*(?:\s+[A-Z][\w'\-]*){0,2})"
#: Facts that state the user's name. Prefixes are case-insensitive; the name must be capitalized.
_NAME_FACTS = (
    re.compile(
        r"^(?i:(?:the\s+)?user(?:'s)?\s+(?:(?:first|full|real|given|preferred)\s+)?"
        r"(?:name|nickname)\s+is\s+)" + _NAME
    ),
    re.compile(
        r"^(?i:(?:the\s+)?user\s+(?:is\s+(?:called|named)|goes\s+by|(?:wants|likes|prefers|"
        r"asked)\s+(?:the\s+assistant\s+)?to\s+(?:be\s+)?call(?:ed)?(?:\s+(?:them|him|her))?\s+))"
        + _NAME
    ),
    re.compile(r"(?i:\bcall\s+(?:the\s+user|them|him|her)\s+)" + _NAME),
)


def learned_self_names(texts: Iterable[str]) -> list[str]:
    """Names the user goes by, from the text of facts about the user."""
    out: list[str] = []
    for text in texts:
        clean = " ".join(text.split())
        for pat in _NAME_FACTS:
            m = pat.search(clean)
            if m is None:
                continue
            name = m.group(1).strip(" .,'\"")
            if name and norm_name(name) not in SELF_WORDS and name not in out:
                out.append(name)
            break
    return out


_USER_SUBJECT = re.compile(r"^(?:the\s+)?user\b(?!'s)", re.IGNORECASE)
_USERS = re.compile(r"^(?:the\s+)?user's\s+((?:[\w'-]+\s+){0,2}[\w'-]+)", re.IGNORECASE)


def is_about_user(text: str) -> bool:
    """A fact worded about the user, whatever subject the model gave it (v0.3.1, D-055):
    "The user moved to Portland." (Qwen says subject "Portland"), "The user's name is Ishaan."
    (subject "Ishaan"), "The user's favorite band is Radiohead.". Not "The user's sister Priya
    lives in Denver.": that one is about the sister, filed under her name."""
    clean = " ".join(text.split())
    if _USER_SUBJECT.match(clean) or learned_self_names([clean]):
        return True
    m = _USERS.match(clean)
    if m is None:
        return False
    words = [w.lower().removesuffix("'s") for w in m.group(1).split()]
    return not any(w in ROLE_WORDS or w.removesuffix("s") in ROLE_WORDS for w in words)


def name_tokens(names: Iterable[str]) -> frozenset[str]:
    """Lowercase words of the user's names, plus "user": what dedupe ignores in a fact about
    the user ("Ishaan is from Seattle" and "The user is from Seattle" name the same person)."""
    out = {"user"}
    for name in names:
        out.update(norm_name(name).split())
    return frozenset(out)


def to_user_subject(text: str, names: Iterable[str]) -> str:
    """ "Ishaan is from Seattle." -> "The user is from Seattle." when ``Ishaan`` is one of the
    user's names (longest name first; only at the start, so "The user's name is Ishaan" stays)."""
    clean = " ".join(text.split())
    for name in sorted({n for n in names if n}, key=len, reverse=True):
        m = re.match(re.escape(name) + r"(?:'s\b|\b)", clean, re.IGNORECASE)
        if m is None:
            continue
        rest = clean[m.end() :]
        possessive = m.group(0).lower().endswith("'s")
        if re.match(r"\s+(?:is|'s)\s+" + re.escape(name) + r"\b", rest, re.IGNORECASE):
            return clean  # "Ishaan is Ishaan": leave it to the restatement check
        return ("The user's" if possessive else "The user") + rest
    return clean


def comparable(text: str) -> str:
    """Lowercase words only: "The user is from Seattle." == "the user is from seattle"."""
    return norm_name(text)


# ---------------------------------------------------------------------------- repair
@dataclass(slots=True)
class SelfRepairReport:
    """What :meth:`HearthEngine.repair_self_entity` did, or would do. Ids and counts only."""

    dry_run: bool = False
    entities: list[int] = field(default_factory=list)  # entity ids folded into "user"
    facts_moved: int = 0  # current facts re-pointed at "user"
    merges: list[tuple[int, int]] = field(default_factory=list)  # (duplicate id, kept id)
    backup: str | None = None

    @property
    def changed(self) -> bool:
        return bool(self.entities)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["merges"] = [list(p) for p in self.merges]
        return out


def plan_self_repair(engine: HearthEngine) -> SelfRepairReport:
    """Read-only plan: which entities are really the user, and which of their facts restate a
    fact already stored about the user (those are merged into it; the rest just move)."""
    store = engine.store
    self_id = engine.self_entity_id()
    names = engine.self_names()
    keys = {norm_name(n) for n in names} | SELF_WORDS
    report = SelfRepairReport()
    dups = [
        e
        for e in store.all_entities()
        if e.id is not None
        and e.id != self_id
        and any(norm_name(n) in keys for n in (e.name, *e.aliases))
    ]
    if not dups:
        return report
    report.entities = [int(e.id) for e in dups if e.id is not None]
    moved = store.current_facts_for(report.entities)
    report.facts_moved = len(moved)
    if not moved:
        return report
    own = store.facts_about(self_id, current_only=True)
    if not own:
        return report
    ignore = name_tokens(names)
    own_vecs = store.get_embeddings([f.id for f in own if f.id is not None])
    own = [f for f in own if f.id in own_vecs]
    if not own:
        return report
    by_text = {comparable(to_user_subject(f.text, names)): f for f in own}
    mat = np.asarray([own_vecs[f.id or 0] for f in own], dtype=np.float32)
    mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    texts = [to_user_subject(f.text, names) for f in moved]
    vecs = np.asarray(engine.embedder.embed_passages(texts), dtype=np.float32)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    threshold = engine.config.dedupe_threshold
    for fact, text, vec in zip(moved, texts, vecs, strict=True):
        keep = by_text.get(comparable(text))
        if keep is None:
            sims = mat @ vec
            for j in np.argsort(-sims):
                if float(sims[j]) < threshold:
                    break
                cand = own[int(j)]
                if restatement_blocker(text, cand, ignore) is None:
                    keep = cand
                    break
        if keep is not None and keep.id is not None and fact.id is not None:
            report.merges.append((fact.id, keep.id))
    return report


def restated_by(
    text: str,
    vec: Any,
    known: Iterable[Fact],
    vectors: dict[int, Any],
    *,
    threshold: float,
    ignore: frozenset[str],
    names: Iterable[str] = (),
) -> Fact | None:
    """The known fact that ``text`` only restates, or None (v0.3.1 layer 3).

    A restatement is the same words once the user's names are read as "the user", or a fact
    at least ``threshold`` similar that adds no name or number, names the same people and pets
    and agrees on negation (the dedupe guards, D-049).
    """
    key = comparable(to_user_subject(text, names))
    best: tuple[float, Fact] | None = None
    v = np.asarray(vec, dtype=np.float32)
    v = v / max(float(np.linalg.norm(v)), 1e-9)
    for fact in known:
        if comparable(to_user_subject(fact.text, names)) == key:
            return fact
        fv = vectors.get(fact.id or -1)
        if fv is None:
            continue
        f = np.asarray(fv, dtype=np.float32)
        sim = float(v @ (f / max(float(np.linalg.norm(f)), 1e-9)))
        if (
            sim >= threshold
            and (best is None or sim > best[0])
            and restatement_blocker(text, fact, ignore) is None
        ):
            best = (sim, fact)
    return best[1] if best else None
