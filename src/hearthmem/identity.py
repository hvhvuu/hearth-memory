"""The user's own entity (v0.3.1, D-055): "user", "the user", "me" and the owner's names are one.

Names for the user come from three places: ``Config.owner_names``, the aliases stored on the
``user`` entity, and the user's own facts, only when the fact starts with the user and states
their name ("The user's name is Ishaan", "The user goes by Ish", "The user wants to be called
Ish"). The store keeps which facts taught each learned name, so ``hearth names --remove`` and
forgetting the fact can take it back. Any of them, used as a subject, resolves to the ``user``
entity; a fact that starts with one is stored as "The user ..."; and dedupe ignores them when it
compares two facts.

:func:`plan_self_repair` finds the damage done before this existed: entities named after the user
(the live case was "Ishaan", holding copies of facts about "user"), which
:meth:`HearthEngine.repair_self_entity` folds back into ``user`` after backing the file up. It
folds on its own only what is clearly the user: a person entity whose every fact is worded about
the user or restates one. Anything else is held for ``hearth repair --fold``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .consolidate import restatement_blocker
from .models import Entity, Fact, norm_name
from .text import ROLE_WORDS

if TYPE_CHECKING:
    from .engine import HearthEngine

#: Words that mean the primary user when they are a subject or an entity name.
SELF_WORDS = frozenset({"user", "the user", "me", "myself", "i", "self", "the user s"})

#: A name: one to three capitalized words ("Ish", "Ishaan", "Ishaan Verma").
_NAME = r"([A-Z][\w'\-]*(?:\s+[A-Z][\w'\-]*){0,2})"
#: Facts that state the user's name. Each starts with the user as the subject; a name mentioned
#: anywhere else ("The user's sister wants people to call her Priya") is someone else's. Prefixes
#: are case-insensitive; the name must be capitalized.
_WANTS = r"(?:wants|would\s+like|likes|prefers|asked|asks)"
_NAME_FACTS = (
    # The user's (first/full/preferred ...) name is X
    re.compile(
        r"^(?i:(?:the\s+)?user(?:'s)?\s+(?:(?:first|full|real|given|preferred|legal)\s+)?"
        r"(?:name|nickname)\s+is\s+)" + _NAME
    ),
    # The user goes by X / is called X / is named X
    re.compile(r"^(?i:(?:the\s+)?user\s+(?:is\s+(?:called|named)|goes\s+by)\s+)" + _NAME),
    # The user wants to be called X
    re.compile(r"^(?i:(?:the\s+)?user\s+" + _WANTS + r"\s+to\s+be\s+called\s+)" + _NAME),
    # The user wants the assistant to call the user (them/him/her) X
    re.compile(
        r"^(?i:(?:the\s+)?user\s+" + _WANTS + r"\s+(?:the\s+assistant|you|everyone|people)\s+"
        r"to\s+call\s+(?:the\s+user|them|him|her)\s+)" + _NAME
    ),
)


def self_name_in(text: str) -> str | None:
    """The name a fact about the user says they go by, or None."""
    clean = " ".join(text.split())
    if not is_about_user(clean):
        return None
    for pat in _NAME_FACTS:
        m = pat.match(clean)
        if m is not None:
            name = m.group(1).strip(" .,'\"")
            if name and norm_name(name) not in SELF_WORDS:
                return name
            return None
    return None


def stated_self_name(text: str) -> str | None:
    """X in "The user's (first/full/preferred ...) name is X.", or None. The one shape trusted
    to teach a name even when the fact is filed under an entity called X: that is exactly how
    v0.3.0 stored it live ("The user's name is Ishaan." under "Ishaan", review round 2)."""
    clean = " ".join(text.split())
    if not is_about_user(clean):
        return None
    m = _NAME_FACTS[0].match(clean)
    if m is None:
        return None
    name = m.group(1).strip(" .,'\"")
    return name if name and norm_name(name) not in SELF_WORDS else None


def learned_self_names(texts: Iterable[str]) -> list[str]:
    """Names the user goes by, from the text of facts about the user."""
    out: list[str] = []
    for text in texts:
        name = self_name_in(text)
        if name and name not in out:
            out.append(name)
    return out


_USER_SUBJECT = re.compile(r"^(?:the\s+)?user\b(?!'s)", re.IGNORECASE)
_USERS = re.compile(r"^(?:the\s+)?user's\s+((?:[\w'-]+\s+){0,2}[\w'-]+)", re.IGNORECASE)


def is_about_user(text: str) -> bool:
    """A fact worded about the user, whatever subject the model gave it (v0.3.1, D-055):
    "The user moved to Portland." (Qwen says subject "Portland"), "The user's name is Ishaan."
    (subject "Ishaan"), "The user's favorite band is Radiohead.". Never "The user's sister
    ...", "The user's dog ..." or "The user's coworker ...": those are about someone else, and
    are checked first, before anything else could read a name in them as the user's."""
    clean = " ".join(text.split())
    m = _USERS.match(clean)
    if m is not None:
        words = [w.lower().removesuffix("'s") for w in m.group(1).split()]
        return not any(w in ROLE_WORDS or w.removesuffix("s") in ROLE_WORDS for w in words)
    return _USER_SUBJECT.match(clean) is not None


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


_USERS_OWN = re.compile(r"^(?:the\s+)?user's\s+(.+)$", re.IGNORECASE)
#: What follows a possession when the sentence is about it: a verb ("is", "has", "sits").
_VERB = re.compile(r"(?:is|are|was|were|has|have|had|can|will|does|did|[a-z]+(?:s|ed))\b")


def is_about_possession(text: str, names: Iterable[str]) -> bool:
    """ "The user's soundbar is linked to the TV." for the entity ``soundbar``: about the thing
    itself, so it is filed where it belongs. Not "The user is from Seattle." under Seattle, "The
    user's Seattle apartment ..." (about an apartment), or the user's name."""
    m = _USERS_OWN.match(" ".join(text.split()))
    if m is None or self_name_in(text) is not None:
        return False
    rest = m.group(1)
    for name in names:
        owned = re.match(re.escape(name) + r"(?:'s\b|\s+|[.,]|$)", rest, re.IGNORECASE)
        if owned is None:
            continue
        after = rest[owned.end() :]
        if owned.group(0).endswith("'s") or not after or _VERB.match(after):
            return True
    return False


# ---------------------------------------------------------------------------- repair
#: Entity types that can be the user. A pet, place, org or device that shares a name never is.
FOLDABLE_TYPES = frozenset({"person", "self"})


def _is_person(ent: Entity) -> bool:
    return ent.type in FOLDABLE_TYPES or norm_name(ent.name) in SELF_WORDS


@dataclass(slots=True)
class SelfRepairReport:
    """What :meth:`HearthEngine.repair_self_entity` did, or would do. Ids, names and counts."""

    dry_run: bool = False
    #: names of the user learned (or, in a dry run, that would be learned) from facts: fact ids
    learned: dict[str, list[int]] = field(default_factory=dict)
    entities: list[int] = field(default_factory=list)  # entity ids folded into "user"
    #: per folded entity: {"id", "name", "type", "facts"}
    folds: list[dict[str, Any]] = field(default_factory=list)
    #: entities that share a name with the user but were left alone: also "reason"
    held: list[dict[str, Any]] = field(default_factory=list)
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


def plan_self_repair(
    engine: HearthEngine,
    *,
    extra_names: Iterable[str] = (),
    fold: Iterable[int] = (),
) -> SelfRepairReport:
    """Read-only plan: which entities are really the user, and which of their facts restate a
    fact already stored about the user (those are merged into it; the rest just move).

    ``extra_names`` are names not stored yet (a dry run plans with the names a real run would
    learn first). An entity named after the user is folded on its own only if it is a person,
    and every current fact under it is worded about the user or restates a fact about the user;
    one with no facts only if no relation names it. Anything else is held, and so is any other
    entity holding facts worded about the user, unless they are about that entity as something
    the user owns ("The user's soundbar ..." under ``soundbar``). A held person is folded if its id is in
    ``fold`` (the owner chose it with ``hearth repair --fold``); a pet, place, org, device or
    thing never is."""
    store = engine.store
    self_id = engine.self_entity_id()
    names = list(dict.fromkeys([*engine.self_names(), *extra_names]))
    keys = {norm_name(n) for n in names} | SELF_WORDS
    forced = {int(i) for i in fold}
    report = SelfRepairReport()
    ents = {int(e.id): e for e in store.all_entities() if e.id is not None and e.id != self_id}
    named = {
        eid for eid, e in ents.items() if any(norm_name(n) in keys for n in (e.name, *e.aliases))
    }
    # other entities holding facts worded about the user (v0.3.0 filed them by the model's
    # subject): shown, never folded on their own. Facts about a possession, filed under that
    # possession, are where they belong (v0.3.2).
    worded = {
        f.subject_id
        for f in store.all_facts(current_only=True)
        if f.subject_id in ents
        and f.subject_id not in named
        and is_about_user(f.text)
        and (
            f.subject_id in forced
            or not is_about_possession(
                f.text, (ents[f.subject_id].name, *ents[f.subject_id].aliases)
            )
        )
    }
    # A pet, place or thing that shares the user's name, with no facts in any state and no
    # relations, is an empty leftover: nothing to review, so it isn't reported (v0.3.2).
    related = {
        i for rel in store.all_relations(current_only=False) for i in (rel.src_id, rel.dst_id)
    }
    named -= {
        eid
        for eid in named
        if not _is_person(ents[eid]) and eid not in related and not store.timeline(eid)
    }
    cands = [ents[i] for i in sorted(named | worded)]
    if not cands:
        return report
    facts = store.current_facts_for([int(e.id or 0) for e in cands])
    merges = _plan_restatements(engine, facts, names)
    restates = {old for old, _ in merges}
    linked = {i for rel in store.all_relations() for i in (rel.src_id, rel.dst_id)}
    fold_ids: list[int] = []
    for ent in cands:
        eid = int(ent.id or 0)
        mine = [f for f in facts if f.subject_id == eid]
        info = {"id": eid, "name": ent.name, "type": ent.type, "facts": len(mine)}
        person = _is_person(ent)
        reason = None
        if not person:
            reason = f"it is a {ent.type}, not a person"
            if eid not in named:
                reason += ", but it holds facts worded about the user"
        elif eid not in named:
            reason = "it holds facts worded about the user, but its name isn't known as the user's"
        elif any(not is_about_user(f.text) and f.id not in restates for f in mine):
            reason = "it has facts not worded about the user"
        elif not mine and eid in linked:
            reason = "it is linked to other entities but has no facts about the user"
        if reason is not None and (eid not in forced or not person):
            report.held.append({**info, "reason": reason, "foldable": person})
            continue
        report.folds.append(info)
        fold_ids.append(eid)
    report.entities = fold_ids
    report.facts_moved = sum(f["facts"] for f in report.folds)
    folded = set(fold_ids)
    by_id = {f.id: f for f in facts}
    report.merges = [(old, keep) for old, keep in merges if by_id[old].subject_id in folded]
    return report


def _plan_restatements(
    engine: HearthEngine, moved: list[Fact], names: list[str]
) -> list[tuple[int, int]]:
    """(fact, kept fact about the user) for each of ``moved`` that only restates one."""
    store = engine.store
    if not moved:
        return []
    own = store.facts_about(engine.self_entity_id(), current_only=True)
    own_vecs = store.get_embeddings([f.id for f in own if f.id is not None])
    own = [f for f in own if f.id in own_vecs]
    if not own:
        return []
    ignore = name_tokens(names)
    by_text = {comparable(to_user_subject(f.text, names)): f for f in own}
    mat = np.asarray([own_vecs[f.id or 0] for f in own], dtype=np.float32)
    mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    texts = [to_user_subject(f.text, names) for f in moved]
    vecs = np.asarray(engine.embedder.embed_passages(texts), dtype=np.float32)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    threshold = engine.config.dedupe_threshold
    out: list[tuple[int, int]] = []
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
            out.append((fact.id, keep.id))
    return out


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
