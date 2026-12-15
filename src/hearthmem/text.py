"""Utterance normalization shared by the read path (recall) and the write path (extraction gate),
so the two can't drift apart (v0.2 review, must-fix 1)."""

from __future__ import annotations

import re
from collections.abc import Sequence


class WakePhrases:
    """Strips a leading wake phrase ("Hey Jarvis, ...") and knows the wake words themselves, so
    a vocative "Jarvis" isn't mistaken for a person's name."""

    def __init__(self, phrases: Sequence[str]) -> None:
        cleaned = sorted((" ".join(p.split()) for p in phrases if p.strip()), key=len, reverse=True)
        self.words = frozenset(w.lower() for p in cleaned for w in p.split())
        self._leading = (
            re.compile(
                r"^\s*(?:"
                + "|".join(r"\s+".join(map(re.escape, p.split())) for p in cleaned)
                + r")\b[\s,.!?:;\-]*",
                re.IGNORECASE,
            )
            if cleaned
            else None
        )

    def normalize(self, text: str) -> str:
        """Collapse whitespace and strip one leading wake phrase."""
        out = " ".join(text.split())
        if self._leading is not None:
            out = self._leading.sub("", out, count=1)
        return out.strip()


#: People and pets, each mapped to one canonical word ("mom" and "mother" are the same role).
#: Shared by consolidation's dedupe guard ("brother" vs "sister" never merge) and the graph
#: hop (a query that says "my brother" may follow a relationship fact about the brother).
_ROLE_GROUPS = {
    "mother": "mom mum mommy mother",
    "father": "dad daddy father",
    "parent": "parent parents",
    "brother": "brother",
    "sister": "sister",
    "sibling": "sibling siblings",
    "son": "son",
    "daughter": "daughter",
    "child": "kid kids child children baby",
    "wife": "wife",
    "husband": "husband",
    "partner": "partner spouse",
    "girlfriend": "girlfriend",
    "boyfriend": "boyfriend",
    "fiance": "fiance fiancee",
    "grandmother": "grandma grandmother granny",
    "grandfather": "grandpa grandfather",
    "aunt": "aunt",
    "uncle": "uncle",
    "cousin": "cousin",
    "niece": "niece",
    "nephew": "nephew",
    "friend": "friend",
    "roommate": "roommate",
    "neighbor": "neighbor neighbour",
    "boss": "boss manager",
    "coworker": "coworker colleague",
    "doctor": "doctor",
    "dentist": "dentist",
    "therapist": "therapist",
    "teacher": "teacher",
    "vet": "vet veterinarian",
    "dog": "dog puppy pup",
    "cat": "cat kitten",
    "pet": "pet",
    "horse": "horse",
    "bird": "bird",
    "fish": "fish",
}
ROLE_WORDS: dict[str, str] = {w: canon for canon, ws in _ROLE_GROUPS.items() for w in ws.split()}
_ROLE_TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def role_words(text: str) -> set[str]:
    """Canonical people and pet words in ``text`` ("my mom's dog" -> {"mother", "dog"})."""
    out: set[str] = set()
    for m in _ROLE_TOKEN.finditer(text):
        word = m.group(0).lower().removesuffix("'s").removesuffix("s'")
        canon = ROLE_WORDS.get(word) or ROLE_WORDS.get(word.removesuffix("s"))
        if canon:
            out.add(canon)
    return out
