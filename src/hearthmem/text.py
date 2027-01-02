"""Utterance normalization shared by the read path (recall) and the write path (extraction gate),
so the two can't drift apart (v0.2 review, must-fix 1)."""

from __future__ import annotations

import re
from collections.abc import Sequence

# Small English stopword list for the FTS sanitizer and for forget's matching.
# Content words are kept on purpose.
STOPWORDS = frozenset(
    """
    a about above after again all am an and any are as at be been before being below between
    both but by can could did do does doing down during each few for from further had has have
    having he her here hers herself him himself his how i if in into is it its itself just know
    let me more most my myself no nor not now of off on once only or other our ours ourselves out
    over own please same she should so some such tell than that the their theirs them themselves
    then there these they this those through to too under until up very was we were what when
    where which while who whom why will with would you your yours yourself yourselves s t d ll m
    re ve don doesn didn isn aren wasn weren won wouldn shouldn couldn whats
    """.split()
)

#: First line of the block ``recall`` returns for the prompt (``retrieve.format_block``).
RECALL_HEADER = "Relevant memories about the user (most relevant first):"
#: First line of the core profile (``HearthEngine.profile_text``), the system-prompt block.
PROFILE_HEADER = "What you know about the user:"

# ---------------------------------------------------------------- injected memory (v0.3.1, D-055)
#: Hermes fences prefetched recall as ``<memory-context>[System note: ...] ... </memory-context>``
#: (``agent/memory_context.py``, v0.23.2). An unterminated fence runs to the end of the text.
_FENCED = re.compile(r"<\s*memory-context\s*>[\s\S]*?(?:<\s*/\s*memory-context\s*>|\Z)", re.I)
_FENCE_TAG = re.compile(r"<\s*/?\s*memory-context\s*>", re.I)
_SYSTEM_NOTE = re.compile(
    r"\[System note:\s*The following is recalled memory context[^\]]*\]\s*", re.I
)
#: Hearth's own blocks, as another host might paste them into a turn: the header line and the
#: "- fact" lines under it.
_HEARTH_BLOCK = re.compile(
    r"^[ \t]*(?:" + re.escape(RECALL_HEADER) + "|" + re.escape(PROFILE_HEADER) + r")[ \t]*$"
    r"(?:\n[ \t]*-[ \t][^\n]*)*",
    re.I | re.M,
)


def strip_injected_memory(text: str) -> str:
    """``text`` without any recalled-memory block a host added to it: Hermes's
    ``<memory-context>`` fence (with its system note), and Hearth's own recall and profile
    blocks. What's left is what the person actually said. Facts may only come from that."""
    if not text:
        return text
    out = _FENCED.sub("\n", text)
    out = _SYSTEM_NOTE.sub("", out)
    out = _FENCE_TAG.sub("", out)
    out = _HEARTH_BLOCK.sub("", out)
    if out == text:
        return text
    return re.sub(r"\n{3,}", "\n\n", out).strip()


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
