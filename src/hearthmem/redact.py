"""Which logged turns still carry the text of a forgotten fact (v0.3.2, D-056).

Forgetting a fact redacts the turn it came from. The same words can sit in other turns too: a
reply that recited the fact, or the user saying it again. This module decides which, in code,
with no model call:

* **Any turn** matches when it states the fact word for word, read from the speaker's side: "I'm
  from Seattle" and "You're from Seattle" both say "The user is from Seattle.".
* **A user turn** otherwise matches only when it has *all* of the fact's distinctive words, and
  the fact has at least two. User turns are where facts come from, so this is strict.
* **A reply or a summary** is never a source of facts, so this leans towards redacting too much:
  every name in the fact is enough, or two thirds of its words if it has no names. It stays
  away from a turn about someone else ("your sister ..." for a fact about a brother) or about
  another number ("level 5" for "level 3").

Distinctive words are names, numbers and content words, without stop words, filler verbs and the
user's own names. A fact with fewer than two is reported, not guessed at.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field

from .text import ROLE_WORDS, STOPWORDS

#: A user turn is matched on words alone only when the fact has at least this many.
MIN_WORDS = 2

_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_SENTENCE_END = re.compile(r"[.!?:;]\s*$")
_ORDINAL = re.compile(r"^(\d+)(?:st|nd|rd|th)$")
#: "first", "second" and "one" are left out: they are mostly not numbers ("one of them").
_NUMBER_WORDS = {
    word: str(n)
    for n, words in enumerate(
        (
            "two",
            "three third",
            "four fourth",
            "five fifth",
            "six sixth",
            "seven seventh",
            "eight eighth",
            "nine ninth",
            "ten tenth",
            "eleven eleventh",
            "twelve twelfth",
        ),
        start=2,
    )
    for word in words.split()
}
#: Words that say little about which fact this is: the sentence frame extraction writes, and
#: verbs a restatement is free to change ("lives in" / "is based in", "likes" / "loves").
_FILLER = frozenset(
    """
    user assistant jarvis name nickname call go live work like love prefer enjoy favorite
    favourite want use make get keep say tell ask think feel remember one new also still
    currently usually really always never lot thing way time day week month year last next
    """.split()
)
#: Capitalized, but not somebody's or some place's name.
_NOT_NAMES = frozenset(
    """
    monday tuesday wednesday thursday friday saturday sunday january february march april may
    june july august september october november december tv ac pc ok am pm
    """.split()
)
_ENDINGS = {"m": "am", "re": "are", "ve": "have", "ll": "will", "d": "would"}
_BE = frozenset({"am", "is", "are", "be"})
_ARTICLES = frozenset({"the", "a", "an"})
_FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself"})
_SECOND_PERSON = frozenset({"you", "your", "yours", "yourself"})


def _stem(word: str) -> str:
    """Just enough stemming for "hike", "hikes" and "hiking" to be one word."""
    if not word.isalpha() or len(word) < 3:
        return word
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[: -len(suffix)]
            break
    if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]
    if len(word) > 2 and word[-1] == "e":
        word = word[:-1]
    return word[:-1] + "i" if word[-1] == "y" else word


def _canonical(word: str) -> str:
    """One form per word: "3rd" and "three" -> "3", "mom's" -> "mother", "hiking" -> "hik"."""
    word = word.lower().removesuffix("'s")
    m = _ORDINAL.match(word)
    if m is not None:
        return m.group(1)
    if word in _NUMBER_WORDS:
        return _NUMBER_WORDS[word]
    return ROLE_WORDS.get(word) or ROLE_WORDS.get(word.removesuffix("s")) or _stem(word)


_FILLER_STEMS = frozenset(_stem(w) for w in _FILLER)
_ROLES = frozenset(ROLE_WORDS.values())


def _expand(word: str) -> list[str]:
    """Lowercase words with contractions opened: "I'm" -> i am, "don't" -> do not."""
    word = word.lower()
    if word.endswith("n't"):
        return [word[:-3], "not"]
    head, _, tail = word.partition("'")
    if tail in _ENDINGS:
        return [head, _ENDINGS[tail]]
    return [head] if tail == "s" else [word.replace("'", "")]


def _sequence(text: str, me: frozenset[str] = frozenset()) -> tuple[str, ...]:
    """The words in order, with ``me`` (the speaker's words for the user) read as "user" and
    articles and forms of "be" evened out, so the same statement is the same sequence."""
    out: list[str] = []
    for m in _TOKEN.finditer(text.replace("\u2019", "'")):
        for word in _expand(m.group(0)):
            if word in _ARTICLES or not word:
                continue
            if word in me:
                out.append("user")
            elif word in _BE:
                out.append("be")
            else:
                out.append("have" if word == "has" else _canonical(word))
    return tuple(out)


def _contains(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    n = len(needle)
    return any(tuple(haystack[i : i + n]) == tuple(needle) for i in range(len(haystack) - n + 1))


@dataclass(frozen=True, slots=True)
class FactWords:
    """What to look for to find one fact's text in a turn."""

    names: tuple[tuple[str, ...], ...]  # lowercase; words of one name together
    content: frozenset[str]  # canonical: numbers and content words
    sequence: tuple[str, ...]
    #: the only name belongs to a person or pet, so it identifies the fact on its own
    about_someone: bool = False

    @property
    def count(self) -> int:
        return len({w for name in self.names for w in name} | self.content)

    @property
    def thin(self) -> bool:
        """Too few distinctive words to match a user turn on words alone."""
        return self.count < MIN_WORDS


def fact_words(
    text: str,
    own_names: Iterable[str] = (),
    someone: Collection[str] = (),
) -> FactWords:
    """``own_names``: what the user is called (never distinctive). ``someone``: lowercase words
    of the names of people and pets Hearth knows, which are names even at the start of a fact."""
    own = {w.lower() for n in own_names for w in _TOKEN.findall(n)}
    clean = text.replace("\u2019", "'")
    names: list[list[str]] = []
    content: set[str] = set()
    end = -1  # where the previous name word ended, to join "Boulder Community Hospital"
    for m in _TOKEN.finditer(clean):
        raw = m.group(0)
        word = raw.lower().removesuffix("'s")
        canon = _canonical(word)
        if (
            word in STOPWORDS
            or word in own
            or canon in _FILLER_STEMS
            or (len(word) == 1 and not word.isdigit())
        ):
            continue
        starts = m.start() == 0 or _SENTENCE_END.search(clean[: m.start()]) is not None
        is_name = (
            raw[0].isupper()
            and word not in _NOT_NAMES
            and word not in ROLE_WORDS
            and (not starts or word in someone)
        )
        if not is_name:
            content.add(canon)
            continue
        if names and end >= 0 and clean[end : m.start()].isspace():
            names[-1].append(word)
        else:
            names.append([word])
        end = m.end()
    sequence = _sequence(clean)
    for own_name in sorted(own_names, key=len, reverse=True):  # "Ishaan is from ..."
        lead = _sequence(own_name)
        if lead and sequence[: len(lead)] == lead:
            sequence = ("user", *sequence[len(lead) :])
            break
    return FactWords(
        names=tuple(tuple(n) for n in names),
        content=frozenset(content),
        sequence=sequence,
        about_someone=len(names) == 1 and any(w in someone for w in names[0]),
    )


@dataclass(slots=True)
class Turn:
    """One logged turn, tokenized once and compared with every forgotten fact."""

    text: str
    is_user: bool
    words: set[str] = field(init=False)  # lowercase, as said
    capitalized: set[str] = field(init=False)
    canonical: set[str] = field(init=False)
    sequence: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        raw = [m.group(0) for m in _TOKEN.finditer(self.text.replace("\u2019", "'"))]
        bare = [w.removesuffix("'s").removesuffix("'S") for w in raw]
        self.words = {w.lower() for w in bare}
        self.capitalized = {w.lower() for w in bare if w[0].isupper()}
        self.canonical = {_canonical(w) for w in bare}
        self.sequence = _sequence(self.text, _FIRST_PERSON if self.is_user else _SECOND_PERSON)

    def states(self, fact: FactWords) -> bool:
        """The fact word for word, from the speaker's side."""
        return len(fact.sequence) >= 3 and _contains(self.sequence, fact.sequence)

    def shares_a_word(self, fact: FactWords) -> bool:
        return bool(fact.content & self.canonical) or any(
            w in self.words for name in fact.names for w in name
        )

    def repeats(self, fact: FactWords) -> bool:
        """Does this turn carry the fact's text? See the module docstring for the rules."""
        if self.states(fact):
            return True
        if not fact.count:
            return False
        everything = fact.content <= self.canonical and all(
            w in self.words for name in fact.names for w in name
        )
        if self.is_user:
            return everything and not fact.thin
        if everything and not fact.thin:
            return True
        if fact.names:
            if not all(self._named(name) for name in fact.names):
                return False
            return len(fact.names) > 1 or fact.about_someone or not self._about_other(fact)
        found = len(fact.content & self.canonical)
        return found * 3 >= len(fact.content) * 2 and not self._about_other(fact)

    def _named(self, name: tuple[str, ...]) -> bool:
        """The name as a name (capitalized: the pet Biscuit, not "bake the biscuits"). A first
        name stands for a two-word name; a longer one needs two thirds of its words."""
        if len(name) <= 2:
            return name[0] in self.capitalized
        return sum(w in self.capitalized for w in name) * 3 >= len(name) * 2

    def _about_other(self, fact: FactWords) -> bool:
        """It names other people or pets, or other numbers, and none of the fact's."""
        for kind in (_ROLES, None):
            theirs = {w for w in self.canonical if (w in kind if kind else w.isdigit())}
            ours = {w for w in fact.content if (w in kind if kind else w.isdigit())}
            if ours and theirs and not ours & theirs:
                return True
        return False
