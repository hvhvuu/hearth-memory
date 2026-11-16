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
