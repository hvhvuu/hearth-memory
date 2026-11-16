"""Secret and sensitive-content filters (HANDOFF §10.1 step 1). Runs before any LLM call."""

from __future__ import annotations

import re
from dataclasses import dataclass

REDACTED = "[REDACTED]"

#: Token-shaped secrets, redacted wherever they appear.
_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}"),  # OpenAI / Anthropic style keys
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),  # GitHub tokens
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),  # Slack
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key id
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),  # JWT
    re.compile(r"\b[0-9a-fA-F]{32,}\b"),  # long hex (hashes, keys)
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9+/_-]{40,}={0,2}(?![A-Za-z0-9])"),  # long base64-ish
)

#: "password is hunter2", "my PIN: 1234", "the wifi password = abc" -> keep the label, drop the value.
_LABELLED = re.compile(
    r"(?i)\b(pass(?:word|code|phrase)|pin(?:\s+(?:code|number))?|secret|api[\s_-]?key|"
    r"access[\s_-]?code|security[\s_-]?code|token|code)"
    r"(\s+(?:is|was|=|:)\s*|\s*[:=]\s*)"
    r"(\S+)"
)


@dataclass(frozen=True, slots=True)
class ScrubResult:
    text: str
    redactions: int
    #: Share of the original characters that were redacted (0..1).
    secret_fraction: float

    @property
    def mostly_secret(self) -> bool:
        """True when the turn is mainly secret material; extraction should skip it."""
        return self.secret_fraction >= 0.5


def scrub(text: str) -> ScrubResult:
    """Redact API keys, tokens, and labelled passwords/PINs/codes from ``text``."""
    if not text:
        return ScrubResult(text, 0, 0.0)
    removed = 0
    count = 0

    def _token(m: re.Match[str]) -> str:
        nonlocal removed, count
        removed += len(m.group(0))
        count += 1
        return REDACTED

    def _labelled(m: re.Match[str]) -> str:
        nonlocal removed, count
        value = m.group(3)
        if value == REDACTED:
            return m.group(0)
        # Generic labels ("the code is ready") only count when the value looks like a code.
        if m.group(1).lower() in ("code", "token") and not any(c.isdigit() for c in value):
            return m.group(0)
        removed += len(value)
        count += 1
        return f"{m.group(1)}{m.group(2)}{REDACTED}"

    out = text
    for pat in _TOKEN_PATTERNS:
        out = pat.sub(_token, out)
    out = _LABELLED.sub(_labelled, out)
    return ScrubResult(out, count, min(1.0, removed / max(1, len(text))))
