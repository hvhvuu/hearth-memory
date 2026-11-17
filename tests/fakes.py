"""Deterministic test doubles: no downloads, no network, no real LLM."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Fake keys are assembled at runtime so secret scanners (Hermes catalog review, GitHub) never see
# a key-shaped literal in the source. Each still matches the shape hearthmem.scrub looks for.
FAKE_OPENAI = "sk-" + "proj-" + "a1b2c3d4" * 4
FAKE_GITHUB = "gh" + "p_" + "a1b2c3d4e5" * 4
FAKE_SLACK = "xo" + "xb-" + "1234567890-" + "abcdefghij"
FAKE_AWS = "AK" + "IA" + "A1B2C3D4" * 2
FAKE_JWT = ".".join(["ey" + "J" + "a1b2c3d4e5" * 2] * 3)

_WORD = re.compile(r"\w+")
_STOP = frozenset(
    """
    a an the is are was were be been am i me my mine you your it its of to in on at for and or
    do does did what whats who where when how which that this with about
    """.split()
)


def _bucket(token: str, salt: str, dim: int) -> tuple[int, float]:
    h = hashlib.blake2b(f"{salt}:{token}".encode(), digest_size=8).digest()
    idx = int.from_bytes(h[:4], "little") % dim
    sign = 1.0 if h[4] & 1 else -1.0
    return idx, sign


class FakeEmbedder:
    """Hash-based bag-of-words embedder. Similar wording → similar vectors.

    Each (synonym-mapped, lowercase) token hashes into 3 signed dimensions; character trigrams
    add a weaker signal so inflections ("moved"/"moving") land close together. ``synonyms``
    lets a test declare paraphrases ("puppy" → "dog") deterministically.
    """

    def __init__(
        self,
        dim: int = 384,
        *,
        synonyms: Mapping[str, str] | None = None,
        model_name: str | None = None,
    ) -> None:
        self.dim = dim
        self.model_name = model_name or f"fake-hash-{dim}"
        self.synonyms = {k.lower(): v.lower() for k, v in (synonyms or {}).items()}
        self.query_calls = 0
        self.passage_calls = 0
        self._lock = threading.Lock()

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        tokens = [self.synonyms.get(t, t) for t in _WORD.findall(text.lower())]
        tokens = [t for t in tokens if t not in _STOP] or tokens
        for tok in tokens:
            for salt in ("a", "b", "c"):
                i, s = _bucket(tok, salt, self.dim)
                v[i] += s
            padded = f"#{tok}#"
            for j in range(len(padded) - 2):
                i, s = _bucket(padded[j : j + 3], "tri", self.dim)
                v[i] += 0.25 * s
        if not v.any():
            i, s = _bucket(text, "empty", self.dim)
            v[i] = s
        return v / np.linalg.norm(v)

    def warmup(self) -> None:
        """Mirrors FastEmbedEmbedder.warmup (nothing to load)."""
        self.warmed = True

    def embed_query(self, text: str) -> np.ndarray:
        with self._lock:
            self.query_calls += 1
        return self._vec(text)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        with self._lock:
            self.passage_calls += 1
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)


@dataclass
class LLMCall:
    system: str
    user: str
    schema: str


@dataclass
class FakeLLM:
    """Returns canned JSON keyed by a substring of the user message; records every call.

    ``responses`` maps substring → JSON (str or dict). The first key found in the user message
    wins; otherwise ``default`` is returned. ``responder(system, user, schema_name)``, if set,
    is tried first and may return None to fall through (used when a reply needs runtime ids).
    ``delay_s`` simulates a slow model; ``fail_times`` raises LLMError that many times first.
    """

    responses: dict[str, Any] = field(default_factory=dict)
    default: Any = field(default_factory=lambda: {"facts": []})
    responder: Callable[[str, str, str], Any] | None = None
    delay_s: float = 0.0
    fail_times: int = 0
    calls: list[LLMCall] = field(default_factory=list)

    def calls_for(self, schema_name: str) -> list[LLMCall]:
        return [c for c in self.calls if c.schema == schema_name]

    def complete_json(
        self, system: str, user: str, schema: type[Any], *, timeout_s: float = 30
    ) -> Any:
        self.calls.append(
            LLMCall(system=system, user=user, schema=getattr(schema, "__name__", "?"))
        )
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail_times > 0:
            self.fail_times -= 1
            from hearthmem.errors import LLMError

            raise LLMError("fake failure")
        name = getattr(schema, "__name__", "?")
        payload = self.responder(system, user, name) if self.responder else None
        if payload is None:
            payload = self.default
            for key, value in self.responses.items():
                if key in user:
                    payload = value
                    break
        raw = payload if isinstance(payload, str) else json.dumps(payload)
        return schema.model_validate_json(raw)
