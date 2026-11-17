"""Seed Hearth from Hermes's built-in memory files (``hearth import-hermes``).

Hermes keeps ``<hermes_home>/memories/USER.md`` and ``MEMORY.md``. Entries are joined by
``"\\n§\\n"`` and may span several lines (Hermes ``tools/memory_tool_store.py``; see D-005).
Files without ``§`` are read one entry per line, as the spec describes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

ENTRY_DELIMITER = "§"
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")


@dataclass(frozen=True, slots=True)
class HermesEntry:
    text: str
    target: str  # "user" (USER.md) or "memory" (MEMORY.md)


def find_hermes_files(hermes_home: Path) -> dict[str, Path]:
    """Locate USER.md / MEMORY.md under ``hermes_home/memories`` (preferred) or ``hermes_home``."""
    found: dict[str, Path] = {}
    for target, name in (("user", "USER.md"), ("memory", "MEMORY.md")):
        for base in (hermes_home / "memories", hermes_home):
            p = base / name
            if p.is_file():
                found[target] = p
                break
    return found


def parse_entries(raw: str) -> list[str]:
    """Split a Hermes memory file into clean, single-line entries."""
    raw = raw.lstrip("\ufeff")
    if ENTRY_DELIMITER in raw:
        chunks = [c for c in re.split(r"\n?\s*§\s*\n?", raw)]
    else:
        chunks = raw.splitlines()
    out: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        lines = [ln for ln in chunk.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        text = " ".join(_BULLET.sub("", ln).strip() for ln in lines)
        text = " ".join(text.split())
        if len(text) < 3 or text.lower() in seen:
            continue
        seen.add(text.lower())
        out.append(text)
    return out


def read_hermes_memory(hermes_home: Path) -> list[HermesEntry]:
    entries: list[HermesEntry] = []
    for target, path in find_hermes_files(hermes_home).items():
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        entries.extend(HermesEntry(e, target) for e in parse_entries(text))
    return entries
