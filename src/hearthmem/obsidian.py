"""One-way export of memory into an Obsidian vault (v0.3, D-051).

``export_obsidian(engine, vault)`` writes one note per entity into ``<vault>/Hearth/``:
front-matter (``hearth: managed``, id, type, aliases), the entity's current facts, its relations
as ``[[links]]``, and a History section (superseded, expired and retracted facts), plus an
``Index.md``.

Safety rules:

- Only ``<vault>/Hearth/`` is ever written. The vault folder itself must already exist.
- A file is overwritten or removed only if its front-matter says ``hearth: managed``. Anything
  else is left alone, even inside ``Hearth/``. To keep a note, delete that line.
- Managed notes for entities that no longer have anything to show are removed, so a forgotten
  fact doesn't live on in the vault.
- Writes are atomic (temp file + rename) and skipped when the content is unchanged.

Nothing is read back: edits made in Obsidian are overwritten by the next export.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .errors import HearthError
from .models import SELF_ENTITY, Entity, Fact, Relation, parse_ts

if TYPE_CHECKING:
    from .engine import HearthEngine

log = logging.getLogger(__name__)

FOLDER = "Hearth"
MARKER = "hearth: managed"
INDEX = "Index"
SELF_NOTE = "Me"
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f\[\]#^]')
_RESERVED = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)
_TYPE_TITLES = {
    "self": "You",
    "person": "People",
    "pet": "Pets",
    "place": "Places",
    "org": "Organizations",
    "thing": "Things",
}


@dataclass(slots=True)
class ExportReport:
    folder: str
    notes: int = 0  # notes in this export, Index included
    written: int = 0  # created or changed
    unchanged: int = 0
    removed: int = 0  # stale managed notes
    skipped: list[str] = field(default_factory=list)  # files without the marker, left alone

    def to_dict(self) -> dict[str, Any]:
        return {
            "folder": self.folder,
            "notes": self.notes,
            "written": self.written,
            "unchanged": self.unchanged,
            "removed": self.removed,
            "skipped": list(self.skipped),
        }


# ---------------------------------------------------------------------------- names + files
def safe_name(name: str) -> str:
    """A file name that works in Obsidian on Windows, macOS and Linux (no extension)."""
    out = _UNSAFE.sub("-", " ".join(name.split())).strip(" .")
    out = out[:100].rstrip(" .") or "unnamed"
    if out.lower() in _RESERVED:
        out += "_"
    return out


def note_names(entities: Iterable[Entity], blocked: Iterable[str] = ()) -> dict[int, str]:
    """Entity id -> note name, unique case-insensitively (Windows and macOS file systems).

    ``blocked``: names already used by the owner's own notes; those entities get the
    ``Name (type id)`` form instead, so their facts still land somewhere."""
    names: dict[int, str] = {}
    taken = {INDEX.lower(), *(b.lower() for b in blocked)}
    for ent in sorted(entities, key=lambda e: e.id or 0):
        if ent.id is None:
            continue
        base = SELF_NOTE if ent.name == SELF_ENTITY else safe_name(ent.name)
        name = base
        if name.lower() in taken:
            name = f"{base} ({ent.type} {ent.id})"
        taken.add(name.lower())
        names[ent.id] = name
    return names


def is_managed(path: Path) -> bool:
    """True if the file's front-matter carries the ``hearth: managed`` marker."""
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            head = fh.read(4096)
    except OSError:
        return False
    if not head.startswith("---"):
        return False
    end = head.find("\n---", 3)
    front = head[3 : end if end >= 0 else len(head)]
    return any(line.strip() == MARKER for line in front.splitlines())


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.hearth-tmp")
    tmp.write_bytes(text.encode("utf-8"))
    tmp.replace(path)


# ---------------------------------------------------------------------------- rendering
def _yaml_str(value: str) -> str:
    """A double-quoted YAML scalar (JSON string escaping is valid YAML)."""
    return json.dumps(value, ensure_ascii=False)


def _date(ts: str | None) -> str:
    dt = parse_ts(ts)
    if dt is None:
        return ts or ""
    return dt.astimezone().strftime("%Y-%m-%d") if dt.tzinfo else dt.strftime("%Y-%m-%d")


def _local_time(ts: str | None) -> str:
    dt = parse_ts(ts)
    return dt.astimezone().strftime("%Y-%m-%d %H:%M") if dt and dt.tzinfo else (ts or "")


def fact_line(f: Fact, *, history: bool = False, now: str | None = None) -> str:
    notes: list[str] = [f.kind]
    if f.valid_from:
        notes.append(f"since {f.valid_from[:10]}")
    if f.durability == "temporary":
        notes.append(f"temporary until {_local_time(f.expires_at)}")
    notes.append(f"noted {_date(f.created_at)}")
    if history:
        if f.superseded_by is not None:
            notes.append(f"replaced {_date(f.valid_to)} by id {f.superseded_by}")
        elif f.expires_at is not None and (f.valid_to == f.expires_at or f.is_expired(now)):
            notes.append(f"expired {_date(f.expires_at)}")
        elif f.valid_to:
            notes.append(f"ended {_date(f.valid_to)}")
    notes.append(f"id {f.id}")
    text = " ".join(f.text.split())
    return f"- {text} *({' · '.join(notes)})*"


def _link(name: str) -> str:
    return f"[[{name}]]"


def render_note(
    ent: Entity,
    name: str,
    facts: list[Fact],
    relations: list[Relation],
    names: dict[int, str],
    *,
    now: str | None = None,
) -> str:
    current = [f for f in facts if f.is_current]
    past = [f for f in facts if not f.is_current]
    aliases = [a for a in ent.aliases if a and a != name]
    if ent.name != name:
        aliases.insert(0, ent.name)
    lines = [
        "---",
        MARKER,
        f"id: {ent.id}",
        f"type: {ent.type}",
        "aliases: [" + ", ".join(_yaml_str(a) for a in dict.fromkeys(aliases)) + "]",
        "---",
        f"# {SELF_NOTE if ent.name == SELF_ENTITY else ent.name}",
        "",
        "## Facts",
    ]
    lines += [fact_line(f) for f in current] or ["- (none right now)"]
    rel_lines = []
    for r in relations:
        if r.src_id == ent.id and r.dst_id in names:
            rel_lines.append(f"- {r.rel.replace('_', ' ')} → {_link(names[r.dst_id])}")
        elif r.dst_id == ent.id and r.src_id in names:
            rel_lines.append(f"- {_link(names[r.src_id])} → {r.rel.replace('_', ' ')}")
    if rel_lines:
        lines += ["", "## Relations", *dict.fromkeys(rel_lines)]
    if past:
        lines += ["", "## History", *(fact_line(f, history=True, now=now) for f in past)]
    lines += ["", "*Exported by Hearth. Edits here are overwritten by the next export.*", ""]
    return "\n".join(lines)


def render_index(
    entities: list[Entity],
    names: dict[int, str],
    counts: dict[int, int],
    loose: list[Fact],
) -> str:
    lines = [
        "---",
        MARKER,
        "---",
        "# Hearth memory",
        "",
        f"{sum(counts.values())} current facts about {len(entities)} entities. "
        "One-way export: edit memory by talking to the assistant or with `hearth forget`; "
        "changes made here are overwritten. To keep a note, remove its `hearth: managed` line.",
    ]
    by_type: dict[str, list[Entity]] = {}
    for ent in entities:
        by_type.setdefault(ent.type, []).append(ent)
    order = [*_TYPE_TITLES, *sorted(set(by_type) - set(_TYPE_TITLES))]
    for kind in order:
        group = sorted(by_type.get(kind, []), key=lambda e: names[e.id or 0].lower())
        if not group:
            continue
        lines += ["", f"## {_TYPE_TITLES.get(kind, kind.title())}"]
        lines += [f"- {_link(names[e.id or 0])} ({counts.get(e.id or 0, 0)})" for e in group]
    if loose:
        lines += ["", "## Facts without a subject", *(fact_line(f) for f in loose)]
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- export
def export_obsidian(engine: HearthEngine, vault: Path | str) -> ExportReport:
    """Export current memory (and history) into ``<vault>/Hearth/``. See the module docs."""
    vault = Path(vault).expanduser()
    if not vault.is_dir():
        raise HearthError(f"Obsidian vault folder {vault} does not exist")
    folder = vault / FOLDER
    if folder.exists() and not folder.is_dir():
        raise HearthError(f"{folder} exists and is not a folder")
    folder.mkdir(exist_ok=True)
    report = ExportReport(folder=str(folder))
    store = engine.store

    facts = store.all_facts(current_only=False)
    relations = store.all_relations(current_only=True)
    by_subject: dict[int | None, list[Fact]] = {}
    for f in facts:
        by_subject.setdefault(f.subject_id, []).append(f)
    linked = {r.src_id for r in relations} | {r.dst_id for r in relations}
    entities = [
        e
        for e in store.all_entities()
        if e.id is not None and (by_subject.get(e.id) or e.id in linked or e.name == SELF_ENTITY)
    ]
    blocked = [p.stem for p in folder.glob("*.md") if not is_managed(p)]
    names = note_names(entities, blocked)
    rels_of: dict[int, list[Relation]] = {}
    for r in relations:
        rels_of.setdefault(r.src_id, []).append(r)
        if r.dst_id != r.src_id:
            rels_of.setdefault(r.dst_id, []).append(r)

    wanted: dict[str, str] = {}
    counts: dict[int, int] = {}
    for ent in entities:
        eid = ent.id or 0
        mine = by_subject.get(eid, [])
        counts[eid] = sum(f.is_current for f in mine)
        wanted[names[eid]] = render_note(ent, names[eid], mine, rels_of.get(eid, []), names)
    loose = [f for f in by_subject.get(None, []) if f.is_current]
    wanted[INDEX] = render_index(entities, names, counts, loose)
    report.notes = len(wanted)

    for name, text in wanted.items():
        path = folder / f"{name}.md"
        if path.exists():
            if not is_managed(path):
                report.skipped.append(path.name)
                continue
            if path.read_bytes() == text.encode("utf-8"):
                report.unchanged += 1
                continue
        _write_atomic(path, text)
        report.written += 1

    keep = {f"{n}.md".lower() for n in wanted}
    for path in sorted(folder.glob("*.md")):
        if path.name.lower() not in keep and is_managed(path):
            path.unlink()
            report.removed += 1
    for tmp in folder.glob(".*.hearth-tmp"):  # left by a crash mid-write
        tmp.unlink(missing_ok=True)
    if report.skipped:
        log.warning(
            "obsidian export: left %d file(s) without the '%s' marker untouched: %s",
            len(report.skipped),
            MARKER,
            ", ".join(report.skipped[:5]),
        )
    log.info(
        "obsidian export to %s: %d notes, %d written, %d unchanged, %d removed",
        folder,
        report.notes,
        report.written,
        report.unchanged,
        report.removed,
    )
    return report


def export_if_configured(engine: HearthEngine) -> ExportReport | None:
    """Export to ``config.obsidian_vault`` if it's set. Logs and returns None on failure: an
    export problem must never break consolidation or forget."""
    vault = engine.config.obsidian_vault
    if vault is None:
        return None
    try:
        return export_obsidian(engine, vault)
    except Exception:
        log.warning("hearth: Obsidian export to %s failed", vault, exc_info=True)
        return None


__all__ = [
    "ExportReport",
    "export_if_configured",
    "export_obsidian",
    "is_managed",
    "note_names",
    "safe_name",
]
