"""Backup files next to the database (v0.3.2, D-057).

Hearth copies the database before a schema upgrade (``memory.db.bak-v1-<UTC time>``) and before
folding duplicate user entities (``memory.db.bak-repair-<UTC time>``). They are the rollback
path, so nothing deletes them on its own, and they still hold whatever was forgotten since. This
only looks at file names: listing backups never opens the database or a backup.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .errors import HearthError

#: What ``SQLiteStore.backup`` appends to the database's name.
_SUFFIX = re.compile(r"\.bak-.+-(\d{8}T\d{6}Z)(?:-\d+)?")


@dataclass(frozen=True, slots=True)
class Backup:
    name: str
    created: datetime
    size: int  # bytes
    path: Path


def list_backups(db_path: Path) -> list[Backup]:
    """Backups Hearth made of this database, oldest first."""
    out: list[Backup] = []
    if not db_path.parent.is_dir():
        return out
    for path in db_path.parent.iterdir():
        if not path.name.startswith(db_path.name) or not path.is_file():
            continue
        m = _SUFFIX.fullmatch(path.name[len(db_path.name) :])
        if m is None:
            continue
        try:
            created = datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        except ValueError:
            continue
        out.append(Backup(path.name, created, path.stat().st_size, path))
    return sorted(out, key=lambda b: (b.created, b.name))


def delete_backup(db_path: Path, name: str) -> Backup:
    """Delete one backup by the exact name ``list_backups`` gives, never by path or pattern."""
    found = next((b for b in list_backups(db_path) if b.name == name), None)
    if found is None:
        raise HearthError(f"no backup named {name!r}; `hearth backups` lists them")
    found.path.unlink()
    for suffix in ("-wal", "-shm"):  # left behind if someone opened the backup
        found.path.with_name(name + suffix).unlink(missing_ok=True)
    return found
