"""Schema migrations keyed on ``PRAGMA user_version``. Each step runs in one transaction."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from importlib import resources

from ..errors import StoreError

log = logging.getLogger(__name__)


def _schema_v1() -> str:
    return resources.files("hearthmem.store").joinpath("schema.sql").read_text(encoding="utf-8")


#: Ordered migration steps. Index 0 upgrades user_version 0 -> 1, and so on.
MIGRATIONS: list[Callable[[], str]] = [_schema_v1]

LATEST_VERSION = len(MIGRATIONS)


def current_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("PRAGMA user_version").fetchone()
    return int(row[0])


def migrate(conn: sqlite3.Connection) -> int:
    """Apply every pending migration. Returns the resulting schema version.

    Raises ``StoreError`` if the database is newer than this version of Hearth understands.
    """
    version = current_version(conn)
    if version > LATEST_VERSION:
        raise StoreError(
            f"database schema version {version} is newer than this Hearth "
            f"(supports up to {LATEST_VERSION}); upgrade hearthmem"
        )
    while version < LATEST_VERSION:
        target = version + 1
        script = MIGRATIONS[version]()
        log.info("applying schema migration %d -> %d", version, target)
        try:
            # executescript commits any open transaction first, then runs the script as-is,
            # so BEGIN/COMMIT here make the whole step atomic.
            conn.executescript(
                f"BEGIN IMMEDIATE;\n{script}\nPRAGMA user_version = {target};\nCOMMIT;"
            )
        except sqlite3.Error as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise StoreError(f"migration to schema v{target} failed: {exc}") from exc
        version = target
    return version
