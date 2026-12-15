"""Schema migrations keyed on ``PRAGMA user_version``. Each step runs in one transaction.

Steps are idempotent across processes: every step re-reads ``user_version`` inside its own
``BEGIN IMMEDIATE`` transaction, so when Hermes and the CLI open a v1 database at the same time,
the second one waits for the first, sees the new version, and skips the step (D-044).
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from importlib import resources

from ..errors import StoreError

log = logging.getLogger(__name__)


def _schema_v1() -> str:
    return resources.files("hearthmem.store").joinpath("schema.sql").read_text(encoding="utf-8")


#: v1 -> v2 (v0.3): temporary facts, the gate's skip reason, the ``expire`` audit op, and a local
#: rolling ``metrics`` table (timings and counts only, never text) for ``hearth report``.
#: ``audit.op`` is a CHECK constraint, which SQLite can't alter, so that table is rebuilt; it is
#: small (one row per fact change) and nothing references it.
SCHEMA_V2 = """
ALTER TABLE facts ADD COLUMN expires_at TEXT;
ALTER TABLE facts ADD COLUMN durability TEXT NOT NULL DEFAULT 'durable'
  CHECK (durability IN ('durable','temporary'));
CREATE INDEX IF NOT EXISTS idx_facts_expires ON facts(expires_at) WHERE expires_at IS NOT NULL;

ALTER TABLE episodes ADD COLUMN gate_reason TEXT;

CREATE TABLE audit_v2 (
  id      INTEGER PRIMARY KEY,
  op      TEXT NOT NULL CHECK (op IN ('add','update','delete','forget','merge','decay','expire')),
  fact_id INTEGER,
  before  TEXT,
  after   TEXT,
  reason  TEXT,
  ts      TEXT NOT NULL
);
INSERT INTO audit_v2 (id, op, fact_id, before, after, reason, ts)
  SELECT id, op, fact_id, before, after, reason, ts FROM audit;
DROP TABLE audit;
ALTER TABLE audit_v2 RENAME TO audit;
CREATE INDEX IF NOT EXISTS idx_audit_fact ON audit(fact_id);

CREATE TABLE IF NOT EXISTS metrics (
  id      INTEGER PRIMARY KEY,
  ts      TEXT NOT NULL,
  kind    TEXT NOT NULL,   -- recall | extract
  ms      REAL,
  n       INTEGER,         -- facts injected (recall) / facts written (extract)
  status  TEXT             -- recall: injected|empty|gated|short; extract: done|skipped|failed|deferred
);
CREATE INDEX IF NOT EXISTS idx_metrics_kind_ts ON metrics(kind, ts);
"""


def _schema_v2() -> str:
    return SCHEMA_V2


#: Ordered migration steps. Index 0 upgrades user_version 0 -> 1, and so on.
MIGRATIONS: list[Callable[[], str]] = [_schema_v1, _schema_v2]

LATEST_VERSION = len(MIGRATIONS)


def current_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("PRAGMA user_version").fetchone()
    return int(row[0])


def split_statements(script: str) -> list[str]:
    """Split a SQL script into complete statements (trigger bodies stay whole)."""
    out: list[str] = []
    buf = ""
    for line in script.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            stmt = buf.strip()
            if stmt and stmt != ";":
                out.append(stmt)
            buf = ""
    if buf.strip() and any(
        ln.strip() and not ln.strip().startswith("--") for ln in buf.splitlines()
    ):
        raise StoreError(f"incomplete SQL statement in migration: {buf.strip()[:80]!r}")
    return out


def migrate(
    conn: sqlite3.Connection,
    *,
    before_upgrade: Callable[[int, int], None] | None = None,
) -> int:
    """Apply every pending migration. Returns the resulting schema version.

    ``before_upgrade(from_version, to_version)`` runs once, before the first step, when a
    database that already holds data (version >= 1) needs upgrading; the store uses it to back
    the file up. If it raises, nothing is migrated.

    Raises ``StoreError`` if the database is newer than this version of Hearth understands,
    or if a step fails (that step is rolled back; earlier steps stay applied).
    """
    version = current_version(conn)
    if version > LATEST_VERSION:
        raise StoreError(
            f"database schema version {version} is newer than this Hearth "
            f"(supports up to {LATEST_VERSION}); upgrade hearthmem"
        )
    if version == LATEST_VERSION:
        return version
    if version >= 1 and before_upgrade is not None:
        before_upgrade(version, LATEST_VERSION)
    while version < LATEST_VERSION:
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.Error as exc:
            raise StoreError(f"could not lock the database to migrate it: {exc}") from exc
        try:
            version = current_version(conn)  # another process may have migrated meanwhile
            if version >= LATEST_VERSION:
                conn.execute("COMMIT")
                break
            target = version + 1
            log.info("applying schema migration %d -> %d", version, target)
            for stmt in split_statements(MIGRATIONS[version]()):
                conn.execute(stmt)
            conn.execute(f"PRAGMA user_version = {target}")
            conn.execute("COMMIT")
            version = target
        except sqlite3.Error as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise StoreError(f"migration to schema v{version + 1} failed: {exc}") from exc
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    return version
