"""SQLiteStore: one file holding facts, FTS5 keyword index, vectors, graph, profile and audit."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .._version import __version__
from ..errors import ModelMismatchError, StoreError, TurnForgottenError
from ..models import (
    DURABILITIES,
    ENTITY_TYPES,
    FACT_KINDS,
    FORGOTTEN,
    SUMMARY_PREFIX,
    Entity,
    Episode,
    Fact,
    ForgetReport,
    Relation,
    format_ts,
    parse_ts,
    utc_now,
)
from ..models import norm_name as _norm_name
from ..redact import Turn, fact_words
from ..text import STOPWORDS
from .base import MemoryStore, Vector
from .migrations import current_version, migrate

log = logging.getLogger(__name__)

#: SQL for "now" in the stored timestamp format (evaluated by SQLite, so every process agrees).
_NOW_SQL = "strftime('%Y-%m-%dT%H:%M:%SZ', 'now')"
#: A fact is current iff not closed, not superseded and not expired (schema v2). Expired facts
#: drop out of recall immediately; consolidation later closes them for good (valid_to).
_CURRENT = (
    "f.valid_to IS NULL AND f.superseded_by IS NULL "
    f"AND (f.expires_at IS NULL OR f.expires_at > {_NOW_SQL})"
)
#: An open relation whose backing fact, if it has one, is current.
_CURRENT_REL = (
    "r.valid_to IS NULL AND (r.fact_id IS NULL OR EXISTS "
    f"(SELECT 1 FROM facts f WHERE f.id = r.fact_id AND {_CURRENT}))"
)
_FACT_COLS = (
    "f.id, f.text, f.subject_id, f.kind, f.confidence, f.valid_from, f.valid_to, "
    "f.superseded_by, f.source_episode, f.created_at, f.last_recalled, f.recall_count, "
    "f.durability, f.expires_at"
)
_CHUNK = 500  # max ids per IN (...) clause
_VEC_MAX_K = 4096  # sqlite-vec's KNN limit

_WORD = re.compile(r"\w+", re.UNICODE)
_MAX_QUERY_TOKENS = 32


def sanitize_fts_query(text: str) -> str:
    """Turn arbitrary user text into a safe FTS5 query (HANDOFF §7).

    Lowercase, keep only word characters (drops ``" - : * ( ) ^ +``, emoji, etc.), drop
    stopwords, quote every token, and OR them together. Returns ``""`` when nothing is left.
    Quoting also neutralises FTS5 keywords such as ``AND``/``OR``/``NOT``/``NEAR``.
    """
    seen: dict[str, None] = {}
    for tok in _WORD.findall(text.lower()):
        tok = tok.strip("_")
        if not tok or tok in STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        seen.setdefault(tok, None)
        if len(seen) >= _MAX_QUERY_TOKENS:
            break
    return " OR ".join(f'"{tok}"' for tok in seen)


def _to_blob(vec: Vector) -> bytes:
    return vec.astype("<f4", copy=False).tobytes()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _snapshot(fact: Fact) -> str:
    return json.dumps(fact.to_dict(), ensure_ascii=False, sort_keys=True)


def _row_to_fact(row: Sequence[Any]) -> Fact:
    return Fact(
        id=row[0],
        text=row[1],
        subject_id=row[2],
        kind=row[3],
        confidence=row[4],
        valid_from=row[5],
        valid_to=row[6],
        superseded_by=row[7],
        source_episode=row[8],
        created_at=row[9],
        last_recalled=row[10],
        recall_count=row[11],
        durability=row[12],
        expires_at=row[13],
    )


def _row_to_entity(row: Sequence[Any]) -> Entity:
    return Entity(id=row[0], name=row[1], type=row[2], aliases=list(json.loads(row[3] or "[]")))


def _chunks(ids: Sequence[int]) -> Iterator[list[int]]:
    for i in range(0, len(ids), _CHUNK):
        yield [int(x) for x in ids[i : i + _CHUNK]]


def _qmarks(n: int) -> str:
    return ",".join("?" * n)


#: One in-memory index change, applied after this process commits a write (D-021).
_NpOp = tuple[
    str, int, "Vector | None", float
]  # ("add", id, vec, expires) | ("retire", id, None, _NEVER) | ("remove", id, None, _NEVER)

#: An assistant reply is the context for extracting the user turn before it (``id - 1``), so
#: retention leaves it alone while that turn is still pending.
_PAIRED_WITH_PENDING = (
    "(e.role = 'assistant' AND EXISTS (SELECT 1 FROM episodes u WHERE u.id = e.id - 1 "
    "AND u.session_id = e.session_id AND u.extracted = 0))"
)
_NEVER = float("inf")


def _epoch(ts: str | None) -> float:
    """Stored timestamp -> POSIX seconds; ``inf`` for "never" (no expiry)."""
    dt = parse_ts(ts)
    return dt.timestamp() if dt is not None else _NEVER


class _NumpyIndex:
    """In-memory copy of fact_embeddings, valid for one ``vec_gen`` value.

    Rows live in preallocated arrays with spare capacity, so this process's own writes are
    applied in place (append / flip ``current`` / zero a row) instead of reloading every BLOB.
    Search masks the similarity vector rather than copying a current-only matrix.
    """

    __slots__ = ("alive", "current", "dim", "expires", "gen", "ids", "matrix", "n", "rows")

    def __init__(
        self,
        gen: int,
        dim: int,
        ids: np.ndarray,
        matrix: np.ndarray,
        current: np.ndarray,
        expires: np.ndarray,
    ) -> None:
        n = int(ids.shape[0])
        cap = max(1024, n + n // 4 + 1)
        self.gen = gen
        self.dim = dim
        self.n = n
        self.ids = np.zeros(cap, dtype=np.int64)
        self.matrix = np.zeros((cap, dim), dtype=np.float32)
        self.current = np.zeros(cap, dtype=bool)
        self.alive = np.zeros(cap, dtype=bool)
        #: POSIX expiry per row (inf = never): expired facts are masked at search time, since
        #: "current" depends on the clock and no write happens when a fact expires.
        self.expires = np.full(cap, _NEVER, dtype=np.float64)
        self.ids[:n] = ids
        self.matrix[:n] = matrix
        self.current[:n] = current
        self.expires[:n] = expires
        self.alive[:n] = True
        self.rows: dict[int, int] = {int(fid): i for i, fid in enumerate(ids)}

    def _grow(self) -> None:
        cap = self.ids.shape[0] * 3 // 2 + 1
        for name in ("ids", "current", "alive", "expires"):
            old = getattr(self, name)
            new = np.full(cap, _NEVER if name == "expires" else 0, dtype=old.dtype)
            new[: self.n] = old[: self.n]
            setattr(self, name, new)
        matrix = np.zeros((cap, self.dim), dtype=np.float32)
        matrix[: self.n] = self.matrix[: self.n]
        self.matrix = matrix

    def apply(self, op: str, fid: int, vec: Vector | None, expires: float = _NEVER) -> None:
        if op == "add" and vec is not None:
            if self.n == self.ids.shape[0]:
                self._grow()
            i = self.n
            self.ids[i], self.matrix[i] = fid, vec
            self.expires[i] = expires
            self.current[i] = self.alive[i] = True
            self.rows[fid] = i
            self.n += 1
            return
        i = self.rows.get(fid, -1)
        if i < 0:
            return
        self.current[i] = False
        if op == "remove":
            self.alive[i] = False
            self.matrix[i] = 0.0  # forget: don't keep the vector in memory either
            del self.rows[fid]

    def search(self, vec: Vector, k: int, current_only: bool) -> list[tuple[int, float]]:
        n = self.n
        if current_only:
            mask = self.current[:n] & (self.expires[:n] > time.time())
        else:
            mask = self.alive[:n]
        m = int(mask.sum())
        if m == 0:
            return []
        sims = self.matrix[:n] @ vec
        sims[~mask] = -np.inf
        kk = min(k, m)
        top = np.argpartition(-sims, kk - 1)[:kk] if kk < n else np.flatnonzero(mask)
        top = top[np.lexsort((self.ids[top], -sims[top]))][:kk]
        # unit vectors: ||a-b||^2 = 2 - 2 a·b  (same ranking as cosine, same scale as sqlite-vec)
        dist = np.sqrt(np.clip(2.0 - 2.0 * sims[top], 0.0, None))
        return [(int(self.ids[i]), float(d)) for i, d in zip(top, dist, strict=True)]


class SQLiteStore(MemoryStore):
    """Default store. See HANDOFF §6–7 and docs/decisions.md (D-006…D-010).

    Threading: one write connection guarded by a lock (any thread may write; writes are
    serialized), plus one read connection per thread. WAL lets reads proceed during writes.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        embedding_model: str,
        embedding_dim: int,
        vector_backend: str = "numpy",  # same default as Config (D-026)
        allow_model_mismatch: bool = False,
    ) -> None:
        if str(path) == ":memory:":
            raise StoreError("SQLiteStore needs a file path (per-thread connections share it)")
        if vector_backend not in ("auto", "sqlite-vec", "numpy"):
            raise StoreError(f"unknown vector_backend {vector_backend!r}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model
        self.embedding_dim = int(embedding_dim)
        self._closed = False
        self._write_lock = threading.RLock()
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._np_index: _NumpyIndex | None = None
        self._np_lock = threading.Lock()
        #: Full NumPy-index reloads so far (tests and the bench use it to check D-021).
        self.np_reloads = 0

        self._use_vec = vector_backend in ("auto", "sqlite-vec") and self._probe_sqlite_vec(
            required=vector_backend == "sqlite-vec"
        )
        self.vector_backend = "sqlite-vec" if self._use_vec else "numpy"
        self.sqlite_vec_version: str | None = None

        #: Set when this open upgraded the schema: {"from", "to", "backup", "at"} (D-044).
        self.migration: dict[str, Any] | None = None
        self._w = self._connect()
        try:
            migrate(self._w, before_upgrade=self._backup_before_migrate)
            self._init_meta(allow_model_mismatch)
            if self._use_vec:
                self.sqlite_vec_version = self._w.execute("SELECT vec_version()").fetchone()[0]
                with self._tx() as conn:
                    self._ensure_vec_table(conn)
        except BaseException:
            self._w.close()
            raise

    # ================================================================== connections
    def _probe_sqlite_vec(self, *, required: bool) -> bool:
        try:
            conn = sqlite3.connect(":memory:")
            try:
                self._load_vec(conn)
            finally:
                conn.close()
        except Exception as exc:
            if required:
                raise StoreError(
                    f"vector_backend='sqlite-vec' but it failed to load: {exc}"
                ) from exc
            log.warning(
                "sqlite-vec could not be loaded (%s); falling back to the NumPy vector index", exc
            )
            return False
        return True

    @staticmethod
    def _load_vec(conn: sqlite3.Connection) -> None:
        import sqlite_vec

        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.path), check_same_thread=False, isolation_level=None, timeout=5.0
        )
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA secure_delete = ON")  # forget must not leave text in free pages
        if self._use_vec:
            self._load_vec(conn)
        with self._conns_lock:
            self._conns.append(conn)
        return conn

    def _r(self) -> sqlite3.Connection:
        """This thread's read connection."""
        if self._closed:
            raise StoreError("store is closed")
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._connect()
            self._local.conn = conn
        return conn

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """One write transaction on the shared write connection."""
        if self._closed:
            raise StoreError("store is closed")
        with self._write_lock:
            conn = self._w
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    def close(self) -> None:
        if self._closed:
            return
        with self._write_lock:
            self._closed = True
            with self._conns_lock:
                conns, self._conns = self._conns, []
            for conn in conns:
                try:
                    conn.close()
                except sqlite3.Error:  # pragma: no cover - best effort
                    log.debug("error closing connection", exc_info=True)

    # ================================================================== meta / setup
    def backup(self, tag: str) -> Path:
        """Copy the DB next to itself as ``memory.db.bak-<tag>-<UTC timestamp>`` with SQLite's
        online backup API, so the copy is consistent even with a WAL and other readers. Raises
        ``StoreError`` if it can't; callers then change nothing (D-044, D-055)."""
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        dest = self.path.with_name(f"{self.path.name}.bak-{tag}-{stamp}")
        n = 1
        while dest.exists():
            n += 1
            dest = self.path.with_name(f"{self.path.name}.bak-{tag}-{stamp}-{n}")
        try:
            target = sqlite3.connect(str(dest))
            try:
                with self._write_lock:
                    self._w.backup(target)
            finally:
                target.close()
        except (sqlite3.Error, OSError) as exc:
            raise StoreError(f"could not back up {self.path} ({exc}); nothing was changed") from exc
        return dest

    def _backup_before_migrate(self, from_version: int, to_version: int) -> None:
        """Copy the DB next to itself before changing its schema (D-044):
        ``memory.db.bak-v<from>-<UTC timestamp>``. If it fails, nothing is migrated."""
        try:
            dest = self.backup(f"v{from_version}")
        except StoreError as exc:
            raise StoreError(
                f"{exc} (before migrating schema v{from_version} -> v{to_version})"
            ) from exc
        log.info(
            "upgrading %s from schema v%d to v%d; backup written to %s",
            self.path,
            from_version,
            to_version,
            dest,
        )
        self.migration = {
            "from": from_version,
            "to": to_version,
            "backup": str(dest),
            "at": utc_now(),
        }

    def _init_meta(self, allow_mismatch: bool) -> None:
        with self._tx() as conn:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if "embedding_model" not in meta:
                now = utc_now()
                conn.executemany(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                    [
                        ("embedding_model", self.embedding_model),
                        ("embedding_dim", str(self.embedding_dim)),
                        ("created_at", now),
                        ("hearth_version", __version__),
                        ("vec_gen", "0"),
                        ("vec_dirty", "0"),
                    ],
                )
                return
            db_model, db_dim = meta["embedding_model"], int(meta["embedding_dim"])
            if (db_model, db_dim) != (self.embedding_model, self.embedding_dim):
                if not allow_mismatch:
                    raise ModelMismatchError(
                        f"{self.path} was built with embedding model {db_model!r} (dim {db_dim}), "
                        f"but the config asks for {self.embedding_model!r} "
                        f"(dim {self.embedding_dim}). Set embedding_model back to {db_model!r}, "
                        "or run `hearth reindex` to re-embed every fact with the new model."
                    )
                # reindex mode: keep the on-disk dimension until reset_embeddings() runs
                self.embedding_model, self.embedding_dim = db_model, db_dim
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('hearth_version', ?)",
                (__version__,),
            )

    def _vec_table_exists(self, conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'facts_vec' AND type = 'table'"
        ).fetchone()
        return row is not None

    def _ensure_vec_table(self, conn: sqlite3.Connection) -> None:
        """Create facts_vec if missing, and rebuild it if a NumPy-mode writer marked it stale."""
        created = False
        if not self._vec_table_exists(conn):
            conn.execute(
                f"CREATE VIRTUAL TABLE facts_vec USING vec0(embedding float[{self.embedding_dim}])"
            )
            created = True
        dirty = conn.execute("SELECT value FROM meta WHERE key = 'vec_dirty'").fetchone()
        if created or (dirty is not None and dirty[0] == "1"):
            self._rebuild_vec_table(conn, recreate=not created)

    def _rebuild_vec_table(self, conn: sqlite3.Connection, *, recreate: bool) -> None:
        if recreate:
            conn.execute("DROP TABLE IF EXISTS facts_vec")
            conn.execute(
                f"CREATE VIRTUAL TABLE facts_vec USING vec0(embedding float[{self.embedding_dim}])"
            )
        conn.execute(
            "INSERT INTO facts_vec(rowid, embedding) SELECT fact_id, embedding FROM fact_embeddings"
        )
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('vec_dirty', '0')")
        log.info("rebuilt sqlite-vec index from fact_embeddings")

    def _after_fact_write(self, conn: sqlite3.Connection) -> int:
        """Bookkeeping inside every fact-mutating transaction. Returns the new ``vec_gen``."""
        conn.execute(
            "UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key = 'vec_gen'"
        )
        if not self._use_vec and self._vec_table_exists(conn):
            # A sqlite-vec host created facts_vec; we can't update it, so flag it for rebuild.
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('vec_dirty', '1')")
        row = conn.execute("SELECT value FROM meta WHERE key = 'vec_gen'").fetchone()
        return int(row[0])

    def _np_apply(self, gen: int, ops: Sequence[_NpOp]) -> None:
        """Patch the in-memory NumPy index after a committed write (call under the write lock).

        Applied only if the index is exactly one generation behind, i.e. nobody else wrote in
        between. Otherwise it's left stale and the next search reloads it from the DB.
        """
        with self._np_lock:
            idx = self._np_index
            if idx is None or idx.gen >= gen:
                return  # nothing cached, or a reader already reloaded past this write
            if idx.gen != gen - 1:
                return  # another process wrote too; full reload on next search
            for op, fid, vec, expires in ops:
                idx.apply(op, fid, vec, expires)
            idx.gen = gen

    def _vector(self, embedding: Vector) -> Vector:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.embedding_dim:
            raise StoreError(
                f"embedding has dimension {vec.shape[0]}, expected {self.embedding_dim}"
            )
        norm = float(np.linalg.norm(vec))
        if norm > 0 and abs(norm - 1.0) > 1e-4:
            vec = vec / norm
        return np.ascontiguousarray(vec, dtype=np.float32)

    # ================================================================== episodes
    def add_episode(self, ep: Episode) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO episodes(session_id, role, text, ts) VALUES (?, ?, ?, ?)",
                (ep.session_id, ep.role, ep.text, ep.ts or utc_now()),
            )
            return int(cur.lastrowid or 0)

    def add_turn(
        self, session_id: str, user_text: str, assistant_text: str, ts: str | None = None
    ) -> tuple[int, int]:
        """Log one exchange in a single short transaction: (user_id, assistant_id).

        The assistant episode is stored as already processed (``extracted = 1``): it's context
        for extracting the user turn, never a source of facts itself. Its id is always
        ``user_id + 1``, which forget relies on to redact both.
        """
        when = ts or utc_now()
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO episodes(session_id, role, text, ts) VALUES (?, 'user', ?, ?)",
                (session_id, user_text, when),
            )
            uid = int(cur.lastrowid or 0)
            conn.execute(
                "INSERT INTO episodes(id, session_id, role, text, ts, extracted) "
                "VALUES (?, ?, 'assistant', ?, ?, 1)",
                (uid + 1, session_id, assistant_text, when),
            )
            return uid, uid + 1

    def get_episodes(self, ids: Sequence[int]) -> list[Episode]:
        order = list(dict.fromkeys(int(i) for i in ids))
        found: dict[int, Episode] = {}
        for chunk in _chunks(order):
            rows = (
                self._r()
                .execute(
                    "SELECT id, session_id, role, text, ts, extracted FROM episodes "
                    f"WHERE id IN ({_qmarks(len(chunk))})",
                    chunk,
                )
                .fetchall()
            )
            for row in rows:
                found[int(row[0])] = Episode(*row)
        return [found[i] for i in order if i in found]

    def pending_episodes(self, limit: int = 50) -> list[Episode]:
        rows = (
            self._r()
            .execute(
                "SELECT id, session_id, role, text, ts FROM episodes WHERE extracted = 0 "
                "ORDER BY id LIMIT ?",
                (limit,),
            )
            .fetchall()
        )
        return [Episode(*row) for row in rows]

    def mark_episode(self, episode_id: int, extracted: int, reason: str | None = None) -> None:
        """``reason``: why the gate skipped it (``extracted = 2``); a short label, never text."""
        if extracted not in (0, 1, 2):
            raise StoreError("extracted must be 0 (pending), 1 (done) or 2 (skipped)")
        with self._tx() as conn:
            conn.execute(
                "UPDATE episodes SET extracted = ?, gate_reason = ? WHERE id = ?",
                (extracted, reason, episode_id),
            )

    # ================================================================== entities + graph
    def upsert_entity(self, name: str, type: str = "thing", aliases: Sequence[str] = ()) -> int:
        name = " ".join(name.split())
        if not name:
            raise StoreError("entity name cannot be empty")
        if type not in ENTITY_TYPES:
            raise StoreError(f"unknown entity type {type!r}")
        clean_aliases = [" ".join(a.split()) for a in aliases if a and a.strip()]
        with self._tx() as conn:
            row = conn.execute(
                "SELECT id, aliases FROM entities WHERE lower(name) = lower(?) AND type = ?",
                (name, type),
            ).fetchone()
            if row is not None:
                existing: list[str] = json.loads(row[1] or "[]")
                merged = existing + [
                    a for a in clean_aliases if a.lower() not in {e.lower() for e in existing}
                ]
                if merged != existing:
                    conn.execute(
                        "UPDATE entities SET aliases = ? WHERE id = ?",
                        (json.dumps(merged, ensure_ascii=False), row[0]),
                    )
                return int(row[0])
            cur = conn.execute(
                "INSERT INTO entities(name, type, aliases, created_at) VALUES (?, ?, ?, ?)",
                (name, type, json.dumps(clean_aliases, ensure_ascii=False), utc_now()),
            )
            return int(cur.lastrowid or 0)

    def find_entities(self, text: str, limit: int = 5) -> list[Entity]:
        words = _norm_name(text).split()
        if not words:
            return []
        grams: set[str] = set()
        for n in range(1, 5):
            for i in range(len(words) - n + 1):
                grams.add(" ".join(words[i : i + n]))
        rows = self._r().execute("SELECT id, name, type, aliases FROM entities").fetchall()
        hits: list[tuple[int, Entity]] = []
        for row in rows:
            ent = _row_to_entity(row)
            best = 0
            for cand in (ent.name, *ent.aliases):
                key = _norm_name(cand)
                if key and key in grams:
                    best = max(best, len(key))
            if best:
                hits.append((best, ent))
        hits.sort(key=lambda h: (-h[0], h[1].id or 0))
        return [ent for _, ent in hits[:limit]]

    def get_entities(self, ids: Sequence[int]) -> list[Entity]:
        out: list[Entity] = []
        for chunk in _chunks(list(dict.fromkeys(ids))):
            rows = (
                self._r()
                .execute(
                    f"SELECT id, name, type, aliases FROM entities WHERE id IN ({_qmarks(len(chunk))})",
                    chunk,
                )
                .fetchall()
            )
            out.extend(_row_to_entity(r) for r in rows)
        return out

    def all_entities(self) -> list[Entity]:
        rows = self._r().execute("SELECT id, name, type, aliases FROM entities ORDER BY id")
        return [_row_to_entity(r) for r in rows.fetchall()]

    def all_relations(self, current_only: bool = True) -> list[Relation]:
        cond = f"WHERE {_CURRENT_REL}" if current_only else ""
        rows = self._r().execute(
            "SELECT r.id, r.src_id, r.rel, r.dst_id, r.fact_id, r.valid_from, r.valid_to "
            f"FROM relations r {cond} ORDER BY r.id"
        )
        return [Relation(*r) for r in rows.fetchall()]

    def upsert_relation(
        self, src_id: int, rel: str, dst_id: int, fact_id: int | None = None
    ) -> int:
        rel = re.sub(r"[^a-z0-9]+", "_", rel.strip().lower()).strip("_")
        if not rel:
            raise StoreError("relation name cannot be empty")
        with self._tx() as conn:
            row = conn.execute(
                "SELECT id, fact_id FROM relations WHERE src_id = ? AND rel = ? AND dst_id = ? "
                "AND valid_to IS NULL",
                (src_id, rel, dst_id),
            ).fetchone()
            if row is not None:
                if fact_id is not None and row[1] is None:
                    conn.execute("UPDATE relations SET fact_id = ? WHERE id = ?", (fact_id, row[0]))
                return int(row[0])
            try:
                cur = conn.execute(
                    "INSERT INTO relations(src_id, rel, dst_id, fact_id, valid_from) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (src_id, rel, dst_id, fact_id, utc_now()),
                )
            except sqlite3.IntegrityError as exc:
                raise StoreError(f"cannot add relation: {exc}") from exc
            return int(cur.lastrowid or 0)

    def neighbors(
        self, entity_id: int, depth: int = 1, current_only: bool = True
    ) -> list[tuple[Relation, Entity]]:
        """Relations reachable within ``depth`` hops (1 or 2), nearest first, each with its
        far-end entity. One recursive CTE (v0.3). ``current_only``: open relations whose backing
        fact (if any) is still current, so an expired "is in Lisbon right now" stops linking
        before consolidation closes it."""
        depth = max(1, min(depth, 2))
        cond = f"AND {_CURRENT_REL}" if current_only else ""
        rows = (
            self._r()
            .execute(
                f"""
                WITH RECURSIVE walk(rid, node, other, depth) AS (
                    SELECT r.id, :e, CASE WHEN r.src_id = :e THEN r.dst_id ELSE r.src_id END, 1
                    FROM relations r WHERE (r.src_id = :e OR r.dst_id = :e) {cond}
                    UNION
                    SELECT r.id, w.other,
                           CASE WHEN r.src_id = w.other THEN r.dst_id ELSE r.src_id END,
                           w.depth + 1
                    FROM walk w JOIN relations r ON (r.src_id = w.other OR r.dst_id = w.other)
                    WHERE w.depth < :depth AND w.other != :e {cond}
                )
                SELECT r.id, r.src_id, r.rel, r.dst_id, r.fact_id, r.valid_from, r.valid_to,
                       w.other, MIN(w.depth) AS d
                FROM walk w JOIN relations r ON r.id = w.rid
                GROUP BY r.id ORDER BY d, r.id
                """,
                {"e": entity_id, "depth": depth},
            )
            .fetchall()
        )
        rels = [(Relation(*row[:7]), int(row[7])) for row in rows]
        ents = {e.id: e for e in self.get_entities([other for _, other in rels])}
        return [(rel, ents[other]) for rel, other in rels if other in ents]

    def relations_for_facts(self, fact_ids: Sequence[int]) -> list[Relation]:
        """Current relations backed by any of these facts (the graph hop's links)."""
        ids = list(dict.fromkeys(int(i) for i in fact_ids))
        out: list[Relation] = []
        for chunk in _chunks(ids):
            out += [
                Relation(*row)
                for row in self._r().execute(
                    "SELECT r.id, r.src_id, r.rel, r.dst_id, r.fact_id, r.valid_from, r.valid_to "
                    f"FROM relations r WHERE r.fact_id IN ({_qmarks(len(chunk))}) "
                    f"AND {_CURRENT_REL} ORDER BY r.id",
                    chunk,
                )
            ]
        return out

    def current_facts_for(self, entity_ids: Sequence[int]) -> list[Fact]:
        """Current facts about any of these entities, in id order (one query per 500 ids)."""
        ids = list(dict.fromkeys(int(i) for i in entity_ids))
        out: list[Fact] = []
        for chunk in _chunks(ids):
            out += [
                _row_to_fact(row)
                for row in self._r().execute(
                    f"SELECT {_FACT_COLS} FROM facts f WHERE f.subject_id IN "
                    f"({_qmarks(len(chunk))}) AND {_CURRENT} ORDER BY f.id",
                    chunk,
                )
            ]
        return out

    # ================================================================== facts: writes
    def _insert_fact(self, conn: sqlite3.Connection, fact: Fact, vec: Vector) -> int:
        if fact.kind not in FACT_KINDS:
            raise StoreError(f"unknown fact kind {fact.kind!r}")
        if fact.durability not in DURABILITIES:
            raise StoreError(f"unknown durability {fact.durability!r}")
        text = " ".join(fact.text.split())
        if not text:
            raise StoreError("fact text cannot be empty")
        if fact.source_episode is not None:
            # The user may forget the turn while its extraction is waiting on the model (D-056).
            source = conn.execute(
                "SELECT text FROM episodes WHERE id = ?", (fact.source_episode,)
            ).fetchone()
            if source is not None and source[0] == FORGOTTEN:
                raise TurnForgottenError(f"episode {fact.source_episode} was forgotten")
        fact.text = text
        fact.created_at = fact.created_at or utc_now()
        if fact.expires_at is not None:
            when = parse_ts(fact.expires_at)
            if when is None:
                raise StoreError(f"unparseable expires_at {fact.expires_at!r}")
            fact.expires_at = format_ts(when)  # one format, so SQL can compare it as text
        try:
            cur = conn.execute(
                "INSERT INTO facts(text, subject_id, kind, confidence, valid_from, valid_to, "
                "superseded_by, source_episode, created_at, durability, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    fact.text,
                    fact.subject_id,
                    fact.kind,
                    float(fact.confidence),
                    fact.valid_from,
                    fact.valid_to,
                    fact.superseded_by,
                    fact.source_episode,
                    fact.created_at,
                    fact.durability,
                    fact.expires_at,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise StoreError(f"cannot add fact: {exc}") from exc
        fact_id = int(cur.lastrowid or 0)
        fact.id = fact_id
        blob = _to_blob(vec)
        conn.execute(
            "INSERT INTO fact_embeddings(fact_id, embedding) VALUES (?, ?)", (fact_id, blob)
        )
        if self._use_vec:
            conn.execute("INSERT INTO facts_vec(rowid, embedding) VALUES (?, ?)", (fact_id, blob))
        return fact_id

    def _audit(
        self,
        conn: sqlite3.Connection,
        op: str,
        fact_id: int | None,
        before: str | None,
        after: str | None,
        reason: str | None,
    ) -> None:
        conn.execute(
            "INSERT INTO audit(op, fact_id, before, after, reason, ts) VALUES (?, ?, ?, ?, ?, ?)",
            (op, fact_id, before, after, reason, utc_now()),
        )

    def _get_fact_tx(self, conn: sqlite3.Connection, fact_id: int) -> Fact | None:
        row = conn.execute(
            f"SELECT {_FACT_COLS} FROM facts f WHERE f.id = ?", (fact_id,)
        ).fetchone()
        return _row_to_fact(row) if row else None

    def add_fact(self, fact: Fact, embedding: Vector) -> int:
        vec = self._vector(embedding)
        with self._write_lock:
            with self._tx() as conn:
                fact_id = self._insert_fact(conn, fact, vec)
                self._audit(conn, "add", fact_id, None, _snapshot(fact), None)
                gen = self._after_fact_write(conn)
            self._np_apply(gen, [("add", fact_id, vec, _epoch(fact.expires_at))])
            return fact_id

    def supersede(self, old_id: int, new: Fact, embedding: Vector, reason: str) -> int:
        vec = self._vector(embedding)
        with self._write_lock:
            new_id, gen = self._supersede_tx(old_id, new, vec, reason)
            self._np_apply(
                gen,
                [("retire", old_id, None, _NEVER), ("add", new_id, vec, _epoch(new.expires_at))],
            )
            return new_id

    def _supersede_tx(self, old_id: int, new: Fact, vec: Vector, reason: str) -> tuple[int, int]:
        with self._tx() as conn:
            old = self._get_fact_tx(conn, old_id)
            if old is None:
                raise StoreError(f"fact {old_id} does not exist")
            if not old.is_current:
                raise StoreError(f"fact {old_id} is not current; supersede its latest version")
            if new.subject_id is None:
                new.subject_id = old.subject_id
            new_id = self._insert_fact(conn, new, vec)
            closed_at = new.valid_from or new.created_at
            conn.execute(
                "UPDATE facts SET valid_to = ?, superseded_by = ? WHERE id = ?",
                (closed_at, new_id, old_id),
            )
            conn.execute(
                "UPDATE relations SET valid_to = ? WHERE fact_id = ? AND valid_to IS NULL",
                (closed_at, old_id),
            )
            self._audit(conn, "update", old_id, _snapshot(old), _snapshot(new), reason)
            return new_id, self._after_fact_write(conn)

    def retract(self, fact_id: int, reason: str) -> None:
        with self._write_lock:
            gen = self._retract_tx(fact_id, reason)
            if gen is not None:
                self._np_apply(gen, [("retire", fact_id, None, _NEVER)])

    def _retract_tx(self, fact_id: int, reason: str) -> int | None:
        with self._tx() as conn:
            old = self._get_fact_tx(conn, fact_id)
            if old is None:
                raise StoreError(f"fact {fact_id} does not exist")
            if not old.is_current:
                return None
            now = utc_now()
            conn.execute("UPDATE facts SET valid_to = ? WHERE id = ?", (now, fact_id))
            conn.execute(
                "UPDATE relations SET valid_to = ? WHERE fact_id = ? AND valid_to IS NULL",
                (now, fact_id),
            )
            after = self._get_fact_tx(conn, fact_id)
            self._audit(
                conn, "delete", fact_id, _snapshot(old), _snapshot(after) if after else None, reason
            )
            return self._after_fact_write(conn)

    def forget(
        self, fact_ids: Sequence[int], reason: str, own_names: Sequence[str] = ()
    ) -> ForgetReport:
        """Hard delete (HANDOFF §7). Leaves only ``{id, sha256}`` in the audit trail."""
        ids = list(dict.fromkeys(int(i) for i in fact_ids))
        if not ids:
            return ForgetReport()
        with self._write_lock:
            deleted, gen, report = self._forget_tx(ids, reason, own_names)
            if deleted:
                self._np_apply(gen, [("remove", fid, None, _NEVER) for fid in deleted])
        if deleted:
            self.checkpoint()
        return report

    def _forget_tx(
        self, ids: list[int], reason: str, own_names: Sequence[str]
    ) -> tuple[list[int], int, ForgetReport]:
        deleted: list[int] = []
        gen = -1
        report = ForgetReport()
        with self._tx() as conn:
            texts: dict[int, str] = {}
            for chunk in _chunks(ids):
                rows = conn.execute(
                    f"SELECT id, text FROM facts WHERE id IN ({_qmarks(len(chunk))})", chunk
                )
                texts.update((int(r[0]), str(r[1])) for r in rows)
            for found in _chunks(list(texts)):
                # D-009: redact the turn the fact was extracted from, so re-extraction (v0.2) or
                # consolidation (v0.3) can't resurrect it.
                sources = conn.execute(
                    f"SELECT source_episode FROM facts WHERE id IN ({_qmarks(len(found))}) "
                    "AND source_episode IS NOT NULL",
                    found,
                )
                self._redact_turns_tx(conn, [int(r[0]) for r in sources.fetchall()])
            self._redact_mentions_tx(conn, texts, own_names, report)
            for found in _chunks(list(texts)):
                fq = _qmarks(len(found))
                hashes = {fid: _sha256(texts[fid]) for fid in found}
                named = self._entities_of_tx(conn, found)
                conn.execute(f"DELETE FROM relations WHERE fact_id IN ({fq})", found)
                conn.execute(f"DELETE FROM fact_embeddings WHERE fact_id IN ({fq})", found)
                if self._use_vec:
                    conn.execute(f"DELETE FROM facts_vec WHERE rowid IN ({fq})", found)
                conn.execute(f"DELETE FROM facts WHERE id IN ({fq})", found)  # FTS via trigger
                self._drop_orphans_tx(conn, named)
                self._scrub_audit(conn, hashes)
                for fid in found:
                    redacted = json.dumps({"id": fid, "sha256": hashes[fid]})
                    self._audit(conn, "forget", fid, redacted, None, reason)
                deleted.extend(found)
            if deleted:
                self._forget_self_names_tx(conn, deleted)
                # Merge FTS5 segments so the deleted terms are physically dropped, not just
                # masked by delete markers. secure_delete zeroes the freed pages.
                conn.execute("INSERT INTO facts_fts(facts_fts) VALUES ('optimize')")
                gen = self._after_fact_write(conn)
        report.facts = len(deleted)
        return deleted, gen, report

    def _redact_turns_tx(self, conn: sqlite3.Connection, episode_ids: Sequence[int]) -> int:
        """Replace these turns' text, and the reply paired with each user turn by ``add_turn``
        (id + 1, same session), which often repeats it back ("Got it, your nickname is ...").
        ``extracted = 1`` keeps them out of the queue. Returns how many turns changed."""
        n = 0
        for chunk in _chunks(list(dict.fromkeys(episode_ids))):
            q = _qmarks(len(chunk))
            n += conn.execute(
                "UPDATE episodes SET text = ?, extracted = 1 WHERE text != ? AND (id IN "
                f"({q}) OR (role = 'assistant' AND id IN (SELECT e.id FROM episodes e "
                "JOIN episodes u ON e.id = u.id + 1 AND e.session_id = u.session_id "
                f"WHERE u.role = 'user' AND u.id IN ({q}))))",
                [FORGOTTEN, FORGOTTEN, *chunk, *chunk],
            ).rowcount
        return n

    def _redact_mentions_tx(
        self,
        conn: sqlite3.Connection,
        texts: Mapping[int, str],
        own_names: Sequence[str],
        report: ForgetReport,
    ) -> None:
        """Redact every other turn that carries a forgotten fact (D-056, rules in ``redact``)."""
        if not texts:
            return
        own = list(own_names)
        someone: set[str] = set()
        for name, type_, aliases in conn.execute("SELECT name, type, aliases FROM entities"):
            labels = [str(name), *json.loads(aliases or "[]")]
            if type_ == "self":
                own += labels
            elif type_ in ("person", "pet"):
                someone.update(w for label in labels for w in _norm_name(label).split())
        facts = {fid: fact_words(text, own, someone) for fid, text in texts.items()}
        report.thin = sorted(fid for fid, f in facts.items() if f.thin)
        matched: list[int] = []
        unsure: set[int] = set()
        for eid, role, text in conn.execute(
            "SELECT id, role, text FROM episodes WHERE text != ? ORDER BY id", (FORGOTTEN,)
        ):
            said_by_user = role == "user" and not text.startswith(SUMMARY_PREFIX)
            turn = Turn(text, is_user=said_by_user)
            if any(turn.repeats(f) for f in facts.values()):
                matched.append(int(eid))
            elif said_by_user and any(turn.shares_a_word(facts[i]) for i in report.thin):
                unsure.add(int(eid))
        report.turns_redacted = self._redact_turns_tx(conn, matched)
        report.turns_left = len(unsure)

    def _entities_of_tx(self, conn: sqlite3.Connection, fact_ids: list[int]) -> list[int]:
        """Entities these facts are about, or link to, other than the user."""
        q = _qmarks(len(fact_ids))
        rows = conn.execute(
            f"SELECT id FROM entities WHERE type != 'self' AND id IN ("
            f"SELECT subject_id FROM facts WHERE id IN ({q}) "
            f"UNION SELECT src_id FROM relations WHERE fact_id IN ({q}) "
            f"UNION SELECT dst_id FROM relations WHERE fact_id IN ({q}))",
            fact_ids * 3,
        )
        return [int(r[0]) for r in rows.fetchall()]

    def _drop_orphans_tx(self, conn: sqlite3.Connection, entity_ids: Sequence[int]) -> None:
        """An entity known only from forgotten facts still holds their name ("Priya"): delete it
        once no fact in any state and no relation mentions it."""
        for chunk in _chunks(entity_ids):
            conn.execute(
                f"DELETE FROM entities WHERE id IN ({_qmarks(len(chunk))}) "
                "AND NOT EXISTS (SELECT 1 FROM facts f WHERE f.subject_id = entities.id) "
                "AND NOT EXISTS (SELECT 1 FROM relations r "
                "WHERE r.src_id = entities.id OR r.dst_id = entities.id)",
                chunk,
            )

    def _scrub_audit(self, conn: sqlite3.Connection, hashes: Mapping[int, str]) -> None:
        """Replace snapshots of forgotten facts in earlier audit rows with ``{id, sha256}``."""
        ids = list(hashes)
        q = _qmarks(len(ids))
        rows = conn.execute(
            f"SELECT id, fact_id, before, after FROM audit "
            f"WHERE fact_id IN ({q}) OR json_extract(before, '$.id') IN ({q}) "
            f"OR json_extract(after, '$.id') IN ({q})",
            ids + ids + ids,
        ).fetchall()
        for audit_id, _fact_id, before, after in rows:
            new_before = self._redact_snapshot(before, hashes)
            new_after = self._redact_snapshot(after, hashes)
            # reasons are free text (e.g. LLM decision notes) and may quote the fact
            conn.execute(
                "UPDATE audit SET before = ?, after = ?, reason = '[forgotten]' WHERE id = ?",
                (new_before, new_after, audit_id),
            )

    @staticmethod
    def _redact_snapshot(snapshot: str | None, hashes: Mapping[int, str]) -> str | None:
        if snapshot is None:
            return None
        try:
            data = json.loads(snapshot)
        except ValueError:
            return json.dumps({"redacted": True})
        fid = data.get("id") if isinstance(data, dict) else None
        if isinstance(fid, int) and fid in hashes:
            return json.dumps({"id": fid, "sha256": hashes[fid]})
        return snapshot  # snapshot of a different fact that shares the row (e.g. supersede)

    def checkpoint(self) -> None:
        """Best effort: fold the WAL into the main file so deleted pages don't linger there."""
        try:
            with self._write_lock:
                self._w.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:  # pragma: no cover - readers in other processes can block it
            log.debug("wal checkpoint after forget did not complete", exc_info=True)

    # ================================================================== consolidation (v0.3)
    def due_expirations(self, now: str | None = None) -> list[Fact]:
        """Facts not yet closed whose ``expires_at`` has passed (oldest expiry first)."""
        when = now or utc_now()
        rows = (
            self._r()
            .execute(
                f"SELECT {_FACT_COLS} FROM facts f WHERE f.valid_to IS NULL "
                "AND f.superseded_by IS NULL AND f.expires_at IS NOT NULL AND f.expires_at <= ? "
                "ORDER BY f.expires_at, f.id",
                (when,),
            )
            .fetchall()
        )
        return [_row_to_fact(r) for r in rows]

    def expire_facts(
        self, fact_ids: Sequence[int], reason: str = "expired", now: str | None = None
    ) -> list[int]:
        """Close expired facts for good: ``valid_to = expires_at`` (soft; history is kept), close
        their relations, one ``expire`` audit row each. Skips facts that aren't due."""
        ids = list(dict.fromkeys(int(i) for i in fact_ids))
        done: list[int] = []
        if not ids:
            return done
        with self._write_lock:
            with self._tx() as conn:
                for fid in ids:
                    old = self._get_fact_tx(conn, fid)
                    if (
                        old is None
                        or old.valid_to is not None
                        or old.superseded_by is not None
                        or not old.is_expired(now)
                    ):
                        continue
                    conn.execute("UPDATE facts SET valid_to = expires_at WHERE id = ?", (fid,))
                    conn.execute(
                        "UPDATE relations SET valid_to = ? WHERE fact_id = ? AND valid_to IS NULL",
                        (old.expires_at, fid),
                    )
                    after = self._get_fact_tx(conn, fid)
                    self._audit(
                        conn,
                        "expire",
                        fid,
                        _snapshot(old),
                        _snapshot(after) if after else None,
                        reason,
                    )
                    done.append(fid)
                gen = self._after_fact_write(conn) if done else -1
            if done:
                self._np_apply(gen, [("retire", fid, None, _NEVER) for fid in done])
        return done

    def merge_fact(self, old_id: int, into_id: int, reason: str) -> bool:
        """Dedupe: supersede ``old_id`` by the existing fact ``into_id`` (no new row). The old
        fact's current relations move to ``into_id``. Returns False if either isn't current."""
        with self._write_lock:
            with self._tx() as conn:
                old = self._get_fact_tx(conn, old_id)
                into = self._get_fact_tx(conn, into_id)
                if old is None or into is None or old_id == into_id:
                    return False
                if not (old.is_current and into.is_current):
                    return False
                closed_at = max(into.created_at, old.created_at)
                conn.execute(
                    "UPDATE facts SET valid_to = ?, superseded_by = ? WHERE id = ?",
                    (closed_at, into_id, old_id),
                )
                conn.execute(
                    "UPDATE relations SET fact_id = ? WHERE fact_id = ? AND valid_to IS NULL",
                    (into_id, old_id),
                )
                after = self._get_fact_tx(conn, old_id)
                self._audit(
                    conn,
                    "merge",
                    old_id,
                    _snapshot(old),
                    _snapshot(after) if after else None,
                    reason,
                )
                gen = self._after_fact_write(conn)
            self._np_apply(gen, [("retire", old_id, None, _NEVER)])
        return True

    def repair_self_entity(
        self,
        self_id: int,
        entity_ids: Sequence[int],
        merges: Sequence[tuple[int, int]],
        reason: str,
    ) -> dict[str, Any]:
        """Fold ``entity_ids`` into the user's entity in one transaction (v0.3.1, D-055).

        Their names become aliases of ``self_id``; their facts and relations point at it (a
        relation that would link the user to itself is dropped, an exact duplicate of an open one
        too); each ``(duplicate, kept)`` pair in ``merges`` is merged like dedupe does. Everything
        is re-checked inside the transaction, so a second process running the same repair finds
        nothing left to do. Returns what was actually done."""
        done: dict[str, Any] = {"entities": [], "facts_moved": 0, "merges": []}
        retired: list[int] = []
        with self._write_lock:
            with self._tx() as conn:
                row = conn.execute(
                    "SELECT aliases FROM entities WHERE id = ?", (self_id,)
                ).fetchone()
                if row is None:
                    raise StoreError(f"entity {self_id} does not exist")
                aliases: list[str] = json.loads(row[0] or "[]")
                for eid in dict.fromkeys(int(i) for i in entity_ids):
                    ent = conn.execute(
                        "SELECT name, aliases FROM entities WHERE id = ?", (eid,)
                    ).fetchone()
                    if ent is None or eid == self_id:
                        continue
                    for name in [ent[0], *json.loads(ent[1] or "[]")]:
                        clean = " ".join(str(name).split())
                        if clean and _norm_name(clean) not in {
                            _norm_name(a) for a in [*aliases, "user"]
                        }:
                            aliases.append(clean)
                    done["facts_moved"] += conn.execute(
                        "SELECT count(*) FROM facts WHERE subject_id = ? AND valid_to IS NULL "
                        "AND superseded_by IS NULL",
                        (eid,),
                    ).fetchone()[0]
                    conn.execute(
                        "UPDATE facts SET subject_id = ? WHERE subject_id = ?", (self_id, eid)
                    )
                    conn.execute("UPDATE relations SET src_id = ? WHERE src_id = ?", (self_id, eid))
                    conn.execute("UPDATE relations SET dst_id = ? WHERE dst_id = ?", (self_id, eid))
                    conn.execute("DELETE FROM entities WHERE id = ?", (eid,))
                    done["entities"].append(eid)
                if not done["entities"]:
                    return done
                conn.execute(
                    "DELETE FROM relations WHERE src_id = ? AND dst_id = ?", (self_id, self_id)
                )
                conn.execute(
                    "DELETE FROM relations WHERE valid_to IS NULL AND EXISTS (SELECT 1 FROM "
                    "relations r2 WHERE r2.src_id = relations.src_id AND r2.rel = relations.rel "
                    "AND r2.dst_id = relations.dst_id AND r2.valid_to IS NULL "
                    "AND r2.id < relations.id)"
                )
                conn.execute(
                    "UPDATE entities SET aliases = ? WHERE id = ?",
                    (json.dumps(aliases, ensure_ascii=False), self_id),
                )
                for old_id, into_id in merges:
                    old = self._get_fact_tx(conn, old_id)
                    into = self._get_fact_tx(conn, into_id)
                    if old is None or into is None or old_id == into_id:
                        continue
                    if not (old.is_current and into.is_current):
                        continue
                    conn.execute(
                        "UPDATE facts SET valid_to = ?, superseded_by = ? WHERE id = ?",
                        (max(into.created_at, old.created_at), into_id, old_id),
                    )
                    conn.execute(
                        "UPDATE relations SET fact_id = ? WHERE fact_id = ? AND valid_to IS NULL",
                        (into_id, old_id),
                    )
                    after = self._get_fact_tx(conn, old_id)
                    self._audit(
                        conn,
                        "merge",
                        old_id,
                        _snapshot(old),
                        _snapshot(after) if after else None,
                        reason,
                    )
                    retired.append(old_id)
                    done["merges"].append((old_id, into_id))
                gen = self._after_fact_write(conn)
            self._np_apply(gen, [("retire", fid, None, _NEVER) for fid in retired])
        return done

    # ------------------------------------------------------------------ the user's names
    #: meta key: {"entity": user id, "names": {name: [fact ids that taught it]},
    #: "ignored": {name: [fact ids that may no longer teach it]}} (v0.3.1, D-055)
    _SELF_NAMES = "self_names"

    @staticmethod
    def _self_names_doc(raw: str | None) -> dict[str, Any]:
        try:
            doc = json.loads(raw) if raw else {}
        except ValueError:
            doc = {}
        if not isinstance(doc, dict):
            doc = {}
        doc.setdefault("names", {})
        doc.setdefault("ignored", {})
        return doc

    def self_name_sources(self) -> dict[str, Any]:
        """Learned names of the user and the facts that taught them (see ``_SELF_NAMES``)."""
        return self._self_names_doc(self.get_meta(self._SELF_NAMES))

    def _self_names_tx(self, conn: sqlite3.Connection) -> dict[str, Any]:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (self._SELF_NAMES,)).fetchone()
        return self._self_names_doc(str(row[0]) if row else None)

    def _put_self_names_tx(self, conn: sqlite3.Connection, doc: dict[str, Any]) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            (self._SELF_NAMES, json.dumps(doc, ensure_ascii=False, sort_keys=True)),
        )

    def learn_self_names(self, self_id: int, found: Mapping[str, Sequence[int]]) -> list[str]:
        """Record names of the user taught by facts: each becomes an alias of ``self_id`` (if it
        isn't one) and its fact ids are kept, so forgetting them takes the name back. A name a
        user removed is not learned again from the same facts. Returns the new aliases."""
        added: list[str] = []
        with self._write_lock, self._tx() as conn:
            row = conn.execute("SELECT aliases FROM entities WHERE id = ?", (self_id,)).fetchone()
            if row is None:
                raise StoreError(f"entity {self_id} does not exist")
            aliases: list[str] = json.loads(row[0] or "[]")
            before = self._self_names_tx(conn)
            doc = {**before, "entity": self_id}
            names: dict[str, list[int]] = {k: list(v) for k, v in doc["names"].items()}
            ignored = {_norm_name(k): set(v) for k, v in doc["ignored"].items()}
            for name, ids in found.items():
                clean = " ".join(name.split())
                key = _norm_name(clean)
                if not key:
                    continue
                fresh = [int(i) for i in ids if int(i) not in ignored.get(key, set())]
                if not fresh:
                    continue
                label = next((k for k in names if _norm_name(k) == key), clean)
                names[label] = sorted({*names.get(label, []), *fresh})
                if key not in {_norm_name(a) for a in [*aliases, "user"]}:
                    aliases.append(clean)
                    added.append(clean)
            doc["names"] = names
            if added:
                conn.execute(
                    "UPDATE entities SET aliases = ? WHERE id = ?",
                    (json.dumps(aliases, ensure_ascii=False), self_id),
                )
            if doc != before:
                self._put_self_names_tx(conn, doc)
        return added

    def remove_self_name(self, self_id: int, name: str) -> bool:
        """Take a name away from the user: drop the alias, and keep the facts that taught it
        from teaching it again (a new fact that states it still can). False if not an alias."""
        key = _norm_name(name)
        with self._write_lock, self._tx() as conn:
            row = conn.execute("SELECT aliases FROM entities WHERE id = ?", (self_id,)).fetchone()
            if row is None or not key:
                return False
            aliases: list[str] = json.loads(row[0] or "[]")
            keep = [a for a in aliases if _norm_name(a) != key]
            doc = self._self_names_tx(conn)
            taught = [i for k, ids in doc["names"].items() if _norm_name(k) == key for i in ids]
            doc["names"] = {k: v for k, v in doc["names"].items() if _norm_name(k) != key}
            if taught:
                label = next((k for k in doc["ignored"] if _norm_name(k) == key), name)
                doc["ignored"][label] = sorted({*doc["ignored"].get(label, []), *taught})
            if keep == aliases and not taught:
                return False
            conn.execute(
                "UPDATE entities SET aliases = ? WHERE id = ?",
                (json.dumps(keep, ensure_ascii=False), self_id),
            )
            self._put_self_names_tx(conn, doc)
        return True

    def _forget_self_names_tx(self, conn: sqlite3.Connection, deleted: Sequence[int]) -> None:
        """Forgetting the last fact that taught a name of the user takes the name back."""
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (self._SELF_NAMES,)).fetchone()
        if row is None:
            return
        doc = self._self_names_doc(str(row[0]))
        gone = set(deleted)
        dropped: list[str] = []
        names: dict[str, list[int]] = {}
        for name, ids in doc["names"].items():
            left = [i for i in ids if i not in gone]
            if ids and not left:
                dropped.append(name)
            else:
                names[name] = left
        ignored = {
            k: left
            for k, ids in doc["ignored"].items()
            if (left := [i for i in ids if i not in gone])
        }
        if names == doc["names"] and ignored == doc["ignored"]:
            return
        doc["names"], doc["ignored"] = names, ignored
        self_id = doc.get("entity")
        if dropped and isinstance(self_id, int):
            ent = conn.execute("SELECT aliases FROM entities WHERE id = ?", (self_id,)).fetchone()
            if ent is not None:
                keys = {_norm_name(n) for n in dropped}
                aliases = [a for a in json.loads(ent[0] or "[]") if _norm_name(a) not in keys]
                conn.execute(
                    "UPDATE entities SET aliases = ? WHERE id = ?",
                    (json.dumps(aliases, ensure_ascii=False), self_id),
                )
        self._put_self_names_tx(conn, doc)

    def retention_candidates(self, before: str) -> list[tuple[Episode, list[str]]]:
        """Episodes older than ``before`` that extraction is finished with (never pending), not
        yet summarized: (episode, texts of the facts it produced)."""
        rows = (
            self._r()
            .execute(
                "SELECT e.id, e.session_id, e.role, e.text, e.ts, e.extracted "
                "FROM episodes e WHERE e.ts < ? AND e.extracted != 0 AND e.summarized = 0 "
                f"AND NOT {_PAIRED_WITH_PENDING} ORDER BY e.id",
                (before,),
            )
            .fetchall()
        )
        out: list[tuple[Episode, list[str]]] = []
        for chunk_start in range(0, len(rows), _CHUNK):
            chunk = rows[chunk_start : chunk_start + _CHUNK]
            ids = [int(r[0]) for r in chunk]
            produced: dict[int, list[str]] = {}
            for fid_ep, text in self._r().execute(
                f"SELECT source_episode, text FROM facts WHERE source_episode IN "
                f"({_qmarks(len(ids))}) ORDER BY id",
                ids,
            ):
                produced.setdefault(int(fid_ep), []).append(str(text))
            for r in chunk:
                ep = Episode(int(r[0]), r[1], r[2], r[3], r[4], int(r[5]))
                out.append((ep, produced.get(ep.id or 0, [])))
        return out

    def summarize_episodes(self, summaries: Mapping[int, str]) -> int:
        """Replace episode text with a summary and mark it summarized (never pending ones)."""
        if not summaries:
            return 0
        n = 0
        with self._tx() as conn:
            for eid, text in summaries.items():
                cur = conn.execute(
                    "UPDATE episodes SET text = ?, summarized = 1 WHERE id = ? AND extracted != 0 "
                    "AND (text != ? OR ? = ?)",  # forgotten since the summary was planned
                    (text, int(eid), FORGOTTEN, text, FORGOTTEN),
                )
                n += cur.rowcount
        return n

    def delete_episodes(self, episode_ids: Sequence[int]) -> int:
        """Delete finished episodes that no fact points to (never pending ones)."""
        ids = list(dict.fromkeys(int(i) for i in episode_ids))
        n = 0
        if not ids:
            return 0
        with self._tx() as conn:
            for chunk in _chunks(ids):
                q = _qmarks(len(chunk))
                cur = conn.execute(
                    f"DELETE FROM episodes WHERE id IN (SELECT e.id FROM episodes e "
                    f"WHERE e.id IN ({q}) AND e.extracted != 0 AND NOT {_PAIRED_WITH_PENDING} "
                    f"AND e.id NOT IN (SELECT source_episode FROM facts "
                    f"WHERE source_episode IN ({q})))",
                    chunk + chunk,
                )
                n += cur.rowcount
        return n

    # ================================================================== local metrics (v0.3)
    def add_metric(
        self, kind: str, ms: float | None, n: int | None, status: str, ts: str | None = None
    ) -> None:
        """One timing row for ``hearth report``. Call from the writer, never inline."""
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO metrics(ts, kind, ms, n, status) VALUES (?, ?, ?, ?, ?)",
                (ts or utc_now(), kind, ms, n, status),
            )

    def metrics_since(self, since: str) -> list[tuple[str, str, float | None, int | None, str]]:
        rows = self._r().execute(
            "SELECT ts, kind, ms, n, status FROM metrics WHERE ts >= ? ORDER BY id", (since,)
        )
        return [(r[0], r[1], r[2], r[3], r[4]) for r in rows.fetchall()]

    def prune_metrics(self, before: str, keep_max: int = 50_000) -> int:
        """Drop rows older than ``before``, and the oldest beyond ``keep_max``."""
        with self._tx() as conn:
            n = conn.execute("DELETE FROM metrics WHERE ts < ?", (before,)).rowcount
            n += conn.execute(
                "DELETE FROM metrics WHERE id <= (SELECT max(id) FROM metrics) - ?", (keep_max,)
            ).rowcount
        return n

    def field_counts(self) -> dict[str, Any]:
        """Counts for ``hearth report``: numbers only, never text."""
        conn = self._r()

        def scalar(sql: str) -> int:
            return int(conn.execute(sql).fetchone()[0])

        def grouped(sql: str) -> dict[str, int]:
            return {str(k): int(v) for k, v in conn.execute(sql).fetchall()}

        return {
            "facts_total": scalar("SELECT count(*) FROM facts"),
            "facts_current": scalar(f"SELECT count(*) FROM facts f WHERE {_CURRENT}"),
            "facts_current_by_kind": grouped(
                f"SELECT f.kind, count(*) FROM facts f WHERE {_CURRENT} GROUP BY 1 ORDER BY 1"
            ),
            "facts_current_by_durability": grouped(
                f"SELECT f.durability, count(*) FROM facts f WHERE {_CURRENT} GROUP BY 1"
            ),
            "facts_superseded": scalar(
                "SELECT count(*) FROM facts WHERE superseded_by IS NOT NULL"
            ),
            "facts_expired": scalar(
                "SELECT count(*) FROM facts WHERE superseded_by IS NULL AND expires_at IS NOT NULL "
                f"AND (valid_to = expires_at OR (valid_to IS NULL AND expires_at <= {_NOW_SQL}))"
            ),
            "facts_retracted": scalar(
                "SELECT count(*) FROM facts WHERE valid_to IS NOT NULL AND superseded_by IS NULL "
                "AND (expires_at IS NULL OR valid_to != expires_at)"
            ),
            "audit_ops": grouped("SELECT op, count(*) FROM audit GROUP BY 1 ORDER BY 1"),
            "entities": scalar("SELECT count(*) FROM entities"),
            "relations_current": scalar(f"SELECT count(*) FROM relations r WHERE {_CURRENT_REL}"),
            "relations_total": scalar("SELECT count(*) FROM relations"),
            "episodes_total": scalar("SELECT count(*) FROM episodes"),
            "episodes_user": scalar("SELECT count(*) FROM episodes WHERE role = 'user'"),
            "episodes_pending": scalar("SELECT count(*) FROM episodes WHERE extracted = 0"),
            "episodes_extracted": scalar(
                "SELECT count(*) FROM episodes WHERE role = 'user' AND extracted = 1"
            ),
            "episodes_gated": grouped(
                "SELECT coalesce(gate_reason, 'unrecorded'), count(*) FROM episodes "
                "WHERE extracted = 2 GROUP BY 1 ORDER BY 2 DESC"
            ),
            "episodes_summarized": scalar("SELECT count(*) FROM episodes WHERE summarized = 1"),
            "episodes_forgotten": scalar(
                "SELECT count(*) FROM episodes WHERE text = '[forgotten]'"
            ),
        }

    def mark_recalled(self, fact_ids: Sequence[int], ts: str | None = None) -> None:
        ids = list(dict.fromkeys(int(i) for i in fact_ids))
        if not ids:
            return
        when = ts or utc_now()
        with self._tx() as conn:
            for chunk in _chunks(ids):
                conn.execute(
                    f"UPDATE facts SET recall_count = recall_count + 1, last_recalled = ? "
                    f"WHERE id IN ({_qmarks(len(chunk))})",
                    [when, *chunk],
                )

    # ================================================================== facts: reads
    def get_facts(self, ids: Sequence[int]) -> list[Fact]:
        order = list(dict.fromkeys(int(i) for i in ids))
        found: dict[int, Fact] = {}
        for chunk in _chunks(order):
            rows = (
                self._r()
                .execute(
                    f"SELECT {_FACT_COLS} FROM facts f WHERE f.id IN ({_qmarks(len(chunk))})", chunk
                )
                .fetchall()
            )
            for row in rows:
                found[int(row[0])] = _row_to_fact(row)
        return [found[i] for i in order if i in found]

    def find_fact(self, text: str, subject_id: int | None, current_only: bool = True) -> int | None:
        clean = " ".join(text.split())
        cond = f"AND {_CURRENT}" if current_only else ""
        row = (
            self._r()
            .execute(
                f"SELECT f.id FROM facts f WHERE lower(f.text) = lower(?) AND f.subject_id IS ? {cond} "
                "ORDER BY f.id DESC LIMIT 1",
                (clean, subject_id),
            )
            .fetchone()
        )
        return int(row[0]) if row else None

    def facts_about(self, entity_id: int, current_only: bool = True) -> list[Fact]:
        cond = f"AND {_CURRENT}" if current_only else ""
        rows = (
            self._r()
            .execute(
                f"SELECT {_FACT_COLS} FROM facts f WHERE f.subject_id = ? {cond} "
                "ORDER BY f.created_at, f.id",
                (entity_id,),
            )
            .fetchall()
        )
        return [_row_to_fact(r) for r in rows]

    def timeline(self, entity_id: int) -> list[Fact]:
        return self.facts_about(entity_id, current_only=False)

    def all_facts(self, current_only: bool = False) -> list[Fact]:
        cond = f"WHERE {_CURRENT}" if current_only else ""
        rows = (
            self._r().execute(f"SELECT {_FACT_COLS} FROM facts f {cond} ORDER BY f.id").fetchall()
        )
        return [_row_to_fact(r) for r in rows]

    def get_embeddings(self, ids: Sequence[int]) -> dict[int, Vector]:
        out: dict[int, Vector] = {}
        for chunk in _chunks(list(dict.fromkeys(int(i) for i in ids))):
            rows = (
                self._r()
                .execute(
                    f"SELECT fact_id, embedding FROM fact_embeddings "
                    f"WHERE fact_id IN ({_qmarks(len(chunk))})",
                    chunk,
                )
                .fetchall()
            )
            for fid, blob in rows:
                out[int(fid)] = np.frombuffer(blob, dtype="<f4").astype(np.float32)
        return out

    # ================================================================== search
    def search_text(self, query: str, k: int, current_only: bool = True) -> list[tuple[int, float]]:
        match = sanitize_fts_query(query)
        if not match or k <= 0:
            return []
        cond = f"AND {_CURRENT}" if current_only else ""
        rows = (
            self._r()
            .execute(
                "SELECT f.id, bm25(facts_fts) AS score FROM facts_fts "
                f"JOIN facts f ON f.id = facts_fts.rowid WHERE facts_fts MATCH ? {cond} "
                "ORDER BY score LIMIT ?",
                (match, k),
            )
            .fetchall()
        )
        return [(int(r[0]), float(r[1])) for r in rows]

    def _vec_state(self, conn: sqlite3.Connection) -> tuple[int, bool]:
        meta = dict(
            conn.execute("SELECT key, value FROM meta WHERE key IN ('vec_gen', 'vec_dirty')")
        )
        return int(meta.get("vec_gen", "0")), meta.get("vec_dirty", "0") == "1"

    def search_vector(
        self, embedding: Vector, k: int, current_only: bool = True
    ) -> list[tuple[int, float]]:
        if k <= 0:
            return []
        vec = self._vector(embedding)
        conn = self._r()
        gen, dirty = self._vec_state(conn)
        if self._use_vec and not dirty:
            return self._search_sqlite_vec(conn, vec, k, current_only)
        if self._use_vec and dirty:
            # Another (NumPy-mode) process wrote facts; the vec0 index is stale until our next
            # write rebuilds it. Never write on the read path, so answer from the BLOBs instead.
            log.debug("facts_vec is stale; answering from fact_embeddings")
        return self._search_numpy(conn, vec, k, current_only, gen)

    def _search_sqlite_vec(
        self, conn: sqlite3.Connection, vec: Vector, k: int, current_only: bool
    ) -> list[tuple[int, float]]:
        blob = _to_blob(vec)
        fetch = min(k * 4 if current_only else k, _VEC_MAX_K)
        while True:
            rows = conn.execute(
                "SELECT rowid, distance FROM facts_vec WHERE embedding MATCH ? AND k = ? "
                "ORDER BY distance",
                (blob, fetch),
            ).fetchall()
            hits = [(int(r[0]), float(r[1])) for r in rows]
            if current_only and hits:
                keep = self._current_ids(conn, [h[0] for h in hits])
                hits = [h for h in hits if h[0] in keep]
            if len(hits) >= k or len(rows) < fetch or fetch >= _VEC_MAX_K:
                return hits[:k]
            fetch = min(fetch * 4, _VEC_MAX_K)

    def _current_ids(self, conn: sqlite3.Connection, ids: Sequence[int]) -> set[int]:
        keep: set[int] = set()
        for chunk in _chunks(ids):
            rows = conn.execute(
                f"SELECT f.id FROM facts f WHERE f.id IN ({_qmarks(len(chunk))}) AND {_CURRENT}",
                chunk,
            ).fetchall()
            keep.update(int(r[0]) for r in rows)
        return keep

    def _load_numpy_index(self, conn: sqlite3.Connection, gen: int) -> _NumpyIndex:
        """Full reload from fact_embeddings (call with ``_np_lock`` held)."""
        rows = conn.execute(
            "SELECT e.fact_id, e.embedding, "
            "(f.valid_to IS NULL AND f.superseded_by IS NULL), f.expires_at "
            "FROM fact_embeddings e JOIN facts f ON f.id = e.fact_id ORDER BY e.fact_id"
        ).fetchall()
        dim = self.embedding_dim
        if rows:
            ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
            matrix = np.frombuffer(b"".join(r[1] for r in rows), dtype="<f4").reshape(-1, dim)
            current = np.fromiter((bool(r[2]) for r in rows), dtype=bool, count=len(rows))
            expires = np.fromiter((_epoch(r[3]) for r in rows), dtype=np.float64, count=len(rows))
        else:
            ids = np.empty(0, dtype=np.int64)
            matrix = np.empty((0, dim), dtype=np.float32)
            current = np.empty(0, dtype=bool)
            expires = np.empty(0, dtype=np.float64)
        self.np_reloads += 1
        return _NumpyIndex(gen, dim, ids, matrix, current, expires)

    def _search_numpy(
        self, conn: sqlite3.Connection, vec: Vector, k: int, current_only: bool, gen: int
    ) -> list[tuple[int, float]]:
        # Held for the search too: own-process writes patch the arrays in place (D-021).
        with self._np_lock:
            idx = self._np_index
            if idx is None or idx.gen != gen:
                idx = self._np_index = self._load_numpy_index(conn, gen)
            return idx.search(vec, k, current_only)

    # ================================================================== embeddings
    def reset_embeddings(self, model_name: str, dim: int, embeddings: Mapping[int, Vector]) -> None:
        old_dim = self.embedding_dim
        self.embedding_dim = int(dim)
        try:
            vecs = {int(fid): self._vector(v) for fid, v in embeddings.items()}
        except StoreError:
            self.embedding_dim = old_dim
            raise
        with self._tx() as conn:
            known = {int(r[0]) for r in conn.execute("SELECT id FROM facts")}
            missing = known - vecs.keys()
            if missing:
                self.embedding_dim = old_dim
                raise StoreError(f"reset_embeddings is missing vectors for {len(missing)} facts")
            conn.execute("DELETE FROM fact_embeddings")
            conn.executemany(
                "INSERT INTO fact_embeddings(fact_id, embedding) VALUES (?, ?)",
                [(fid, _to_blob(v)) for fid, v in vecs.items() if fid in known],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                [("embedding_model", model_name), ("embedding_dim", str(dim))],
            )
            if self._use_vec:
                self._rebuild_vec_table(conn, recreate=True)
            elif self._vec_table_exists(conn):
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('vec_dirty', '1')")
            self._after_fact_write(conn)
        self.embedding_model = model_name
        with self._np_lock:
            self._np_index = None  # every vector changed; rebuild on next search

    # ================================================================== profile + stats
    _RESERVED_META = frozenset(
        {
            "embedding_model",
            "embedding_dim",
            "created_at",
            "hearth_version",
            "vec_gen",
            "vec_dirty",
            "self_names",
        }
    )

    def get_meta(self, key: str) -> str | None:
        row = self._r().execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        if key in self._RESERVED_META:
            raise StoreError(f"meta key {key!r} is managed by the store")
        with self._tx() as conn:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    def get_profile(self, key: str = "core") -> str | None:
        row = self._r().execute("SELECT text FROM profile WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else None

    def set_profile(self, text: str, key: str = "core") -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO profile(key, text, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET text = excluded.text, updated_at = excluded.updated_at",
                (key, text, utc_now()),
            )

    def stats(self) -> dict[str, Any]:
        conn = self._r()

        def scalar(sql: str) -> int:
            return int(conn.execute(sql).fetchone()[0])

        size = 0
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{self.path}{suffix}")
            if p.exists():
                size += p.stat().st_size
        return {
            "db_path": str(self.path),
            "db_size_bytes": size,
            "schema_version": current_version(conn),
            "vector_backend": self.vector_backend,
            "sqlite_version": sqlite3.sqlite_version,
            "sqlite_vec_version": self.sqlite_vec_version,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "facts_total": scalar("SELECT count(*) FROM facts"),
            "facts_current": scalar(f"SELECT count(*) FROM facts f WHERE {_CURRENT}"),
            "facts_temporary": scalar(
                f"SELECT count(*) FROM facts f WHERE {_CURRENT} AND f.durability = 'temporary'"
            ),
            # expired but not yet closed by consolidation (already excluded from recall)
            "facts_expired_open": scalar(
                "SELECT count(*) FROM facts f WHERE f.valid_to IS NULL "
                f"AND f.superseded_by IS NULL AND f.expires_at <= {_NOW_SQL}"
            ),
            "entities": scalar("SELECT count(*) FROM entities"),
            "relations": scalar("SELECT count(*) FROM relations"),
            "episodes": scalar("SELECT count(*) FROM episodes"),
            "episodes_pending": scalar("SELECT count(*) FROM episodes WHERE extracted = 0"),
            "episodes_skipped": dict(
                conn.execute(
                    "SELECT coalesce(gate_reason, 'unrecorded'), count(*) FROM episodes "
                    "WHERE extracted = 2 GROUP BY 1 ORDER BY 2 DESC"
                ).fetchall()
            ),
            "audit_rows": scalar("SELECT count(*) FROM audit"),
        }
