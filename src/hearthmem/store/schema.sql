-- Hearth schema, version 1. Applied by migrations.py (PRAGMA user_version).
-- All timestamps are ISO-8601 UTC strings. All primary keys are INTEGER.

CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);  -- embedding_model, embedding_dim, created_at, hearth_version, vec_gen, vec_dirty

CREATE TABLE IF NOT EXISTS entities (
  id         INTEGER PRIMARY KEY,
  name       TEXT NOT NULL,
  type       TEXT NOT NULL DEFAULT 'thing'
             CHECK (type IN ('person','place','org','device','project','pet','thing','self')),
  aliases    TEXT NOT NULL DEFAULT '[]',          -- JSON array of strings
  created_at TEXT NOT NULL,
  UNIQUE (name, type)
);

CREATE TABLE IF NOT EXISTS episodes (
  id          INTEGER PRIMARY KEY,
  session_id  TEXT NOT NULL,
  role        TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
  text        TEXT NOT NULL,
  ts          TEXT NOT NULL,
  extracted   INTEGER NOT NULL DEFAULT 0,          -- 0 = pending, 1 = done, 2 = skipped by gate
  summarized  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id, ts);
CREATE INDEX IF NOT EXISTS idx_episodes_pending ON episodes(extracted) WHERE extracted = 0;

CREATE TABLE IF NOT EXISTS facts (
  id             INTEGER PRIMARY KEY,
  text           TEXT NOT NULL,
  subject_id     INTEGER REFERENCES entities(id) ON DELETE SET NULL,
  kind           TEXT NOT NULL DEFAULT 'attribute'
                 CHECK (kind IN ('attribute','preference','event','plan','relationship','instruction')),
  confidence     REAL NOT NULL DEFAULT 1.0,
  valid_from     TEXT,
  valid_to       TEXT,
  superseded_by  INTEGER REFERENCES facts(id) ON DELETE SET NULL,
  source_episode INTEGER REFERENCES episodes(id) ON DELETE SET NULL,
  created_at     TEXT NOT NULL,
  last_recalled  TEXT,
  recall_count   INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_facts_current ON facts(subject_id) WHERE valid_to IS NULL AND superseded_by IS NULL;

CREATE TABLE IF NOT EXISTS relations (
  id         INTEGER PRIMARY KEY,
  src_id     INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
  rel        TEXT NOT NULL,
  dst_id     INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
  fact_id    INTEGER REFERENCES facts(id) ON DELETE CASCADE,
  valid_from TEXT,
  valid_to   TEXT
);
CREATE INDEX IF NOT EXISTS idx_rel_src ON relations(src_id);
CREATE INDEX IF NOT EXISTS idx_rel_dst ON relations(dst_id);
CREATE INDEX IF NOT EXISTS idx_rel_fact ON relations(fact_id);

CREATE TABLE IF NOT EXISTS profile (
  key        TEXT PRIMARY KEY,
  text       TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit (
  id      INTEGER PRIMARY KEY,
  op      TEXT NOT NULL CHECK (op IN ('add','update','delete','forget','merge','decay')),
  fact_id INTEGER,                                 -- no FK: must survive hard deletes
  before  TEXT,
  after   TEXT,
  reason  TEXT,
  ts      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_fact ON audit(fact_id);

-- Canonical embedding storage for every fact (float32 BLOB, L2-normalized).
-- Always written, whichever vector backend is active, so that facts_vec can be
-- rebuilt and a DB can move between machines with and without sqlite-vec.
CREATE TABLE IF NOT EXISTS fact_embeddings (
  fact_id   INTEGER PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
  embedding BLOB NOT NULL
);

-- Keyword index (external content, kept in sync by triggers)
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
  text, content='facts', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
  INSERT INTO facts_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
  INSERT INTO facts_fts(facts_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE OF text ON facts BEGIN
  INSERT INTO facts_fts(facts_fts, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO facts_fts(rowid, text) VALUES (new.id, new.text);
END;

-- Seed the primary user.
INSERT OR IGNORE INTO entities (name, type, aliases, created_at)
VALUES ('user', 'self', '[]',strftime('%Y-%m-%dT%H:%M:%SZ', 'now'));

-- facts_vec (sqlite-vec vec0) is created in code with the configured dimension.
