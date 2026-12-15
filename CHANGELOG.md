# Changelog

One entry per release. Numbers come from committed files under [`bench/results/`](bench/results/) (see [docs/benchmarks.md](docs/benchmarks.md)); design decisions are in [docs/decisions.md](docs/decisions.md).

## v0.3.0 (unreleased)

Upgrading migrates the database to schema v2. Hearth backs the database up to `memory.db.bak-v1-<timestamp>` first. See [docs/hermes.md](docs/hermes.md) for upgrade and rollback steps. v0.2.x refuses a v2 database, so rolling back means restoring that backup.

**Extraction quality**
- Device commands ("turn off the lights") never reach the extractor (D-045).
- Extraction prompt v2 is written for a 9B local model, with an eval set and `bench/extract_eval.py` (D-046).
- Temporary facts ("I'm in Chicago this week") carry an expiry. Recall hides them once they expire, and consolidation closes them (D-047).
- The Hermes provider fails closed: on any setup error it logs a WARNING on `hermes_plugins.hearth` and Hermes carries on without memory (D-048).

**Consolidation**
- A nightly job (first activity after `consolidate_hour`, or `hearth consolidate`) runs these steps:
  - closes expired facts;
  - merges near-duplicates, with guards against merging different names, numbers, negations or people;
  - summarizes or deletes old episodes;
  - rebuilds the profile (D-049).

**Recall**
- Graph hop: when a query asks about a relationship ("where does my sister live"), recall follows the relation to the related person's facts (D-050).

**Tools**
- `hearth facts` lists what Hearth knows.
- `hearth export-obsidian <vault>` writes one-way notes under `<vault>/Hearth/` and never touches other notes (D-051).
- `hearth consolidate [--dry-run]` runs the consolidation job by hand.
- `hearth report [--out FILE]` gives a snapshot of live use. It contains counts and timings only, never fact or episode text. Its timings come from a local metrics table that is never sent anywhere (D-053).

**Evidence**
- Every bench and eval writes the same result-file schema: git commit, command, config, dataset hash, model details, and raw per-item results. Writing into `bench/results/` from an uncommitted tree is refused (D-053).
- `bench/consolidate_bench.py` measures the consolidation job on a planted 10k-fact database.
- `bench/check_readme.py` (run by the test suite) fails when a number in the README's results table doesn't match the result file it cites. Hand-read numbers are recorded as `bench/results/manual-*.json` and labeled "(manual)".
- `bench/recall_compare.py` scores several releases on several versions of the eval set. The v0.3 recall set grew from 41 to 45 queries; on the old set v0.3 scores the same as v0.2.2 (D-054).

**CI**
- `hermes plugins validate` runs against a real Hermes Agent v0.23.2 (D-052).

## v0.2.2 (2026-11-16)

- Fix: Hearth never loaded under Hermes's memory loader ("loaded but no provider instance found"). The adapter now uses absolute imports and keeps its process-wide state in one canonical module (D-042).
- CI loads Hearth with a real Hermes Agent v0.23.2.
- Nothing in the source looks like a secret to scanners (D-043).

## v0.2.1 (2026-11-16)

- Install with `hermes plugins install` (D-037).
- Provider status is stored in the database and shown by `hearth stats` and `hearth doctor`. Logs go to `hermes_plugins.hearth` (D-038).
- Gate follow-ups: assistant instructions are extracted, and lookups that only name a place are skipped (D-039).
- CI tests Python 3.14 (D-040).

## v0.2.0 (2026-11-16)

- Hermes Agent memory provider (D-028).
- Background fact extraction through any OpenAI-compatible endpoint or the user's Hermes model. `observe_turn` never waits on the LLM (D-031, D-035).
- Personal-query prefetch gate. On the labelled set, false injection on small talk fell from 90% to 10% (D-029).
- Secrets are scrubbed before anything reaches an LLM.

## v0.1.0 (2026-11-16)

- Core store: SQLite with FTS5 and vectors (sqlite-vec or NumPy). Hybrid recall with score fusion. Hard-delete forget.
- CLI (`init`, `doctor`, `remember`, `recall`, `forget`, `stats`, `import-hermes`, `reindex`, `bench latency`), MCP server and Python API.
- Follow-up (#2): NumPy became the default vector backend after the mini PC run. At 10k facts, warm recall was 23.0 / 31.0 ms p50/p95 with NumPy and 43.2 / 53.6 ms with sqlite-vec (`bench/results/minipc-numpy.json`, `minipc-sqlite-vec.json`).
