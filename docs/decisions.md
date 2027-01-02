# Hearth: decision log

Short records of every non-obvious choice made while building. Newest last.
Format: **D-NNN: title** · milestone · status (accepted / deviation from spec / open), then context, decision, and consequences.

> Entries that a later decision replaced are marked **superseded** and point to their replacement. "Spec" and "HANDOFF §" refer to the private build spec. The review round after v0.1 starts at D-020.

---

## v0.1: Core store + MCP

### D-001: Keep private planning docs out of git · v0.1 · accepted (owner request; narrowed in review)
- **Context:** The owner asked that all docs, `CLAUDE.md`, and the handoff file stay out of git. HANDOFF §4 lists `docs/architecture.md`, `docs/hermes.md`, and `docs/benchmarks.md` as repo files.
- **Decision:** `.gitignore` ignores `docs/`, `CLAUDE.md`, and `HANDOFF.md`. None of these were tracked, so no `git rm --cached` was needed.
- **Consequence:** User-facing docs that should ship (hermes.md in v0.2, benchmarks.md in v0.4) would have needed un-ignore rules.
- **Update (review):** `.gitignore` now lists only the private files: `CLAUDE.md`, `docs/HANDOFF.md`, `docs/v*-handoff.md`, and `docs/*-review*.md`. `architecture.md` and this log are public, as `hermes.md` and `benchmarks.md` will be.

### D-002: pip + venv instead of uv · v0.1 · accepted
- **Context:** `uv` is not installed on the dev laptop. HANDOFF §5 allows plain pip.
- **Decision:** `pyproject.toml` uses the standard hatchling backend. Dev setup is `python -m venv .venv && pip install -e ".[dev,mcp]"`. CI uses `pip` too, so CI and the laptop run the same path.

### D-003: MCP SDK is v2, so use `MCPServer`, not `FastMCP` · v0.1 · [VERIFY] resolved, deviation from spec
- **Context:** The spec says `mcp>=1.0` with `FastMCP`. Installing `mcp` today gives **2.3.0**. Importing `mcp.server.fastmcp` there raises "FastMCP was renamed to MCPServer (`from mcp.server.mcpserver import MCPServer`)".
- **Decision:** Pin `mcp>=2,<3` and use `MCPServer`. `run(transport="stdio" | "streamable-http", host=, port=)` is the same shape as before.
- **Consequence:** `mcp` 2.x pulls in `httpx2`, `starlette`, `uvicorn`, and others as transitive deps. They are only in the `mcp` extra, not the core install.

### D-004: Prepend the bge query instruction ourselves · v0.1 · [VERIFY] resolved
- **Context:** The spec asks to confirm whether fastembed applies bge's retrieval prefix. In fastembed 0.9.1, `TextEmbeddingBase.query_embed` just calls `self.embed(...)`, and the ONNX bge model doesn't override it, so **no prefix is applied**. `passage_embed` and `query_embed` both exist.
- **Decision:** For `BAAI/bge-*` models, `FastEmbedEmbedder.embed_query` prepends `"Represent this sentence for searching relevant passages: "`, then calls `query_embed`. Passages get no prefix. Vectors are L2-normalized in our code.

### D-005: Hermes memory file format (for `import-hermes`) · v0.1 · [VERIFY] resolved, deviation from spec
- **Context:** The spec says "line-per-fact import of USER.md / MEMORY.md". Hermes source (`tools/memory_tool_store.py`) shows files at `<hermes_home>/memories/{USER,MEMORY}.md`, with entries joined by `ENTRY_DELIMITER = "\n§\n"`. Entries can span several lines, and the files have no header.
- **Decision:** `import-hermes` looks in `<home>/memories/` first, then falls back to `<home>/`. It splits on `§` when present, and otherwise falls back to line-per-fact (the spec's behaviour, for hand-written files). It strips markdown bullets and skips headings. USER.md entries become `attribute` facts about `user`. MEMORY.md entries become `attribute` facts about `user` at confidence 0.9, because they are the agent's notes rather than the user's own words. Re-running the import is idempotent (see D-011).
- **Not verified:** the default `get_hermes_home()` on native Windows (the README suggests `%LOCALAPPDATA%\hermes`). The owner passes `--hermes-home` explicitly, so v0.1 doesn't depend on it.

### D-006: Always store embeddings as BLOBs; `facts_vec` is a rebuildable index · v0.1 · accepted (extends spec)
- **Context:** The spec makes `fact_embeddings` the fallback *only* when sqlite-vec fails to load. But the owner's laptop loads sqlite-vec, while Hermes's venv on the mini PC might not, and both may open the same DB (HANDOFF §16 q3). A vec0-only DB can't be read or updated on a host without sqlite-vec.
- **Decision:** `fact_embeddings` (float32 BLOB) is in `schema.sql` and is always written. When sqlite-vec is active, `facts_vec` (vec0) is written too. A NumPy-mode writer that sees a `facts_vec` table sets `meta.vec_dirty = 1`. A sqlite-vec host rebuilds `facts_vec` from the BLOBs on its next open. Until then it answers vector queries from the BLOBs, which is a read-only fallback, so the read path never writes.
- **Cost:** about 1.5 KB extra per fact at dim 384 (about 15 MB at 10k facts). Tests cover moving a DB between backends.

### D-007: NumPy index caches on a `vec_gen` counter · v0.1 · accepted (extended by D-021)
- Brute-force search keeps a cached `(ids, matrix, current_mask)` copy of `fact_embeddings`. Every fact-mutating transaction bumps `meta.vec_gen`. Each search reads that one row and reloads the matrix only when the counter has changed. The counter lives in the DB, not in process memory, so this also works across processes.

### D-008: Connection model: one locked write connection, per-thread read connections · v0.1 · accepted
- The spec says the writer thread owns the write connection. In v0.1, writes such as `remember` also come from the CLI and MCP threads, so the write connection is shared behind an `RLock` with `BEGIN IMMEDIATE`. Read connections live in `threading.local` and run in autocommit mode, so they never hold a stale snapshot. `busy_timeout = 5000` covers other processes. A test runs 4 reader threads during 150 writes, and another test runs two store instances on one file.

### D-009: "Forget" also covers on-disk remnants · v0.1 · accepted (extends spec)
- **Context:** Deleting rows isn't enough. SQLite leaves old content in free pages and the WAL, FTS5 keeps deleted terms in old segments until they merge, and earlier `add`/`update` audit rows still hold snapshots and free-text `reason`s that quote the fact.
- **Decision:** All connections set `PRAGMA secure_delete = ON`. `forget` runs, in one transaction: delete relations, embeddings, the vec0 row, and the fact (the FTS trigger fires). It then scrubs every audit row whose `fact_id`, `before.id` or `after.id` matches, setting the snapshot to `{id, sha256}` and the reason to `[forgotten]`. It writes the `forget` audit row with `before={id, sha256}` and `after=NULL`, and finishes with an FTS5 `optimize`. After commit it runs a best-effort `wal_checkpoint(TRUNCATE)`.
- **Verified by tests:** after forget and close, the raw `.db` and `-wal` bytes contain neither the fact text nor the forgotten vector, on both backends.
- **Resolved (review):** forget also sets the fact's `source_episode` text to `'[forgotten]'` and `extracted = 1`, so v0.2 re-extraction or v0.3 consolidation can't bring the fact back. The rest of that turn's text is lost too, which is acceptable because its other facts were already extracted. Covered by a test that includes a raw-bytes check.
- **Still open for v0.2:** the paired *assistant* turn ("Got it, your nickname is ...") isn't linked by `source_episode`. Extraction should record both turn ids, or forget should redact the session's adjacent assistant turn.

### D-010: Store interface additions · v0.1 · deviation (additive)
- Methods added to `MemoryStore`, marked *Extension* in `store/base.py`: `get_entities(ids)`, `get_embeddings(ids)` (added in review for exact-cosine fusion, D-022), `find_fact(text, subject_id)` (exact-duplicate check), `all_facts()` (reindex and bench), `mark_recalled(ids)` (recall bookkeeping, called only from the writer thread), and `reset_embeddings(model, dim, vectors)` (`hearth reindex`). `Fact` also gains `last_recalled` and `recall_count`, which mirror the schema. The schema gains `idx_rel_fact` and `idx_audit_fact` indexes (needed by forget) and the `fact_embeddings` table (D-006).
- `supersede` sets the old fact's `valid_to` to the new fact's `valid_from`, or to now if that is unknown. It also closes relations backed by the old fact. `retract` closes them too.
- `find_entities` matches whole words only: query n-grams up to 4 words against names and aliases, so "Max" doesn't match "maximum". It scans the entity table on each call, which is fine for hundreds of entities. Revisit if bench shows a cost.

### D-011: `remember` dedupes exact text · v0.1 · accepted
- Before adding, `remember` checks for a current fact with the same subject and the same whitespace-normalized text, ignoring case. If one exists, it returns `action="exists"` and adds nothing. This makes `hearth import-hermes` safe to re-run and stops MCP clients from piling up duplicates. Semantic dedupe is the v0.2 decision step's job.

### D-012: Forget-by-query only acts on keyword matches · v0.1 · **superseded by D-020**
- **Context:** A test caught `forget("where do I work? Microsoft", confirm=True)` also deleting "The user likes hiking.". Vector search always returns the k nearest facts, however unrelated, so the top 3 can include noise. That's fine for a prompt, but not for a hard delete.
- **Decision:** `engine.forget(query, ...)` considers only search hits that include an FTS (keyword) match, takes the top 3 of those, and returns `[]` if none match. Paraphrase-only targets must go through explicit `fact_ids`, which is how the Hermes and MCP `memory_forget` tool already works (ids after read-back).

### D-013: A minimal background writer ships in v0.1 · v0.1 · accepted (pulled forward from v0.2)
- **Context:** HANDOFF §8 step 10 says recall bookkeeping (`last_recalled`, `recall_count`) must go through the writer, because the read path never writes. `writer.py` is a v0.2 item.
- **Decision:** v0.1 ships `BackgroundWriter`: one lazily started daemon worker, non-blocking `submit`, bounded `flush`/`close`, an injectable `thread_factory(target, name)` that returns a started thread, and job failures logged but never raised. v0.2 adds extraction jobs to the same queue. A test wraps the store and asserts that every write during `recall` happens on the `hearth-writer` thread.
- **[VERIFY in v0.2]:** whether Hermes's `spawn_context_thread` matches the `factory(target, name) -> started Thread` shape, or needs an adapter shim.

### D-014: Read-path details · v0.1 · accepted
- `recall` (prefetch) needs at least 2 words after normalization. `search` (tools, `memory_search`) accepts 1 word and has no token budget, so "brother" works as a tool query. `search` doesn't count as a recall for `recall_count`.
- Timings include the spec's keys (`embed, fts, vec, fuse, graph, format, total`) plus `entities` (the find_entities scan) and `load` (fetching candidate rows), so the bench can attribute cost honestly.
- Wake phrases are stripped only at the **start** of the query, on word boundaries ("jarvisfan" is untouched).
- The query-embedding LRU is keyed on casefolded normalized text and lives on the engine, not at module level, so each Hermes profile gets its own.
- Block format: `- {text} ({kind}, since {valid_from})`. The kind is omitted for `attribute`. Events and plans show a bare date instead of "since". A non-user subject is prefixed (`Biscuit: ...`) when the text doesn't already name it. There are no ids or scores.
- Facts that disappear between search and load (a concurrent forget) are dropped silently.

### D-015: Prefetch injects nearest neighbours even when nothing is relevant · v0.1 · **resolved by D-022**
- With the spec default `min_score = 0.0`, any query with 2+ words gets up to `top_k` facts, because the vector list always has neighbours. That's harmless for correctness (about 100 tokens) but noisy. The spec says to tune `min_score` on the eval set (v0.4). The RRF + boost scale makes a good threshold non-obvious: a vector-only rank-1 hit scores ~0.016.
- **Options:** (a) leave it until v0.4 evals (current choice, per spec); (b) add a `max_vec_distance` cutoff for vector-only hits; (c) require at least one FTS hit or an entity mention. Recommend (b), tuned with the real bge model once the owner runs `hearth bench`.

### D-016: Stemmed keyword hits can outrank a better vector match · v0.1 · **resolved by D-022**
- **Evidence:** With real bge-small and 4 facts, "what do I do for a living" ranks "The user's brother Sam lives in Seattle." first. Porter stems *living* to *live*, which matches *lives*. That FTS hit plus vector rank 2 gives an RRF score of 0.0425, against 0.0264 for the correct nurse fact, which is vector rank 1 (distance 1.036 vs 1.062). "what is my job" ranks correctly.
- **Status:** Not changed, because RRF and the porter tokenizer are in the spec. The case is pinned as a **strict xfail** in `tests/test_slow_fastembed.py`, so a fix turns it into a visible XPASS.
- **Options for review:** (a) weighted RRF with the vector list counted higher; (b) drop `porter` and use `unicode61` with prefix queries; (c) treat a single-token FTS hit as weak evidence when the vector disagrees. To be decided with the v0.4 eval set, not by intuition.

### D-017: Benchmark method, and a backend finding · v0.1 · accepted (warm-only measurement fixed by D-021; default backend **resolved by D-026**)
- **Method:** `hearth bench latency` builds a temp DB with synthetic facts from templates. Facts get random unit vectors by default, since search cost depends on N and the dimension, not on meaning; `--embed-facts` uses the real model. Queries run through the configured embedder with the query cache **disabled** after 10 warm-ups, so `embed` is a real per-query cost. It reports per-step p50/p95/max/mean plus the model cold-load time. `--embedder random` isolates storage and fusion. RSS via `psutil` is deferred to v0.4, because psutil isn't in §5.
- **Finding (laptop, 10k facts, real model):** the sqlite-vec backend gives recall p50 21.8 ms / p95 24.3 ms, of which `vec` is 12.1 ms. The NumPy backend gives p50 10.2 ms / p95 11.6 ms, of which `vec` is 0.72 ms. The NumPy number came after caching the current-only matrix per generation, which took it down from 4.4 ms.
- **Recommendation:** on the 2-core mini PC, run `hearth bench latency --backend numpy` **and** `--backend sqlite-vec` before choosing a default. `auto` currently prefers sqlite-vec, per the spec. At ≤ 50k facts, NumPy brute force may be the better default (RAM is about 1.5 KB per fact per copy). Owner's call.
- **Note:** result filenames use the OS name and timestamp, never the hostname, because these files get committed.

### D-018: CLI details · v0.1 · accepted
- `hearth forget` takes `--id N` (repeatable) as the spec says. The `--query TEXT --yes` form was removed in review: `hearth forget "<query>"` now only previews matches with their ids (D-020).
- `hearth reindex` is implemented now, although it's not on the v0.1 checklist, because the model-mismatch error message tells users to run it.
- `hearth doctor` never downloads unless `--download` is passed. It reports Python, the platform, SQLite, FTS5, the sqlite-vec version, the fastembed/onnxruntime/numpy/mcp versions, DB health (including model mismatch), the model cache, and cold/warm embed latency. Exit code 1 if anything FAILs.
- `hearth mcp` warms the embedder in a background thread, so the first tool call isn't cold.
- Output is ASCII-only, because "·" came out garbled in the Windows console code page. Logs go to stderr (`-v` for INFO, `-vv` for DEBUG), which keeps stdout clean for MCP stdio. Fact text is logged only at DEBUG.
- `bench/latency.py` is a thin wrapper around `hearth bench latency` that writes JSON to `bench/results/`. The real code lives in `hearthmem.bench`, so the installed CLI can run it.

### D-019: CI shape · v0.1 · accepted
- Matrix: {ubuntu, windows} × {3.11, 3.12}, running ruff check, ruff format --check, mypy strict, and pytest with coverage. `hearth doctor` runs as an informational step.
- A `package` job builds the wheel with `pip wheel` (no new dependency) and asserts that `schema.sql` and `py.typed` are in it.
- An optional `slow` job on Linux (`continue-on-error`) runs the real-model tests, with the model cached by `actions/cache`.
- `.gitattributes` normalizes to LF, so Windows checkouts don't churn.

---

## v0.1 review round

Source: a review of `a602f00` by a separate session. Two must-fix items, decisions on D-001/D-009/D-015/D-016/D-017, and should-fix items on recency and a labeled eval set. Every number below comes from `bench/recall_eval.py` or `bench/latency.py`, and the JSON is in `bench/results/`.

### D-020: Deleting always takes ids; a query can only preview · review must-fix 2 · accepted (supersedes D-012)
- **Context:** The reviewer reproduced over-deletion despite D-012. `forget("forget that I like hiking", confirm=True)` deleted *likes hiking*, *likes the Seahawks*, and *likes coffee*, because one shared stemmed keyword ("like") qualified all three.
- **Decision:** There is no longer a code path from a query to a delete. `engine.forget_candidates(query, limit=3)` returns matches and never deletes. `engine.forget(fact_ids)` deletes exactly those ids. Passing a string raises `HearthError`, and the old `confirm=` keyword no longer exists. The CLI follows: `hearth forget "<query>"` prints matches with ids and the exact `--id` command to run, and `--yes` is gone. The MCP `memory_forget` already took ids.
- **Deviation from the review's wording:** the review suggested "`forget(query)` only previews". I split this into two methods instead, so a query can't even be passed to the delete.
- **Tests:** the reviewer's repro is `test_forget_by_query_can_never_delete`. It asserts nothing is deleted, the old call shapes fail, and the CLI preview leaves the fact count unchanged.

### D-021: Incremental NumPy index for this process's own writes · review D-017 ask 1 · accepted
- **Context:** The reviewer pointed out that every write bumped `vec_gen`, so the next NumPy search reloaded all BLOBs. In v0.2, extraction writes between turns. Measured here at 10k facts: **37.5 ms p50 / 41.6 ms p95** for the vector step right after a write, against 0.37 ms warm.
- **Decision:** `_NumpyIndex` keeps preallocated arrays with spare capacity (×1.5 growth) plus an id→row map. After this process commits a fact write, while still holding the write lock, the store applies the delta in place: `add` appends a row, `supersede` and `retract` flip `current`, and `forget` clears `alive` and zeroes the row in memory too. The index then moves to the new `vec_gen`. The delta is applied only if the index is exactly one generation behind; otherwise another process wrote, and the next search does a full reload. Search now masks the similarity vector instead of copying a current-only matrix, which is the copy that made in-place updates expensive. The search holds the index lock because the arrays change in place.
- **Result:** after a write, the vector step is **0.37 ms p50** (≈100× faster). `hearth bench latency` now reports a `warm` and an `after_write` scenario, plus `np_reloads` per scenario, which is 0 for both at 10k facts. Tests cover: deltas equal a cold reload exactly, own writes cause no reload, another instance's write does cause one, and growth past the initial 1024-row capacity works.
- **Default backend:** was still `auto` at this point; switched to NumPy in D-026 after the mini PC run. At 10k facts on the laptop, NumPy is now **10.7 / 12.0 ms** warm and **10.9 / 12.0 ms** after a write; sqlite-vec is 22.7 / 24.8 and 23.0 / 25.0 ms. The reviewer and I both recommend measuring both on the mini PC before switching the default.

### D-022: Fusion and relevance floor, tuned on a labeled set · review D-015 + D-016 · accepted, with deviations from the suggested values
- **Labeled set:** `tests/data/recall_eval.jsonl` has 30 facts and 41 spoken-style queries: 31 answerable and 10 that should inject nothing (device commands, general knowledge, chit-chat). I wrote the labels *before* running any sweep. `bench.score_recall` reports hit@1, hit@5, the miss rate (answerable queries with nothing injected), the false-inject rate, and the average number of facts injected.
- **Implemented:** `fusion = "score"` (default) computes `α·cos + (1−α)·kw + entity_boost`, then multiplies by `(1 + recency_boost·recency)`. `fusion = "rrf"` keeps the spec's behaviour for the v0.4 ablation. Cosine is computed exactly for *every* candidate (vector and keyword) from the stored BLOBs. The relevance gate keeps a candidate if `cos ≥ min_cos`, or if it has a keyword hit and `cos ≥ min_cos_keyword`. When nothing passes, nothing is injected.
- **Keyword normalization:** BM25 is divided by the per-query best, not min-max normalized as the review suggested. Min-max gives the weakest keyword hit a score of 0, the same as no hit at all.
- **Finding 1, ranking:** ungated, pure cosine (α=1.0) ranks best: hit@1 **0.81**, hit@5 **1.00**. RRF gets 0.74/0.97, and the review's α=0.7 gets 0.71/0.97. On this set the keyword weight mostly adds stemming false positives (the D-016 pattern). In the reviewer's D-016 probe, the cosine gap is 0.027 (nurse 0.463 vs Sam 0.436), so any keyword weight above ~0.03 flips it the wrong way. α=0.95 and α=1.0 tie on every eval metric, and only 1.0 fixes the probe, so **α = 1.0**. Keywords still matter, through candidate generation and the gate (names, rare words). D-016's former strict xfail is now a normal passing test.
- **Finding 2, gating:** bge-small cosine ranges overlap heavily. Expected facts have a median of 0.615 and a minimum of 0.427. The best wrong fact for an answerable query has a median of 0.516 and goes up to 0.768. The best fact for a should-be-empty query has a median of 0.544 and goes up to 0.606. Pareto frontier (α=1, keyword hits always pass):

  | min_cos | hit@1 | hit@5 | miss | false-inject | avg injected |
  | --- | --- | --- | --- | --- | --- |
  | 0.45 (**default**) | 0.81 | 0.94 | 3% | 90% | 3.6 |
  | 0.52 | 0.77 | 0.84 | 6% | 60% | 2.0 |
  | 0.54 | 0.77 | 0.84 | 10% | 50% | 1.7 |
  | 0.56 | 0.74 | 0.81 | 13% | 40% | 1.6 |
  | 0.60 (review's start) | 0.61 | 0.68 | 23% | 10% | 1.4 |
  | spec RRF, no gate | 0.74 | 0.97 | 0% | 100% | 5.0 |

- **Choice: `min_cos = 0.45`, `min_cos_keyword = 0.0`.** No cutoff on this curve removes chit-chat injections without dropping real answers first. At 0.52 the gate drops "can I eat shrimp" → "allergic to shellfish" (cos 0.489). A miss means the assistant doesn't know something important; a false inject costs about 20 tokens of mild context. So the gate is a noise floor that cuts injection from 5 to about 3.6 facts per turn, not a filter. That trade is a product call. The table shows every option, and they are one config line apart.
- **What will actually fix false injects (v0.2):** (1) skip prefetch for queries that match the write gate's HA-intent and chit-chat patterns (a read-path gate); (2) move `instruction` facts into the always-on core profile (`system_prompt_block`) instead of prefetch, since most false injects were instructions ("porch lights off by midnight" for "turn on the living room lights"). Re-measure with this set afterwards.
- **Caveats:** 41 queries is a regression floor, not a benchmark, and one query moves a rate by 3 to 10 points. The thresholds are model-specific, so re-tune with `bench/recall_eval.py` after any `embedding_model` change. A slow test pins the floors (hit@1 ≥ 0.77, hit@5 ≥ 0.90, miss ≤ 7%, ≤ 4 facts per query).

### D-023: Recency is a small multiplier with a true half-life · review should-fix · accepted
- **Context:** The reviewer noted that additive recency (up to 0.01) could outweigh the rank gap within one RRF list (about 0.004 between rank 1 and rank 20). They also noted that `exp(−age/30)` is an e-folding time, not a half-life.
- **Decision:** In score mode, `score *= 1 + recency_boost · 2^(−age/half_life)`, with `recency_boost = 0.1`, so a fresh fact gets at most a 10% lift. `recency_half_life_days` is now a true half-life in both modes. RRF mode keeps its additive `recency_weight` for ablation fidelity.
- **Not tuned:** the labeled set has no temporal pairs, so 0.1 is the reviewer's suggestion, not a measured value. A v0.2 eval addition should include "moved to X" vs. "lives in Y" pairs.

### D-024: CI fix for Python 3.11 and how it was verified · review must-fix 1 · accepted
- **Context:** On 3.11, pip resolves NumPy 2.4.x, because 2.5 dropped 3.11. Its stubs type `a / n` and `linalg.norm(..., keepdims=True)` as `Any`, so `mypy --strict` failed in `l2_normalize`.
- **Decision:** Both branches return `np.asarray(..., dtype=np.float32)`, which is typed from its `dtype` argument whatever the input is. The review's suggested `.astype(...)` fix still failed on the matrix branch, because `.astype` on an `Any` is `Any`.
- **Verified:** a real Python 3.11.18 venv with NumPy 2.4.6, created by a `uv` binary in a scratch directory (not a project dependency), runs ruff, mypy and the full suite. So do Windows/3.12 and WSL Ubuntu/3.12.

### D-025: Tests are isolated from `HEARTH_*` environment variables; no wall-clock assertions · review follow-up · accepted
- **Context:** `test_doctor_without_model` failed only when `HEARTH_MODEL_CACHE_DIR` was exported (as it is for real-model runs). The CLI reads `os.environ`, so `doctor` found the cached model. That looked like flakiness, but it was environment leakage, and any developer or CI runner with a `HEARTH_*` variable set would have hit it.
- **Decision:** An autouse fixture in `tests/conftest.py` removes every `HEARTH_*` variable for each test. Tests that check env loading pass `env=` explicitly. Separately, the two writer tests no longer assert wall-clock durations or sleep-and-hope; they synchronize on events. Verified with deliberately hostile variables set (`HEARTH_MODEL_CACHE_DIR`, `HEARTH_TOP_K=1`, `HEARTH_DATA_DIR=/nonexistent`) on 3.11 and 3.12.

---

## After merge

### D-026: NumPy is the default vector backend · post-v0.1 (mini PC results) · accepted, deviation from spec
- **Context:** D-017 deferred the default until both backends had been measured on the target box, and D-021 made NumPy fast right after writes as well as warm. The owner ran `hearth bench latency --facts 10000` with both backends on the mini PC (`bench/results/minipc-*.json`): Windows 10 build 17763 (LTSC 1809), AMD Family 23 (Zen) with 4 logical CPUs, Python 3.12.10, SQLite 3.49.1, real bge-small with 2 ONNX threads.

  | Backend | warm p50 / p95 | after a write p50 / p95 | vector step p50 | NumPy full reloads |
  | --- | --- | --- | --- | --- |
  | NumPy | 23.0 / 31.0 ms | 21.5 / 29.6 ms | 1.55 ms | 0 / 0 |
  | sqlite-vec | 43.2 / 53.6 ms | 43.6 / 52.4 ms | 21.7 ms | n/a |

- **Decision:** `Config.vector_backend` and `SQLiteStore(vector_backend=...)` now default to `"numpy"`. `"sqlite-vec"` and `"auto"` (sqlite-vec when it loads, else NumPy) remain available. The spec preferred sqlite-vec, so this is a deviation backed by the measurements above. Both backends stay under the 100 ms p95 target.
- **Consequences:**
  - New databases don't create `facts_vec` (a test checks this). Existing databases that already have a `facts_vec` keep working: a NumPy-mode writer marks it dirty, and any sqlite-vec host rebuilds it (D-006).
  - `hearth doctor` reports the active backend. A sqlite-vec that won't load is no longer a warning when the backend is NumPy.
  - Memory cost: about 1.5 KB per fact per index copy at dim 384, with up to 25% spare capacity, so about 19 MB at 10k facts and about 190 MB at 100k (arithmetic, not a measurement). That's within the 500 MB budget at the expected store sizes. Revisit `sqlite-vec` for very large stores, with a bench run, not by assumption.
  - `sqlite-vec` remains a core dependency, although the default no longer uses it. Moving it to an optional extra would shrink the install; that's a dependency change, so it's left for the owner to decide.
- **Also answered (HANDOFF §16 q5):** fastembed's ONNX runtime works on Windows 10 LTSC 1809. Cold model load took 1.46 s, and query embedding is about 15 ms p50 on the mini PC.

---

## v0.2: Hermes provider + extraction

### D-027: How extraction reaches the owner's model under Hermes (§9.2 option 1 report) · v0.2 · **decided: (a) with the (c) fallback, plus guard rails (D-034, D-035)**
- **Question:** Extraction should use the model the owner already has in Hermes (GPT-6.1 Terra through a ChatGPT/Codex subscription login, with no API key) rather than a separate key.
- **Findings** (Hermes `main`, 2026-11-16; full notes in the private v0.2 handoff):
  - Hermes has a **public, documented** plugin LLM facade, `agent.plugin_llm.PluginLlm`. Normal plugins get it as `ctx.llm`. `complete_structured(instructions=, input=, json_schema=/json_mode=, timeout=, task=...)` runs "against whatever provider and model the user is currently using". It never exposes tokens, and it works with the Codex OAuth login through the main route.
  - **A memory provider does not get it.** `register(ctx)` for memory providers receives a `_ProviderCollector`, which forwards only `register_*` calls to a real `PluginContext`. `ctx.llm` raises `AttributeError`. `initialize()` kwargs carry no LLM client either.
  - `PluginLlm`'s constructor is `PluginLlm(*, plugin_id, ...)`, and `agent.plugin_llm` is in the public-API table. But its docstring says it "binds plugin identity for trust enforcement, so plugins should not instantiate it directly". The trust key a memory provider would use (`plugins.entries.<id>.llm`) is undocumented.
  - `agent.auxiliary_client.call_llm(task=...)` is what Hermes uses internally (e.g. title generation, JSON mode via `extra_body.response_format`). It is **not** in the public-API table, and `hermes plugins validate` warns on it.
  - `ctx.register_auxiliary_task("hearth_extraction", ...)` *does* work through the collector's `register_*` forwarding. That would let the owner route extraction to a cheaper model under `auxiliary.hearth_extraction`.
  - Threads from `spawn_context_thread` inherit the spawner's contextvars, including the live main runtime if the turn bound one. Otherwise Hermes falls back to `model.provider`/`model.default` in config.yaml. Which of the two applies during `sync_turn` isn't verified.
  - Codex caveat: Codex OAuth isn't in the auxiliary auto-chain. It's used only when it's the main provider, or when explicitly set with an explicit `model`.
- **Options:**
  - **(a)** Construct `PluginLlm(plugin_id="hearth")` ourselves and call `complete_structured(json_mode=True, timeout=...)` from a `spawn_context_thread` worker, with `task="hearth_extraction"` registered. Uses only public modules and no credentials, but goes against the "don't instantiate directly" note, and the trust key is unverified.
  - **(b)** Call `agent.auxiliary_client.call_llm` directly. Works today, but it's internal and the validator warns.
  - **(c)** Option 3 only: any OpenAI-compatible endpoint (an API key, or Ollama on the mini PC). Fully supported, but the owner has no API key, and a local model competes with the HA VM for 2 cores (background-only, so latency isn't the issue; RAM is).
  - **(d)** Ask Nous to expose `ctx.llm` to memory providers (an issue or PR upstream), and use (a) or (c) until then.
- **Recommendation:** (a) behind `llm_mode = "hermes"`, with (c) always available. Before relying on it, the owner verifies on the real install that `hermes plugins validate` is clean and that one extraction succeeds under the Codex login. In parallel, file (d) upstream.
- **Decision (owner, after review):** (a), with (c) as the fallback and the reviewer's guard rails: a startup self-test, an hourly cap, the Hermes version pinned in docs/hermes.md, and `hearth doctor` reporting `PluginLlm`. (d) is drafted for the owner to file upstream; it isn't filed. Built in D-035.
- **Status before the decision:** not built. Everything else in v0.2 is built against the `LLMClient` protocol and tested with `FakeLLM`, so the Hermes client is one small class once a direction is chosen.

### D-028: Hermes adapter follows Hermes's real ABC, not the spec's table · v0.2 · [VERIFY] items resolved
- **Entry point:** group `hermes_agent.memory_providers`, name `hearth` → `hearthmem.adapters.hermes:register`, which calls `ctx.register_memory_provider(HearthProvider())` with a new instance per call. Verified in Hermes `plugins/memory/__init__.py`. Discovery precedence is bundled, then `$HERMES_HOME/plugins`, then project, then entry points.
- **Threads:** Hermes's `spawn_context_thread(target, *, name, daemon=True, args=(), kwargs=None)` returns an **unstarted** thread with the caller's contextvars (the active profile) copied. Our `BackgroundWriter` contract is "factory returns a started thread", so `hermes_thread_factory` is a two-line shim. Outside Hermes it falls back to a plain daemon thread. The adapter test checks that background work sees the spawning profile's contextvars.
- **ABC differences from the spec:** `sync_turn` has an extra `turn_author=` kwarg, and there are extra optional hooks (`unavailable_reason`, `backup_paths`, `on_session_switch`, ...). We implement `unavailable_reason` (FTS5 check) and `backup_paths` (the DB file). We accept `**kwargs` on `sync_turn` and `on_pre_compress` to stay compatible with future arguments. `on_pre_compress` returns `""` (v0.2 no-op).
- **Not imported at module import time:** the adapter resolves `agent.memory_provider` lazily and falls back to `object` as its base, so `hearthmem` imports and tests run without Hermes installed. A test covers this.
- **`plugin.yaml`:** shipped as package data with `name`/`version`/`description`, the same shape as Holographic's. Memory discovery appears not to read it (entry points and `__init__.py` are what count), so it's informational.
- **Config:** `<hermes_home>/hearth.json` plus `HEARTH_*` env, with data in `<hermes_home>/hearth/`. `save_config` writes only non-secret fields. The API key belongs in Hermes's `.env` as `HEARTH_LLM_API_KEY`. The `secret`/`env_var` keys in `get_config_schema` follow the spec; Holographic doesn't use them, so whether `hermes memory setup` honours them is **unverified**.
- **Tools:** Hermes gets the spec's four (`memory_search`, `memory_about`, `memory_timeline`, `memory_forget`), and MCP also gets `memory_remember`. Both adapters call one shared implementation (`hearthmem.tools`), so they can't drift. `recall_mode = "tools"` disables prefetch.
- **Prefetch budget:** Hermes waits up to 8 s for an external provider's prefetch. Ours is about 23 ms p50 on the mini PC (D-026), so there's a lot of headroom.

### D-029: Personal-query prefetch gate on by default; the relative cutoff measured and left off · v0.2 · accepted (re-review item 1)
- **Gate:** `prefetch_gate = "personal"` (default) runs prefetch only if the query has a first-person word (`i, i'm, me, my, mine, myself, we, our, us`, ...) or names a known entity or alias. It applies in `recall()` only; tool `search()` is never gated. Gated queries return before embedding, with a `gate` timing.
- **Measured** (`bench/recall_eval.py`, real bge-small; the gate on/off rows use α=1.0, `min_cos` 0.45):

  | | hit@1 | hit@5 | miss | false-inject | facts per query |
  | --- | --- | --- | --- | --- | --- |
  | gate off | 0.81 | 0.94 | 3% | 90% | 3.6 |
  | **gate on (default)** | 0.77 | 0.90 | 6% | **10%** | 2.8 |

  The reviewer's prediction (about 90% → about 10% false-injects) held. The one answerable query lost is "how hot is it going to be today" → the Fahrenheit **instruction**, which is in the always-on core profile under Hermes. The other two misses ("find me a good restaurant", "coffee order") come from the similarity floor, not the gate. The remaining false inject is "tell me a joke", because "me" is first person. I accepted that rather than adding special cases.
- **Relative cutoff** (`max_cos_drop`: drop facts more than X below the best match): swept at 0.05 to 0.15. It never reached the Pareto frontier on this set, so it ships **off** (0). The knob stays for future data.

### D-030: Owner's real queries live in a gitignored local eval file · v0.2 · accepted (re-review item 2)
- `tests/data/recall_eval.local.jsonl` uses the same format, can hold `//` comment lines, and is gitignored. `bench/recall_eval.py` merges it when present (`--committed-only` to skip it). The slow test **never** reads it, so its floors stay reproducible on any machine. Duplicate fact ids across the two files are an error.
- **Owner to do:** add 15–20 real things you ask Jarvis, plus the personal facts they need, then re-run the sweep before trusting any re-tuning.

### D-031: Write-path design details · v0.2 · accepted
- **`observe_turn`** writes both turns in **one** short transaction (`store.add_turn`): the user turn is pending, and the assistant turn is stored as already processed, because it's context and never a source. Then it queues extraction. The sync cost is that insert plus a queue put. A test checks that `observe_turn` returns while a 2 s fake LLM call is still running in the background; the assertion is < 250 ms, not the spec's 10 ms, because wall-clock assertions flaked under load (D-025).
- **Scrub before anything else:** turns that are mostly secret are skipped, and candidates whose text contains a redacted secret are dropped. Generic labels like "code"/"token" are redacted only when the value contains a digit ("the code is ready" is untouched).
- **Gate:** *(superseded by D-032)* spec defaults (< 4 words, HA-intent and chit-chat regexes, needs a first-person word or a proper noun or known entity). It's configurable via `gate_min_words` / `gate_patterns`. Known miss: two-word facts like "I'm vegetarian" are skipped at the default 4, and the owner can lower it.
- **Decision step:** skipped (everything ADDs) when no candidate has a similar existing fact. "Similar" means same subject and current, from the top FTS and vector hits, at most 5 per candidate. Invalid actions, unknown `new_index` values and `target_id`s not among that candidate's listed facts are dropped with a log line. A candidate the model ignored that *had* similar facts is left alone rather than guessed. DELETE retracts without adding the "no longer" fact.
- **Failures:** an `LLMError` (transport, HTTP, or invalid JSON after one retry with the validation error appended) leaves the episode pending. `engine.extract_pending()` re-queues it; the Hermes adapter does this at `initialize`, and `hearth extract` does it from the CLI. The writer thread never dies.
- **Core profile (§10.4):** deterministic, with no LLM. Current user facts of kind instruction, then preference, then attribute, each ordered by recall count, about 300 tokens. Rebuilt after any extraction that touches them, after `remember` of such a fact, and after `forget`.
- **`remember` with an LLM configured** goes through the same compare/decide/commit code (`Extractor.commit_candidates`), so it can return `updated`/`retracted`/`exists`, as §11.2 asks of `memory_remember`. `decide=False` forces a plain ADD; the Hermes built-in-memory mirror and `import-hermes` use that.
- **Forget** also redacts the paired assistant turn (`user_id + 1`, same session), closing D-009's open item.
- **`llm.py`:** `OpenAICompatClient` uses JSON mode and `temperature=0`. It drops `response_format` once if the server rejects it, tolerates ```json fences, and uses no SDK retries, only the single validation retry. `httpx` was already a core dependency.

---

## v0.2 review round

Source: the v0.2 review (two must-fix items, D-027 decided, four should-fix items). The reviewer also did the first Linux run of v0.2 (3.11.18 and 3.12, 246 passed), which closes that gap from the handoff.

### D-032: The extraction gate runs on normalized text, with whole-utterance chit-chat · review must-fix 1 · accepted (supersedes D-031's gate bullet)
- **Bug:** the gate saw raw text, and its chit-chat patterns were *prefix* matches (`^(hey|hi|okay|…)\b`). Its device patterns `^set (the|a|an)` and `^play` were broad and ran before the first-person check. So "Hey Jarvis, my brother just moved to Denver", "Hi, I just adopted a cat named Miso", "Okay so my sister is visiting" and "Set the record straight, I don't play cello anymore" were all skipped before the LLM saw them. The scripted test didn't catch it because none of its turns started with a greeting.
- **Fix:**
  - `hearthmem.text.WakePhrases` is one normalizer shared by recall and the gate. It strips a leading wake phrase and knows the wake words, so a vocative "Jarvis" is never treated as a name. The LLM gets the normalized turn too.
  - Chit-chat patterns must match the **whole** utterance.
  - Device patterns are prefix matches narrowed to device verbs and objects. `set … (timer|alarm|reminder)` and `set X to Y` are skipped, and `play/shuffle … (music|playlist|jazz|…)` is skipped, but "set the record straight, I …" and "play it cool, my …" are not. "Turn off my bedroom lights" and "play my workout playlist" still skip.
  - Request prefixes ("tell / remind / find / give … me") aren't first-person statements. "Tell me a joke" skips; "remind me to call my mom on Sunday" still extracts because of "my".
  - A proper noun alone passes only in a **statement**: not a question (wh-/auxiliary start or a "?"), and not the wake word. "What's the capital of Australia" skips; "Sam got a new job at Google" extracts.
  - Contractions count as two words. `gate_min_words` drops from 4 to 3, so "I'm vegetarian" (I am vegetarian) is extracted. That closes D-031's known miss.
- **Labeled set:** `tests/data/gate_eval.jsonl` has 46 turns: the reviewer's table, wake-phrase and greeting variants, device commands with and without "my", requests, and general questions. I wrote the labels before changing any pattern. A fast test requires **zero misses** on the 22 extract rows and **at most one** false extract on the 24 skip rows. Measured: **0 and 0**.
- **Caveat:** the same author wrote both the set and the patterns. The owner's real turns (in a local file, like D-030) are the real check.

### D-033: One embedder per process and one engine per DB file under Hermes · review must-fix 2 · accepted (deviation from §15's "no global mutable state")
- **Problem:** Hermes builds a new provider object every time it loads one (`load_memory_provider` doesn't cache), and how often that happens per process isn't documented. Each `initialize()` built a full engine with its own ONNX model (about 1.4 s cold load and about 100 MB on the mini PC), its own writer thread and its own NumPy index. A second `initialize()` on the same instance leaked the first engine.
- **Fix:**
  - `embed.shared_embedder` is a process-wide cache keyed by `(model, dim, threads)`. The model holds no user or profile state, so sharing it is safe. The cache dir is deliberately *not* in the key: each Hermes profile has its own (`<hermes_home>/hearth/models`), but it's the same model; the first engine's dir is used.
  - The adapter has a reference-counted engine registry keyed by the resolved DB path. The path is `<hermes_home>/hearth/memory.db`, so it already encodes the profile: profiles never share an engine, while repeated provider instances for one profile do. `shutdown()` closes the engine when the last reference goes.
  - `initialize()` is idempotent for the same home and releases the old engine when re-pointed at another.
  - The "hearth ready" log line includes the PID, a provider instance counter, the refcount and the number of open engines. **Owner:** check the Hermes log after a few voice requests to see how often `initialize` actually runs.
- **Why it's acceptable global state:** neither cache holds profile-specific data. The engine registry is keyed *by* the profile's path, which keeps Hermes's multi-profile rule.

### D-034: Hourly cap on extraction calls; extraction is idempotent per episode · review guard rail · accepted
- `max_extractions_per_hour` (default 60, 0 = off) is a sliding one-hour window counted at the LLM extraction call. Gated turns don't count. Over the cap, a turn stays **pending**, a warning is logged once per window, and the backlog is swept on the next turn once the window has room. It never exceeds the cap; a long backlog drains window by window, and a test covers that. Direct writes (`remember`, MCP) aren't capped.
- `Extractor.process` skips episodes that are no longer pending (`Episode.extracted` is now loaded), so backlog sweeps and `extract_pending` can't extract a turn twice.

### D-035: Extraction through the user's Hermes model (`llm_mode = "hermes"`), with self-test and fallback · review decision on D-027 · accepted
- **Client** (`adapters/hermes/plugin_llm.py`): builds `PluginLlm(plugin_id="hearth")` and calls `complete_structured(instructions=, input=[{"type": "text", "text": …}], json_schema=<dict>, schema_name=, timeout=, task=, purpose="hearth memory extraction")`. It uses `.parsed` when the reply was JSON and `.text` otherwise, and retries once with the error appended. Errors map as follows: `PermissionError` (Hermes's `PluginLlmTrustError`) → `LLMUnavailableError` (permanent); `ValueError` (schema mismatch) → retry once; `RuntimeError`/`TimeoutError`/`OSError` (provider) → `LLMError` (transient: the turn stays pending). All verified against Hermes `main`, 2026-11-16 (v0.23.1 latest stable).
- **Task routing:** `register(ctx)` calls `ctx.register_auxiliary_task("hearth_extraction", …)`. The memory-provider ctx forwards `register_*` calls and returns None if Hermes refused. When it's accepted, extraction passes `task="hearth_extraction"`, so the owner can route it to a cheaper model under `auxiliary.hearth_extraction` in config.yaml; otherwise it uses the main model.
- **Default:** under the adapter, `llm_mode` defaults to `"hermes"` unless `hearth.json` or `HEARTH_LLM_MODE` sets it. The global `Config` default stays `openai_compat`.
- **Self-test:** this is the writer's first job, before any extraction: one tiny call, logged once.
  - If a task-routed call is denied, it retries on the main model, since the task registration might not have reached Hermes.
  - If it still fails, the engine switches to the (c) endpoint if `llm_base_url` + `llm_model` are configured, and re-queues pending turns.
  - Otherwise extraction is **off** for the process, with one warning saying how to fix it. Turns are still logged and drain once it's fixed.
- **Old Hermes** (no `agent.plugin_llm`): goes straight to (c) or off, with one warning.
- `engine.set_llm()` swaps the LLM. Writer jobs read the current extractor when they *run*, so turns queued before a fallback use the fallback.
- `hearth doctor` reports whether `agent.plugin_llm.PluginLlm` is importable.
- **Not verified live:** a real call through the owner's Codex login, whether `hearth` is the trust key Hermes uses for a memory provider's `PluginLlm`, and whether background threads see the live main runtime or fall back to config.yaml's `model.*`. The self-test log line at startup answers the first two on the real install.

### D-036: Smaller review fixes · accepted
- **Entities only on write:** extraction resolves subjects without creating them, and an entity is created only when a fact is written (ADD/UPDATE). Before, a batch whose decision call failed left new entities behind, which then fed the gate's known-entity check. A regression test fails on the old code.
- **Turn pairing:** "assistant = user + 1" is commented where it's relied on, and pinned by a test with concurrent writers on two store instances.
- **Unmatched removals:** when Hermes removes a built-in memory entry that matches no stored fact exactly, an INFO line says so (length only, never the text).

---

## v0.2.1: first real install

Source: the owner's first install on the mini PC. It works under Hermes, with recall about 2.4 s end to end and a fact learned from conversation. Three problems came up:
- Hermes runs Python 3.14.9 from a managed environment. `pip install -e` into it made Hermes report "venv out of sync with uv.lock", and an update builds a new environment without Hearth.
- The status log lines never showed up.
- The v0.2 re-review had two gate follow-ups.

### D-037: Install as a Hermes directory plugin; dependencies declared, not pip-installed · v0.2.1 · accepted
- **Investigated first, as the owner asked:** do Hearth's dependencies have to go into Hermes's `uv.lock`? **No.** Hermes's docs (package management, plugin and memory-provider developer guides) and source (`plugins/plugin_loader.py`, `pyproject.toml`, `plugins/AGENTS.md`, read 2026-11-16) say:
  - `uv.lock` is core-only (`hermes pm lock` re-resolves it from Hermes's own `pyproject.toml`).
  - A plugin's Python dependencies come from **its own** `pyproject.toml` (`[project].dependencies`; this wins over the manifest's `python_dependencies`).
  - Hermes's package manager builds them into a fresh managed environment when the plugin is enabled, and "`hermes update` includes enabled plugins while preparing its new generation".
  - "Dependencies installed manually with pip are not durable" and "Do not mutate a Hermes environment with raw pip or uv commands", which explains both symptoms on the mini PC.
- **The constraint:** a directory plugin needs `plugin.yaml` and an `__init__.py` with `register(ctx)` at the root it's installed from. The loader pre-registers only flat `*.py` siblings and child folders with an `__init__.py`; it doesn't see a `src/` layout. The docs say "pip-layout packages need a directory-plugin wrapper". Direct-URL requirements aren't managed, so the wrapper can't depend on `hearthmem` from git, and Hearth isn't on PyPI yet.
- **Decision:** the repo root *is* the plugin. A root `plugin.yaml` (`name: hearth`, `requires_hermes: ">=0.23.1"`) and a root `__init__.py` that puts `src/` on `sys.path` and re-exports `hearthmem.adapters.hermes.register`. The dependencies stay in `pyproject.toml`, now with **upper bounds** (Hermes refuses a plugin that can't resolve against its exact pins, and its catalog review flags missing bounds). A test checks they include Hermes's pins (`httpx==0.28.1`, `pydantic==2.14.1`, and `numpy==2.5.4` in its extras). The pip wheel is unchanged and never contains the wrapper, which CI asserts.
- **Side effects:**
  - The repo directory (`hearth-memory`) is now a package with an invalid name, so ruff needed `known-first-party = ["hearthmem", "tests"]` plus an N999 waiver.
  - mypy failed hard ("not a valid Python package name", exit 2) until `mypy_path = "src"` and `explicit_package_bases`. CI would have caught it; the local check did first.
  - pytest is unaffected.
- **Not verified on a live install:** the installer's code wasn't readable, so these are documented behaviour only:
  - the plugin directory's name
  - whether the package manager also installs `hearthmem` itself as a package (because of our `[build-system]`) or only its dependencies
  - Python 3.14 wheels on the mini PC. The owner's earlier `pip install` there worked, which is strong evidence.

  `docs/hermes.md` gives a `PYTHONPATH` way to run the CLI that works either way.
- **Later:** publishing `hearthmem` to PyPI (planned for v1.0) would allow a thin catalog entry. Submitting to Hermes's plugin catalog needs a pinned 40-character SHA.

### D-038: Provider status in the DB, and logs under `hermes_plugins.hearth` · v0.2.1 · accepted
- **Why the lines were missing:** Hermes (`hermes_logging.py`) attaches its file handlers to the **root** logger through a queue:
  - `agent.log` takes INFO and above from any logger.
  - `errors.log` takes WARNING and above.
  - `gateway.log` takes INFO and above but filters by name: only `gateway*`, `hermes_plugins*`, `plugins.platforms*` and `agent.memory_caller_scope*` pass.

  So `hearthmem.*` INFO lines could only ever reach `agent.log`. They'd be missing entirely if the gateway's view was `gateway.log`, if `logging.level` was above INFO, or if logging wasn't set up yet in that process.
- **Logs:** the "hearth ready" and self-test lines now use the `hermes_plugins.hearth` logger. That reaches `agent.log` and `gateway.log`, and failures are WARNING, so they also land in `errors.log`.
- **Status that doesn't depend on logs:** a `hermes_status` JSON record in the DB's `meta` table, holding no fact text.
  - **Written at `initialize()`:** start time, pid, provider #, engine refcount, engines open, hermes_home, version and pending turns.
  - **Written when the self-test ends:** the LLM description, plus the result (`pending` / `passed` / `failed` / `not run`), error, fallback and time.
  - **Race-free:** the engine-level fields are written before the self-test is queued, and updates are serialized, so the self-test can't race ahead.
  - **Where it shows:** `hearth stats` prints every field. `hearth doctor` prints a summary line and warns on `failed` or a stale `pending`; it still shows it when the DB has a model mismatch, which is when it matters most.
  - **Store support:** the store gained `get_meta`/`set_meta`, with its own keys protected.

### D-039: Gate follow-ups from the v0.2 re-review · v0.2.1 · accepted
- **Instructions without "I"** now extract. That covers a standing-rule opener (`always`, `never`, `from now on`, `call me`) and second person plus a rule marker ("keep your answers short from now on"). Polite requests count ("could you always use metric units"); plain questions to the assistant don't. "Stop" counts only before an -ing verb, so "can you stop the music" stays a device request.
- **Lookup imperatives** (`tell/show/give me`, `look up`, `search`, `find`, `google`) are treated like questions for the proper-noun path, so "tell me a joke about Seattle" no longer costs a call.
- **`gate_eval.jsonl`:** 46 → 58 turns, with 0 misses and 0 false extracts.
- **Not addressed:** "how do I make my code run faster" (a first-person question) still extracts. The LLM returns nothing, and the rate cap bounds the cost.

### D-040: CI tests Python 3.14 · v0.2.1 · accepted
- Hermes runs on 3.14 (its core supports only 3.14; the mini PC env is 3.14.9), so the CI matrix is now {ubuntu, windows} × {3.11, 3.12, 3.14}. It was checked locally on 3.14.10 first: all dependencies install (onnxruntime, sqlite-vec, fastembed), and the fast and real-model tests pass.

### D-041: Test collection must not depend on the checkout folder's name · v0.2.1 review should-fix · accepted
- **Bug** (found by the reviewer, reproduced here): with the repo-root `__init__.py` (D-037), pytest's default `prepend` import mode derives test-module names by walking up through `__init__.py` files. In a folder named like an identifier (`hearth`, which is what a plain clone or Hermes's plugin folder might be called), every test failed at collection with `ModuleNotFoundError: No module named 'tests'`. It only worked in `hearth-memory` because the dash stops the walk. `python -m pytest` hides the bug by putting the current directory on `sys.path`; the plain `pytest` command, which CI uses, shows it.
- **Fix:** `pythonpath = ["."]` and `--import-mode=importlib` in `[tool.pytest.ini_options]`. Verified with the `pytest` command in folders named `hearth` and `hearth-memory`, on Windows and Linux: 271 passed.
- **Guard:** a CI step (Ubuntu, 3.12) copies the tracked files into a folder named `hearth`, editable-installs from that copy, and runs the suite there.

---

## v0.2.2: Hearth never loaded under Hermes

Source: the live mini PC install (Hermes v0.23.2). Hermes logged "Memory provider 'hearth' loaded but no provider instance found" and fell back to no external memory. `HearthProvider` itself was fine; Hermes's loader never got to it. Reproduced with a real Hermes v0.23.2 (cloned at the tag, `uv sync --frozen`, Python 3.14) before changing anything.

### D-042: The Hermes adapter must load as an isolated package; real Hermes in CI · v0.2.2 · accepted
- **How Hermes v0.23.2 loads a memory provider** (`plugins/memory/__init__.py`, read from source):
  - `find_provider_dir(name)` tries bundled providers, then `<hermes_home>/plugins/<name>` (only if it passes `_is_memory_provider_dir`), then falls back to the `hermes_agent.memory_providers` entry point, resolving the entry point's **package directory** without importing it.
  - Whatever directory it finds is exec'd from disk as an isolated package named `_hermes_user_memory.<dir>__source_<hash>`: sibling `*.py` files first (as `<pkg>.<stem>`), then `__init__.py`. Then `register(ctx)` is called with a collector.
  - `_is_memory_provider_dir` is a text check on the first 8 KB of `__init__.py` for `register_memory_provider` or `MemoryProvider`, with an AST fallback looking for a `register_memory_provider(...)` call or a `MemoryProvider` subclass.
- **Bug 1, the live failure (pip-installed `hearthmem`):** the entry point resolved to `.../hearthmem/adapters/hermes`, which was exec'd as `_hermes_user_memory.hermes__source_<hash>`. Its `from ...config import Config` then had no parent package: "attempted relative import beyond top-level package" (logged only at DEBUG), so no provider was registered.
- **Bug 2, latent (plugin-directory install from v0.2.1, D-037):** the repo-root wrapper only re-exported `register`, so it failed the detection check and `find_provider_dir('hearth')` returned None; Hermes then fell through to the entry point and bug 1.
- **Fix:**
  - `adapters/hermes/__init__.py` and `plugin_llm.py` use absolute imports only (`from hearthmem...`). If `hearthmem` isn't importable (a plugin folder whose package manager installed our dependencies but not us), the adapter puts the checkout's `src/` (`Path(__file__).resolve().parents[3]`) on `sys.path` first.
  - Process-wide state (the ref-counted engine registry and provider counter, D-033) moved to `hearthmem.adapters.hermes.registry`, which is always imported by its canonical name. A copy of the adapter exec'd under Hermes's synthetic name still shares one engine per DB with every other copy.
  - `make_provider(ctx)` builds the provider; both the adapter's and the root wrapper's `register(ctx)` call `ctx.register_memory_provider(...)` directly, so both directories pass Hermes's detection.
  - The nested `src/hearthmem/adapters/hermes/plugin.yaml` is gone; the repo-root `plugin.yaml` is the only manifest, and the wheel contains none.
- **Tests:**
  - `tests/test_hermes_loader.py` loads the adapter directory exactly like Hermes (isolated package, siblings first) and requires `register()` to yield a working `HearthProvider` (initialize, remember, prefetch). It fails on v0.2.1 with the live error.
  - `tests/test_packaging.py` does the same for the repo root, and checks both directories pass Hermes's detection logic.
  - **CI job `hermes`** (Python 3.14): installs Hermes v0.23.2 from git with `uv sync --frozen` (plain `pip install git+` can't resolve it because Hermes relies on `[tool.uv] override-dependencies`), installs only Hearth's dependencies, then runs `ci/hermes_load_check.py` for both install paths: repo copied to `$HERMES_HOME/plugins/hearth`, and `hearthmem` pip-installed with no plugin folder. Each asserts `load_memory_provider("hearth")` returns an available Hermes `MemoryProvider` named `hearth`, found where expected. Both fail on v0.2.1 and pass now (run locally on Windows against the real Hermes).
- **From the source, for D-037's open questions:** discovery looks up `<hermes_home>/plugins/<provider name>`, so the folder must be named `hearth`, and a detected plugin folder wins over a pip-installed copy when both exist. What folder name `hermes plugins install` actually creates is still unverified on a live install.
- **Not covered:** Hermes's `plugins.isolation: host` mode (plugins in a separate host process) wasn't tested.

### D-043: Nothing in the source that looks like a secret · v0.2.2 · accepted
- A security scan (the kind the Hermes plugin catalog review runs) flagged an invisible literal U+FEFF in `importers.py` and `tests/test_cli.py`, and key-shaped literals in the scrub tests.
- U+FEFF is now written as `"\ufeff"`. The fake OpenAI, GitHub, Slack, AWS and JWT values are assembled at runtime in `tests/fakes.py`; each still matches the shape `hearthmem.scrub` redacts, and parametrize ids keep them out of test node ids.
- Still open (tracked privately): running Hermes's own scanner in CI before submitting to the catalog.

---

## v0.3: extraction quality, consolidation, graph recall, Obsidian export

Source: the owner's brief after a month of live data on the mini PC (252 episodes, 7 facts, 0 pending). Hermes's main model is now a local **Qwen3.5-9B** (llama.cpp), so Qwen is the extractor. Of the 7 facts, 3 were bad: a volume command stored as an `instruction`, "parked the car at …" stored as a permanent `attribute`, and a sentence from TV audio stored as an `event`.

### D-044: Schema v2: back up first, then migrate idempotently · v0.3 · accepted
- **Schema v2:** `facts.expires_at TEXT NULL`, `facts.durability TEXT NOT NULL DEFAULT 'durable'` (CHECK `durable|temporary`), an index on `expires_at`, `episodes.gate_reason TEXT NULL`, and `expire` added to `audit.op`. SQLite can't alter a CHECK constraint, so `audit` is rebuilt (copy, drop, rename). It's small and nothing references it.
- **Backup first:** before upgrading a database that already holds data, the store copies it to `memory.db.bak-v<from>-<UTC timestamp>` in the same folder, using SQLite's online backup API, so the copy is consistent even with a WAL and live readers. If the backup fails, nothing is migrated and the open fails.
- **Idempotent and safe with two processes:** each step re-reads `user_version` inside its own `BEGIN IMMEDIATE`. If Hermes and the CLI open a v1 file at the same moment, the second waits, sees v2, and skips the step; there's no "duplicate column" error. Steps now run statement by statement inside that transaction (`split_statements`, built on `sqlite3.complete_statement`), because `executescript` would commit early. A failing step rolls back completely; the backup stays.
- **Visible:** the store records `{from, to, backup, at}`; the Hermes adapter writes it into the `hermes_status` record and logs one INFO line on `hermes_plugins.hearth`.
- **Tested** on a v1 fixture built from the shipped v1 schema with v0.2.2-shaped rows (both vector backends), and on databases written by the actual v0.2.2 code (both backends): data, history, relations, audit rows, the status record and search all carry over, and a second open does nothing.

### D-045: Device actions never reach the extractor · v0.3 · accepted
- `is_device_action(text)` runs in the gate after the configurable patterns. It strips polite and filler openers ("can you please", "I want you to", "go ahead and"), then treats a turn as a device action if:
  - it starts with a device verb (dim, mute, pause, skip, lock, turn on/off, ...);
  - it starts with "play" (except idioms like "play it cool");
  - it starts with an ambiguous verb (set, change, raise, start, cancel, ...) and mentions a device word (volume, lights, thermostat, timer, speaker, %, degrees, ...);
  - it states a wanted device state ("I want the volume at 20");
  - or it's a question about a device ("is my garage door open").
- A habit or rule word (always, never, every, usually, whenever, from now on) makes it a statement, so "I always keep the thermostat at 68 at night" and "Always set the volume to 20 when I say good night" still extract.
- The reason is stored on the episode (`episodes.gate_reason`, a label such as `device action`, never text), logged at DEBUG, and counted in `hearth stats` (`episodes_skipped`).
- **After the model:** `is_device_action_fact` drops an extracted "fact" that only records a device action ("The user set the media player volume to 15%"): a device word plus a past-tense action verb, unless the turn was a standing rule.
- `gate_eval.jsonl`: 58 → 79 turns, with 17 device actions phrased with "my"/"I" and 4 device-word statements that must still extract. Result: 0 misses, 0 false extracts.

### D-046: Extraction prompt v2, written for a 9B model; an eval set that measures it · v0.3 · accepted
- **Prompt v2** (`EXTRACTION_PROMPT_VERSION = 2`):
  - Save only what the user tells the assistant about themselves or their life.
  - Save nothing for requests to act now, speech not addressed to the assistant (TV, radio, quotes, narration, lyrics), small talk and secrets.
  - `instruction` is only a standing rule.
  - Short-lived facts count, marked `temporary`.
  - A flat schema with one example per field, adding `durability` and `expires_at`.
  - "Today" includes the weekday and local time.
- **Eval set** `tests/data/extract_eval.jsonl`: 43 turns covering durable facts, temporary facts, device actions with "my", standing instructions, TV/radio/narration, questions, retractions and small talk. Each row has the expected outcome (no fact, or a text pattern plus accepted kinds plus durability). `bench/extract_eval.py` runs it against any OpenAI-compatible endpoint and scores two views: the prompt alone, and the full pipeline (gate, then model, then device filter).
- **Qwen3.5-9B on the AI box** (llama.cpp, Q4_K_M, JSON mode, temperature 0). Rerun from a clean checkout of `051d4ce` with result schema 2 (D-053), same numbers: `bench/results/extract-eval-qwen3.5-9b-v2-20261214-192325.json` and `-v1-20261214-192356.json`. The first runs are the `-1500*` files.

  | Prompt | store precision | store recall | kind acc. | durability acc. | temporary turns right |
  | --- | --- | --- | --- | --- | --- |
  | v1 (v0.2) | 1.00 | 0.79 | 1.00 | 0.79 | 4/8 |
  | **v2** | **1.00** | **0.96** | **1.00** | **1.00** | **8/8** |

  The one miss in v2 is "never read lists out loud, just give me the top item" (an instruction). Median model time per turn is 0.86 s with v2, against 0.21 s with v1: the prompt is longer and the replies are richer. For the 43 turns, v2 used 29,267 prompt and 2,017 completion tokens.
- **Caveats:** I wrote both the set and the prompt, so the owner's real turns are the real test. And v1 also scores perfectly here on device and TV turns: this synthetic set **doesn't reproduce** the two live failures of that kind. The gate (D-045) and the post-model filter are what close those regardless of the model; the prompt change shows up in the temporary facts and durability.
- **Floors:** a `slow` test runs the set when `EXTRACT_EVAL_BASE_URL` is set (it never runs in CI): precision ≥ 0.9, recall ≥ 0.85, kind and durability accuracy ≥ 0.85, and every device turn right.

### D-047: Temporary facts expire, immediately on the read path · v0.3 · accepted
- "Current" is now `valid_to IS NULL AND superseded_by IS NULL AND (expires_at IS NULL OR expires_at > now)`.
  - In SQL, "now" is SQLite's own clock in the stored format, and `expires_at` is always stored normalized (`YYYY-MM-DDTHH:MM:SSZ`), so text comparison is exact.
  - The NumPy index keeps a per-row expiry and masks expired rows at search time, because no write happens when a fact expires.
  - `Fact.is_current` checks expiry too.
  - Recall, tools, the decision step's candidates and `stats` all exclude expired facts with no consolidation run. Consolidation later closes them (`valid_to`), and they stay in the timeline.
- **Expiry defaults** (`resolve_expiry`), in local time:
  - The model's `expires_at`, when it's after the turn. A bare date means "through that day".
  - Otherwise a plan ends the day after its date, or after **7 days** if it has none (the brief said "the date plus 1 day"; an undated "dinner on Friday" would otherwise expire before Friday).
  - Something located "right now" (parked, currently, is at the …) after 12 h.
  - Any other passing state after 3 days.
  - Durable facts never expire.
- **Reference time = when the turn was said** (the episode's timestamp), not when extraction ran. A turn extracted from the backlog days later still resolves "tomorrow" correctly, and a 12-hour fact from a stale turn is born expired.
- **Reply parsing** now tolerates a leading `<think>` block and prose around the JSON object, in case Hermes routes extraction to a reasoning model.

### D-048: The Hermes provider fails closed · v0.3 · accepted
- Read from Hermes v0.23.2 (`agent/memory_manager.py`): `add_provider` reads `get_tool_schemas()` **before** `initialize()`, and `initialize_all` swallows a provider's exception with a generic warning.
- `initialize()` now catches everything itself: a bad `hearth.json`, a database it can't open, or a failed migration. It logs **one** WARNING on `hermes_plugins.hearth` that says Hearth is off for this process, that Hermes's built-in memory keeps working, and points to the rollback docs. Every hook is then a quiet no-op, and the tools stay advertised but return an "unavailable" error.
- The engine registry remembers a failed database path for the life of the process and doesn't retry. Hermes makes many provider instances per process (15 on the mini PC), and each retry of a failing migration would otherwise write another backup file. Restarting the gateway tries again.

### D-049: Nightly consolidation, with guards on dedupe · v0.3 · accepted
- **What runs, in order** (`hearthmem/consolidate.py`):
  1. Expire: temporary facts past `expires_at` get `valid_to = expires_at`, their relations close, and each gets an `expire` audit row.
  2. Dedupe near-duplicates.
  3. Episode retention.
  4. Rebuild the core profile.
  - A second run changes nothing (tested on every table it touches). `--dry-run` writes nothing.
- **When:** long-lived engines only (the Hermes provider and `hearth mcp`, switched by `consolidate_auto`, default on).
  - The first activity (recall, search, remember, observe_turn) after `consolidate_hour` (03:00 local) queues one job on the writer thread. The check on the call path is a clock read and a comparison; it never writes there.
  - The job re-reads the run record, so a run by another process (`hearth consolidate`, a second Hermes profile on the same DB) counts.
  - "At most once per 24 h" is implemented as one run per consolidation day starting at 03:00. A strict 24-hour gap would drift later each day, towards daytime use.
  - A failed run logs one WARNING and is retried the next day, never on every call.
  - `hearth consolidate [--dry-run] [--json]` runs it on demand.
- **Dedupe** follows the brief: same subject, cosine > `dedupe_threshold` (0.92); the older fact is superseded by the newer one (`merge` audit row) and its current relations move to the survivor. Chains collapse onto the newest fact.
  - **Deviation, three guards.** With bge-small these pairs measured above or near 0.92: "parked on level 3" vs "level 5" (0.926), "brother lives in Boulder" vs "Denver" (0.929), "vegetarian" vs "no longer vegetarian" (0.911). A merge would silently keep the wrong one. So a pair is not merged when:
    - the older fact has a name or number the newer one lacks;
    - they name different people or pets (brother/sister 0.885, mom/dad 0.870, dog/cat 0.863: below the threshold today, but one config change away);
    - only one of them is negated.
  - A durable fact is never merged into a temporary one, which would make it expire.
  - Pairs kept apart are counted (`blocked_merges`). Contradictions are the decision step's job, not dedupe's.
- **Episode retention:**
  - Finished episodes older than `episode_retention_days` (30) become `[summary] <the facts they produced>` (≤ 300 chars), or are deleted when they produced none. That includes gate-skipped turns and the assistant replies.
  - Pending episodes are never touched, and neither is the assistant reply paired with a pending turn (it's the extraction context).
  - `[forgotten]` episodes stay `[forgotten]`. A summary holds only texts of facts from that episode, so forgetting one of them redacts the summary too (D-009 still holds).
  - On the v1 test fixture the first run deleted 243 old gate-skipped episodes. The pre-migration backup (D-044) still has them.
- **Record:** meta key `consolidation`: last run, trigger, counts, duration. Ids and counts only, never fact text. Shown by `hearth stats`.
- The profile is now written only when its text changes, so an idle run touches nothing.
- **Cost at scale** (`python bench/consolidate_bench.py --facts 10000`, laptop, NumPy, random vectors; `bench/results/consolidate-windows-20261214-192252.json`):
  - The synthetic DB has 11,700 facts once the planted cases are added. Every planted case went the right way:
    - 200/200 duplicate pairs merged;
    - 100/100 contradiction pairs kept apart;
    - 100/100 expired facts closed;
    - 50/50 old pending episodes untouched.
  - The first run took 6.1 s and peaked at 79 MB of traced Python memory. The second run changed nothing and took 1.8 s.
  - Nearly all the time is dedupe: comparing every same-subject pair.
  - In live use it runs once a day on the writer thread, triggered by the first activity after 03:00. A recall arriving during it waits on no lock, because reads never go through the writer, but it shares the CPU (and Python's GIL) with the job. Extractions queue behind it.
- **Dedupe in blocks:** similarities are computed 512 rows at a time and only pairs above the threshold are kept. The first version built the full n × n matrix: about 300 MB for one subject with 10k facts. The result is the same across block boundaries (tested).

### D-050: Graph hop in recall: follow a relationship only when asked, at the parent's score · v0.3 · accepted
- **Store:** `neighbors(entity, depth)` is one recursive CTE.
  - Depth is capped at 2 (the brief; HANDOFF said 3). It never walks back through the start entity.
  - "Current" also requires the relation's backing fact to be current, so a relation to "Lisbon" from an expired "is in Lisbon right now" stops linking before consolidation closes it.
  - New: `relations_for_facts` and `current_facts_for`.
- **The hop** (retrieve step 7; `graph_hop`, on by default):
  - Seeds: the entities the query names, plus the top 3 subjects of the fused results. Each seed's 1-hop neighbors contribute their `graph_facts_per_entity` (2) best facts by cosine. Those facts join at `graph_decay` × the parent's score, with source `graph`, deduped (a fact keeps its higher score), then cut to `top_k` and `max_tokens` as usual.
  - **The user entity is never a seed**: it's the hub of nearly every relation. Instead, a ranked fact that backs a relation ("The user's brother is named Sam", user -brother-> Sam) leads to Sam's facts.
  - **That link is followed only when the query names the relationship** ("my brother", using shared people and pet words with mom = mother, etc.) or names the entity. Without this gate, relationship facts that rank for unrelated queries pulled family facts in: "what city do I live in" lost its answer.
  - The user's own facts are never added through a neighbor. Nothing is written.
- **Deviation: `graph_decay` 1.0 (not 0.8) and `graph_min_cos` 0.35.**
  - 0.8 × parent was written for RRF scores, which sit close together. Under score fusion (D-016) it lands below the generic user facts that fill the top 5. At 0.8, 0.9 and 0.95 the hop changed **no** result on the eval set, whatever the other settings.
  - The relevance floor matters as much: the answer to "what does my partner do for work" ("Jordan teaches high school chemistry") is only 0.40 from the query, below `min_cos` 0.45.
  - `python bench/recall_eval.py --defaults-only --committed-only --graph-sweep` (real bge-small, `bench/results/recall-eval-windows-20261214-185351.json`; rerun from a clean checkout of `051d4ce` with the same numbers: `recall-eval-windows-20261214-192235.json`):

    | Setting | hit@1 | hit@5 | miss | false inject | facts/query | multi-hop hit@5 |
    | --- | --- | --- | --- | --- | --- | --- |
    | graph off | 0.714 | 0.886 | 0.057 | 0.10 | 3.04 | 0.75 (3/4) |
    | brief: decay 0.8, floor 0.45 | 0.714 | 0.886 | 0.057 | 0.10 | 3.04 | 0.75 |
    | **default: decay 1.0, floor 0.35** | 0.714 | **0.914** | 0.057 | 0.10 | 3.07 | **1.00 (4/4)** |

  - The gain is **one query** ("what does my partner do for work"), on a 4-item multi-hop set I wrote. Dense retrieval already answers most of them, because "Sam's birthday" mentions Sam. Treat it as "works and costs nothing on the existing queries", not as a measured improvement in general.
  - Multi-hop hit@1 stays 0.25: the relationship fact ranks first and the answer second, by design.
- **Eval set:** relations were added to the existing relationship facts the way extraction makes them, plus a sister/Priya pair and 4 multi-hop queries (`"multi_hop": true`, scored separately). The 31 v0.2 queries score as before. The slow test's floors were moved to the 35-query set, with the same one-query slack.
- **Latency** (`hearth bench latency --facts 10000`, laptop, real model, NumPy backend; the synthetic DB now has relations). Two rounds, alternating v0.2.2 and v0.3.0, from clean checkouts (`bench/results/latency-windows-v0.*-20261214-1921*.json`):

  | | warm p50 | warm p95 | after-write p50 | after-write p95 | graph step p50 / p95 |
  | --- | --- | --- | --- | --- | --- |
  | v0.2.2 | 19.6, 20.8 ms | 29.3, 35.4 ms | 20.4, 20.7 ms | 25.9, 41.0 ms | n/a |
  | v0.3.0 | 21.1, 21.4 ms | 29.1, 31.2 ms | 24.0, 21.0 ms | 53.0, 29.2 ms | 0.37 / 3.4–3.5 ms |

  - The graph step adds about 0.4 ms at the median and up to 3.5 ms at p95. Most of it is loading up to 8 neighbors' current facts to rank them by cosine.
  - Total p95 on this laptop swings by 10–25 ms between identical runs, more than the difference between releases. The one 53 ms after-write p95 isn't repeated in the second round. The mini PC is the machine that counts: rerun there before quoting a v0.3 number.
  - An earlier note here said "27–29 ms against 25 ms for v0.2.2". That quoted the better of two v0.2.2 runs; the other run's warm p95 was 34.1 ms (`-185436.json`). Corrected above.

### D-051: Obsidian export is one-way and only touches its own notes · v0.3 · accepted
- **What** (`hearth export-obsidian <vault_dir>`, `hearthmem/obsidian.py`): one note per entity in `<vault>/Hearth/`, plus `Index.md` (entities by type, with current-fact counts). Each note has:
  - front-matter (`hearth: managed`, id, type, aliases);
  - current facts as bullets (kind, since, "temporary until", noted date, id);
  - relations as `[[links]]`;
  - a History section with replaced, expired and ended facts.
  - The user's note is `Me.md` (alias `user`). Episode text is never exported.
- **Safety:**
  - The vault folder must already exist (a typo doesn't create a vault), and nothing outside `Hearth/` is written.
  - A file is overwritten or removed only if its front-matter has `hearth: managed`. If one of the owner's own notes already has an entity's name, Hearth writes `Sam (person 2).md` instead and links to that.
  - File names are safe on Windows: reserved names, `<>:"/\|?*`, and Obsidian's `[]#^` are handled; names are unique case-insensitively.
  - Writes are atomic (temp file, then rename) and skipped when nothing changed, so Obsidian Sync and git see no churn.
- **Forget reaches the vault:** with `obsidian_vault` set, `forget` queues a re-export on the writer thread. Managed notes for entities left with no facts and no current relations are **removed**, so forgotten text doesn't live on in a copy. They are Hearth's files by the marker rule; the owner's files are never deleted.
- **Automatic export:** after each consolidation run when `obsidian_vault` is set; the run record counts the notes written. A failed export logs one WARNING and never breaks consolidation or forget.
- **`hearth facts [--all] [--entity NAME] [--json]`** lists ids, kind, durability, expiry (UTC), since, noted date and state (current, replaced by #n, ended, expired), replacing the owner's raw-SQL one-liner.
- One-way for v0.3: edits made in Obsidian are overwritten. Reading them back would make the vault a second write path with its own forget semantics; deferred.

### D-052: `hermes plugins validate` in CI; the load check moves under `.github/` · v0.3 · accepted
- The `hermes` CI job now runs `hermes plugins validate hearth` (Hermes v0.23.2) after installing Hearth's dependencies into Hermes's environment, so the capability probe can import it. It exits 1 on any failed check. Run locally against v0.23.2: every check passes.
- The validator's private-import rule (catalog rule 9) flagged `ci/hermes_load_check.py`, which has to use `plugins.memory.load_memory_provider` to do its job. Read from `hermes_cli/plugin_validate_private_imports.py`: hidden folders are skipped ("`.github/` CI helpers"). The script is now `.github/scripts/hermes_load_check.py`, and the warning is gone. Nothing that runs inside Hermes imports private Hermes modules.
- Read from `hermes_cli/plugins_cmd_update.py`: a `--ref` install is pinned, and `hermes plugins update` refuses to move it. Upgrade and rollback are both `hermes plugins install hvhvuu/hearth-memory --force --ref <full SHA>`. docs/hermes.md has the steps, including the database restore, tested on a v1 fixture: v0.2.2 refuses a v2 database ("schema version 2 is newer than this Hearth") and opens the restored backup.

### D-053: Evidence for every number: result schema 2, a README check, local metrics and `hearth report` · v0.3 · accepted
- **Result files** (`hearthmem/results.py`). Every bench and eval writes one envelope:
  - run id and command line;
  - git SHA and dirty flag;
  - host;
  - the effective config, with paths, hosts and keys shown as `<set>`;
  - the dataset's name and SHA-256;
  - raw per-item results.
  - The extract eval adds the model metadata the endpoint reports (quantization, parameter count, context), the requested temperature and seed, the prompt hash, and per-turn latency and token counts.
- **Recorded commands are scrubbed.** The home folder is shown as `~` and any URL as `<url>`. A private LLM host must not land in a committed file.
- **Dirty trees are refused.** Writing into `bench/results/` from a checkout with uncommitted changes to tracked files fails unless `--allow-dirty` is passed, and the file records that it was. Untracked files don't count, so a new result file doesn't make the next run dirty.
  - The owner's working tree usually has README edits in progress, so committed runs come from a clean `git worktree` of the commit being measured (docs/benchmarks.md).
- **Index:** `bench/results/README.md` is generated from the files by `bench/index_results.py`, and a test fails when it's stale. Older files keep their schema. A small table in the script supplies their release, and their command when it is known.
- **README check:** `bench/check_readme.py` runs in the test suite. In the "Results by release" section, a citation is written `` `file.json#json.path` = number `` (`%` means the file holds a fraction). The check fails when:
  - a cited file is missing;
  - a path doesn't resolve;
  - a value doesn't round to the number shown (half-up on the decimal value, so 22.95 shows as 23.0);
  - a table row with numbers has no citation line for its release;
  - a cited number is no longer in its row.
  - A README without the section passes. That keeps CI green while the owner's draft is uncommitted.
- **Local metrics, no telemetry:** schema v2 gains `metrics (ts, kind, ms, n, status)`, still before v0.3 ships, so there is no v3.
  - Each prefetch recall records its total time, facts injected and status: `injected`, `gated`, `short` or `empty`.
  - Each extraction job records its time, facts written and outcome.
  - Rows are queued to the writer thread (never a write on the read path) and timestamped by the engine clock.
  - Consolidation prunes rows older than `episode_retention_days`, and keeps at most 50,000.
  - Nothing is sent anywhere.
- **`hearth report [--out FILE] [--days N]`:** counts and timings only.
  - Memory: facts by kind and durability; expired, superseded and retracted facts; episodes extracted, gated or pending.
  - Prefetch: gate skip rate, facts injected per turn, latency p50/p95.
  - Extraction: latency and failures.
  - The last consolidation run, and the provider status fields that hold no host.
  - A test checks that no fact text, entity name or path appears. `--out` writes a result file (kind `field`), which is where README field notes come from (`bench/results/field-*.json`).
- **CHANGELOG.md** has one entry per release from v0.1.0.
- **Manual measurements and field notes** (added after review): some README numbers aren't produced by a script, such as the voice-pipeline timings read from Home Assistant's debug view.
  - They live in `bench/results/manual-*.json` with `"manual": true`, the method, source, date, model and values, and are cited with a "(manual)" label.
  - The check fails on a manual file cited without the label, and on the label used for a scripted file.
  - A "Field notes" paragraph must cite a `field-*.json` file (`hearth report`) or say "snapshot pending". That's an explicit marker instead of a silent skip.

### D-054: Recall hit@1 0.77 → 0.71 is the eval set growing, not a regression · v0.3 · accepted
- **Question:** v0.2.2 reported hit@1 0.77 and v0.3 reports 0.71, with the graph hop on or off. Is the drop code or data?
- **Measured:** `bench/recall_compare.py` checks out each version into its own worktree and scores it with that release's defaults on both datasets: the 41-query set at `d4a9ddd` and the 45-query set at v0.3. Real bge-small, `bench/results/recall-compare-windows-20261214-201737.json`:

  | Code | v0.2.2 set: 30 facts, 31 answerable + 10 small talk | v0.3 set: 33 facts, 35 answerable + 10 small talk |
  | --- | --- | --- |
  | v0.2.2 (`d4a9ddd`) | hit@1 0.774 · hit@5 0.903 · small talk 10% | hit@1 0.714 · hit@5 0.886 · small talk 10% |
  | v0.3.0 | hit@1 0.774 · hit@5 0.903 · small talk 10% | hit@1 0.714 · **hit@5 0.914** · small talk 10% |

- **Where the drop comes from:**
  - On the old set, v0.3 changes **no** query's outcome.
  - On the new set, the 41 old queries also score exactly as before, despite the 3 added facts.
  - The whole drop is the 4 new multi-hop queries (D-050), where only 1 of 4 is right at hit@1 (24/31 → 25/35).
  - In 3 of those 4, the relationship fact ("The user's sister is Priya") ranks first and the answer second. Both are injected, and the model needs both. Ranking the answer above the link would mean scoring graph facts above their parent, which D-050 chose not to do: it pulled family facts into unrelated queries.
  - The only per-query difference between the versions is "what does my partner do for work", missed by v0.2.2 and found at rank 5 by v0.3.
- **Consequence for reporting:** hit@k is only comparable on the same set. The README's v0.3 row gives the 45-query numbers, and the v0.2.2-set numbers next to them, both cited.

### D-055: Facts only from the user's words; the user is one entity · v0.3.1 · accepted
- **Bug (v0.3.0, first night live):** "can you tell me something about myself", asked twice, stored Jarvis's answer as 4 new facts: "The user is Ishaan", "CU Boulder senior", "from Seattle", "marathon 2023". All 4 repeated facts about the user but were filed under a new entity "Ishaan". Nightly dedupe refused every pair because the texts differ in a name (D-049's guard).
- **Where the text came from** (Hermes v0.23.2 source, `run_agent._sync_external_memory_for_turn`, `agent/memory_context.py`, `agent/turn_context.py`):
  - `sync_turn` gets the user's original message and the final reply.
  - The `<memory-context>` block from `prefetch` is appended only to the copy sent to the model, so it never reached Hearth.
  - The reply did reach Hearth, and v0.3.0 sent it to the extractor as "context only". The model took facts from it anyway.
  - **The model was Qwen3.5-9B**, Hermes's main model since early December, reached through `PluginLlm.complete_structured` on the `hearth_extraction` auxiliary task. The owner's `agent.log` at the time reads `Auxiliary hearth_extraction: using custom (qwen3.5-9b)`, then `plugin_llm.complete_structured plugin=hearth ... tokens=767`. The first version of this entry said GPT; that was wrong (review of v0.3.1, finding 3).
- **Fix, in four layers:**
  1. **Source.**
     - The extractor gets the user's words, with any recalled-memory block removed (Hermes's fence, Hearth's recall and profile blocks), and the assistant message *before* the turn, labelled as never a source of facts.
     - It no longer gets the reply to the turn, which is where memory gets recited. The message before the turn is the one that gives a short answer like "yes, Tuesdays" its meaning.
     - A candidate whose names or numbers appear only in that context is dropped (`ungrounded`).
     - The stored episode is stripped of injected blocks too.
  2. **Gate.** A turn whose sentences are all questions about the user or about memory, with no assertion, is skipped before any model call ("question, nothing asserted"). A question followed by a statement still goes through. Instructions ("could you always call me Ish?") are never question-only.
  3. **Known facts.**
     - Before an ADD, each candidate is compared with current facts of any subject: same subject, the facts recalled for that turn (kept in memory for 10 minutes, never written), and the nearest by vector and FTS.
     - A leading owner name is rewritten to "The user" first. With bge-small, "Ishaan is from Seattle" against "The user is from Seattle" is cosine 0.77, but 0.97–0.99 once rewritten.
     - It is a restatement, so NONE with no model call, when cosine ≥ `dedupe_threshold` (0.92) and `restatement_blocker` finds nothing: no change in negation, no new name or number, the same people and pets.
     - Otherwise the close recalled facts are added to the decision step's candidates, so a change becomes UPDATE.
  4. **One self entity.**
     - "user", "the user", "me", `owner_names` from config, and names learned from facts are aliases of the user entity.
     - **A name is learned only from a fact whose subject is the user, at the start:** "The user's (first, full, preferred ...) name is X", "The user goes by X", "The user is called X", "The user wants to be called X", "The user wants the assistant to call them X". The first version also matched "call him/her X" anywhere in a fact, so "The user's sister prefers that people call her Priya" taught the user the name Priya and folded the entity Priya, her facts included, into the user (review, finding 1).
     - Role words are checked first: "The user's sister/dog/coworker ..." is never about the user.
     - The store keeps which facts taught each name (`meta.self_names`). Forgetting the last of them drops the name. `hearth names` lists every name and where it came from; `hearth names --remove X` drops a learned name, and the facts that taught it won't teach it again (a new statement still can).
     - Dedupe drops a subject's own names before looking for differing names.
     - **Subject rule:** a fact worded "The user ..." is filed under the user, whatever subject the model gave. "The user's sister ..." and other role words stay with the model's choice. Qwen gives these the object's subject ("The user is from Seattle" under Seattle, "The user's name is Ishaan" under Ishaan). In v0.3.0 that meant no same-subject facts were found, the decision step was skipped and the fact was ADDed.
- **Repair of existing databases:**
  - First, the names that current facts about the user teach are learned. One more shape teaches a name: "The user's (first, full, preferred ...) name is X." filed under an entity that itself carries the name X. That is how v0.3.0 stored it on the live install, where nothing under `user` stated the name, so the first round of this fix folded nothing there (review round 2, R2-1). Only that start-anchored pattern counts, role words are checked first, and the entity must carry that same name.
  - An entity whose name or alias is a self name is folded into the user (its names become aliases, its facts and relations move) **only if** it is a person, and every current fact under it is worded about the user or restates a fact about the user. An entity with no facts is folded only if no relation names it.
  - Anything else is held, and so is any other entity holding facts worded about the user (v0.3.0 filed them under the model's subject, sometimes a place). Nothing about a held entity changes. `hearth repair --fold N` folds a held person once the owner has looked; a pet, place, org, device or thing is never folded.
  - Held entities are logged at WARNING only when the held set changes (a hash in `meta.self_repair_held`), at INFO otherwise, so restarts don't fill `errors.log` (R2-3).
  - The deploy steps (`docs/hermes.md`) set `owner_names` before the first v0.3.1 start, so the fold doesn't depend on learning, and check that the dry run lists the entity named after the owner under folds.
  - Startup cost: the plan reads every current fact once. About 0.1 s at 10,000 facts on the development laptop (not a `bench/` number; the target hardware is slower).
  - A moved fact that repeats a fact about the user (same normalized text, or cosine ≥ 0.92 with no blocker) is merged into it, with the usual `merge` audit row.
  - One transaction, idempotent, after an online backup to `memory.db.bak-repair-<UTC>`. It runs on open and whenever a new owner name is learned.
  - `hearth repair --dry-run` plans with the names a real run would learn, without storing them, and lists them, the entities it would fold and the ones it would hold. The first version planned only with names already stored, so on a v0.3.0 database it reported nothing to do while the first open folded (review, finding 2). A test checks that the dry run and the real run agree on a v0.3.0-shaped database.
  - No schema change. Rolling back to v0.3.0 means reinstalling it. The folded database still opens, and the backup has the state before the fold.
- **Rejected: prompt v3.**
  - An extra paragraph ("use only the user's own words ...") and a subject line made Qwen drop real facts: recall 0.88, missing `keys_office` and `instr_no_lists`. Result: `bench/results/extract-eval-qwen3.5-9b-v3-20261214-224145.json`.
  - The prompt stays at v2, word for word. The fix lives in what the model is shown and in the code after it.
- **Measured** (Qwen3.5-9B on llama.cpp, the model that failed live; v0.3.0 is `bfd4c6c`, v0.3.1 is `868ba88`, 65 turns):
  - **In Hermes's request shape the live bug reproduces on v0.3.0** (`bench/extract_compare.py --request-shape hermes`, review finding 3). The 15 recital, injected-block and question rows, 10 runs per release (`bench/results/extract-compare-qwen3.5-9b-hermes-20261215-130208.json`):

      | per run (10 runs) | v0.3.0 | v0.3.1 |
      | --- | --- | --- |
      | rows right (of 15) | 8–12 | 14–15 |
      | rows that stored recited memory | 3–6, in every run | 0 |
      | user facts filed under another entity | 0–14 | 0 |

    - `recite_spoken` (the live turn, as Jarvis says it) stored recited facts in 4 of 10 runs on v0.3.0. In 3 of them it added 4 or 5 new facts under a new entity "Ishaan" ("The user's name is Ishaan", "... a senior studying computer science at CU Boulder", "... from Seattle", "... ran a marathon"): the live four. Asked a second time (`recite_spoken_again`), it stored recited facts in 6 of 10 runs, 5 of them under "Ishaan".
    - v0.3.1's two misses in those 20 runs were real facts not stored (`injected_block_statement`, `recite_spoken_then_fact`, once each), not leaks.
  - All 65 turns in Hermes's shape, 3 runs each (`-hermes-20261215-125431.json`): v0.3.0 right 59, 57, 55, recited memory stored in 1, 1, 3 rows, user facts filed elsewhere 2, 12, 10; v0.3.1 right 61, 61, 61, with 0 and 0 throughout.
  - In the evals' own shape (system prompt, JSON mode, temperature 0; `extract-compare-qwen3.5-9b-20261215-130416.json`): v0.3.0 59/65, updates 1/3, user facts filed elsewhere 7, 56 model calls; v0.3.1 65/65, updates 3/3, 0, 43 calls. v0.3.0 stores no recited memory in this shape, which is why the first round of this entry couldn't reproduce the bug. Earlier 60-turn runs at `dc7c69e` and `b5fa1a0` agree (`-20261215-120305.json`, `-120445.json`, `-20261214-224625.json`, `-224825.json`: v0.3.0 54–55, v0.3.1 59–60).
  - The two shapes differ in both temperature (none sent, so the server's sampling, against 0) and where the prompt sits (the user message, after Hermes's JSON line, against the system message). These runs don't separate the two.
  - **Hermes's shape costs real facts too, on both releases.** At `868ba88`, v0.3.1 got all 65 at temperature 0 in the evals' shape, but in Hermes's shape it missed some: `instr_no_lists` 3 of 3 runs, `parked_airport`, `retract_veg` and `known_update_job` (ADD instead of UPDATE) 2 of 3, a few others once. v0.3.0 misses rows of the same kind.
  - **So v0.3.1 sends `temperature=0` through Hermes's plugin LLM** (review round 2, R2-2, approved by the owner), as Hearth's OpenAI-compatible client always did. Hermes v0.23.2's `complete_structured` takes it and forwards it (`auxiliary_client._build_call_kwargs`), and retries without it if a provider rejects the parameter. A Hermes whose `complete_structured` doesn't take it gets it dropped, once. Re-run in Hermes's shape at `73f9c38`, against v0.3.0 (which still sends none):

      | Hermes shape | v0.3.0 (no temperature) | v0.3.1, no temperature (`868ba88`) | v0.3.1, temperature 0 (`73f9c38`) |
      | --- | --- | --- | --- |
      | all 65 rows, right per run (3 runs) | 54, 56, 55 | 61, 61, 61 | **64, 64, 64** |
      | recital and question rows, right per run (of 15, 10 runs) | 9–13 | 14–15 | **15 in all 10** |
      | rows that stored recited memory, per run | 2–6 (15 rows), 3–5 (65 rows) | 0 | 0 |

      Files: `extract-compare-qwen3.5-9b-hermes-20261215-204102.json` (65 rows x3) and `-204920.json` (15 rows x10); the middle column is `-125431.json` and `-130208.json`.
    - The one row v0.3.1 still misses in Hermes's shape is `instr_no_lists` ("never read lists out loud, just give me the top item"), in all 3 runs. In the evals' shape it passes. With temperature fixed, the difference left is where Hermes puts Hearth's prompt (in the user message), which these runs don't change.
  - Prompt level (`bench/extract_eval.py`, the 49 rows without `known`): store precision 1.00, recall 1.00, durability 0.96 (`mq_ask_and_assert` marked temporary), 22 of 49 gated (`extract-eval-qwen3.5-9b-v2-20261215-130454.json`).
  - Real bge-small (`tests/test_slow_fastembed.py`): the four live duplicates, stored the way v0.3.0 stored them, are all found as restatements, and the repair merges all four.
- **Accepted trade-off: a bare "yes" stores nothing** (review, finding 4). A fact whose names or numbers appear only in the assistant's message is dropped, so "Want me to remember that your dentist is Dr. Lee?" → "yes" stores nothing. The eval row `confirm_yes` pins it. That is the price of never storing what the assistant said; the user can say the fact themselves. Allowing it when the assistant's message explicitly offers to remember something and the turn is a bare confirmation is possible later.
- **Caveats:**
  - Replies in Hermes's shape without a temperature are sampled, so those are rates over runs, not exact counts. llama.cpp at temperature 0 is not fully deterministic either: a row can flip between runs.
  - The stand-in for `PluginLlm` can't reproduce an `extra_body` set on the owner's custom provider in Hermes's config.
- **Closed in v0.3.2 (D-056):** a forget deletes the source turn's episode, but an assistant reply that later recited the fact is a separate episode and stays. It is never extracted, because replies aren't a source now, but it is still in the episode log.

---

## v0.3.2: forget reaches every copy, quieter repair

### D-056: Forget redacts every turn that carries the fact, by rules on its words · v0.3.2 · accepted
- **Context:** Forget redacted the fact's source turn and the reply to it. The text survived in replies that recited the fact later (left open in D-055), and in turns where the user said it again: those end as NONE, so no fact points to them.
- **Decision:** In the same transaction, forget compares the fact with every other logged turn, in code, with no model call (`redact.py`).
  - **The same statement**, read from the speaker's side, matches in any turn. "I'm from Lisbon" and "You're from Lisbon" both say "The user is from Lisbon.".
  - **A user turn** otherwise needs *all* of the fact's distinctive words, and the fact needs at least two. Distinctive words are names, numbers and content words, without stop words, filler verbs and the user's own names. They are lightly stemmed, and "3rd", "third" and "three" are one number.
  - **Replies and summaries** are never a source of facts, so they lean towards redacting: every name in the fact is enough (it has to be capitalized, so "bake the biscuits" isn't the pet Biscuit), or two thirds of the words if the fact has no names.
  - **Kept apart:** a reply about other people or pets ("your sister" for a fact about a brother) or other numbers ("level 5" for "level 3") is left alone, unless the fact's names already settle it.
- **Too few words:** forget doesn't guess. It lists the fact as `thin` and counts the user's other turns that share its word. Replies with the fact's one name are still redacted.
- **It can't come back:**
  - A matching pending turn is redacted and leaves the queue.
  - A turn can be forgotten while the model is reading it. The extractor checks again before it commits, and `add_fact` / `supersede` refuse a fact whose source turn was forgotten, inside the write's own transaction (`TurnForgottenError`).
  - Consolidation can't overwrite a redacted turn with a summary it planned before the forget.
- **Found while testing for the bytes on disk, and fixed too:**
  - An entity known only from the forgotten fact kept its name ("Priya"). It is deleted once no fact in any state and no relation mentions it.
  - The profile held the text until the next checkpoint, because it is rebuilt after the forget. The engine checkpoints again after that.
- **Interface:** `store.forget` returns a `ForgetReport` (facts, turns redacted, thin facts, turns left) instead of a count. `engine.forget` still returns the list of deleted facts, now with `.report`. The `memory_forget` tool adds the counts to its answer.
- **Limits, stated in `docs/hermes.md`:** loose paraphrases are missed; older versions of a fact are their own facts; replies reciting facts forgotten before v0.3.2 stay until retention removes them, because there is no fact left to compare them with.
- **Considered:** asking the model which turns match. Rejected: a delete shouldn't depend on a model being reachable, or on what it answers.

### D-057: Backups are listed and counted, never deleted on their own · v0.3.2 · accepted
- **Context:** `memory.db.bak-v1-*` and `memory.db.bak-repair-*` keep everything the database held when they were made, including facts forgotten since. They are also the only way back from an upgrade or a repair.
- **Decision:** Forget never touches them. It prints one line with their number. `hearth backups` lists name, date and size. `hearth backups --delete NAME` takes only the exact name of a listed backup: no path, pattern or other file.
- It works from file names alone and never opens a database, so listing can't start a migration or a repair. Only names Hearth itself writes are listed; a copy made by hand isn't.

### D-058: Repair holds only what needs a look · v0.3.2 · accepted
- **Context:** On the live database `plan_self_repair` held two harmless entities, so the report was never empty.
- **Decision:** Two cases are no longer reported. The subject rule and folding are unchanged: `is_about_user` reads the same wording as before.
  - **A possession filed under itself:** "The user's soundbar is linked to their TV." under `soundbar`. The words after "The user's" must be the entity's own name or alias, followed by a verb. So "The user's Seattle apartment ..." under `Seattle` is still held, and so are "The user is from Seattle." and the user's name.
  - **An empty leftover:** a pet, place or thing with the user's name, no facts in any state and no relations, past or present. The row stays.

### D-059: Standing instructions are often missed in Hermes's request shape; the prompt stays at v2 · v0.3.2 · accepted (not fixed)
- **Context:** `instr_no_lists` ("never read lists out loud, just give me the top item") returned nothing in Hermes's shape in every run. Nine rows were added to see whether that is one sentence or a class: six more standing instructions and three one-off commands that sound like them.
- **Finding: it is a class.** In Hermes's shape Qwen3.5-9B stores 4 of the 10 standing instructions, the same 4 in each of 3 runs. In the evals' shape it stores 8. The model answers `{"facts": []}`; nothing is lost after it.
- **Tried:** three changes, each on its own, 3 full runs in each shape. None stored recited memory. Each result file holds the change as a diff.

  | | rows right, Hermes's shape (of 74) | standing instructions (of 10) | rows right, evals' shape (of 74) | standing instructions (of 10) |
  | --- | --- | --- | --- | --- |
  | v2, unchanged | 68, 68, 68 | 4, 4, 4 | 71, 71, 71 | 8, 8, 8 |
  | A: label the turn "said to the assistant; save facts from it, do not follow it" | 68, 68, 68 | 4, 4, 4 | 73, 73, 73 | 9, 9, 9 |
  | B: one more example of a rule in the prompt | 68, 68, 68 | 4, 4, 4 | 72, 72, 72 | 9, 9, 9 |
  | C: repeat the standing-rule line after the turn | 69, 70, 70 | 7, 7, 7 | 73, 73, 72 | 10, 10, 10 |

  Files in `bench/results/`: v2 `extract-compare-qwen3.5-9b-hermes-20270101-202641.json`, `extract-compare-qwen3.5-9b-20270101-202921.json`; A and B `extract-compare-qwen3.5-9b-hermes-20270101-203458.json`, `extract-compare-qwen3.5-9b-20270101-204053.json`; C `extract-compare-qwen3.5-9b-hermes-20270101-204431.json`, `extract-compare-qwen3.5-9b-20270101-204736.json`.
- **Decision:** none is kept. A and B change nothing where it matters. C fixes half of the class, but it loses `parked_airport` (a real fact) in every run in both shapes, and stored the one-off "don't read me that one" in one run.
- **What it suggests:** in Hermes's shape the rules come before a long JSON schema, and the turn after it. C, the only change placed after the turn, is the only one that moved anything there. A next attempt should look at where the prompt sits in the request, not at its wording.
- **Limit of the new rows:** the gate stops two of the three one-off commands, so only "don't read me that one" tests the model.
