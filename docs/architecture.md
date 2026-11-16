# Hearth architecture (as built in v0.1)

How the pieces fit together today. The original target design lives in a private spec; this page covers what actually exists, and marks what's stubbed.

```
 CLI (hearth …)            MCP server (stdio / streamable HTTP)        [v0.2] Hermes provider
      \                               |                                     /
       \______________________ HearthEngine (engine.py) ___________________/
                                 |          |            |
                 remember/forget/about   recall/search    BackgroundWriter (writer.py)
                 timeline/reindex          (retrieve.py)    one daemon thread, job queue
                                 |          |            |
                                 v          v            v
                           MemoryStore ABC (store/base.py)  <- the engine only sees this
                                 |
                           SQLiteStore (store/sqlite.py): one WAL file
                             facts + facts_fts (FTS5, triggers)
                             fact_embeddings (BLOB, always) -> in-memory NumPy index (default) | facts_vec (vec0, opt-in)
                             entities / relations / episodes / profile / audit / meta
 Models:  Embedder protocol (embed.py) -> FastEmbedEmbedder (bge-small, ONNX, lazy, 2 threads)
          tests: FakeEmbedder (hash bag-of-words), FakeLLM (canned JSON)
```

## Module map

| Module | Role | Talks to |
| --- | --- | --- |
| `config.py` | `Config` dataclass: defaults, then TOML/JSON, then `HEARTH_*` env, then explicit overrides | — |
| `models.py` | Dataclasses (`Fact`, `Entity`, `Relation`, `Episode`, `ScoredFact`, `RecallResult`, `RememberResult`, `AboutResult`), `utc_now()`, `norm_name()` | — |
| `errors.py` | `HearthError` → `ConfigError`, `StoreError` → `ModelMismatchError` | — |
| `store/schema.sql` + `migrations.py` | Schema v1, applied in one transaction keyed on `PRAGMA user_version` | SQLite |
| `store/base.py` | `MemoryStore` ABC (spec §7 + 6 extensions, D-010, D-022) | — |
| `store/sqlite.py` | The only module with SQL. FTS sanitizer, both vector backends, forget scrubbing | SQLite, sqlite-vec, NumPy |
| `embed.py` | `Embedder` protocol, `FastEmbedEmbedder`, `l2_normalize`, `model_cache_status` | fastembed |
| `retrieve.py` | `Retriever`: normalize → embed (LRU) → FTS + vec candidates → exact cosine → relevance floor → score fusion (or RRF) → (graph stub) → cut → format | store, embedder |
| `writer.py` | `BackgroundWriter`: non-blocking job queue, injectable thread factory | — |
| `engine.py` | `HearthEngine`: the public API. Wires the store, embedder, retriever and writer | everything above |
| `adapters/mcp_server.py` | `MCPServer` (MCP SDK v2) with 5 tools | engine |
| `importers.py` | Parse Hermes `USER.md` / `MEMORY.md` (`§`-delimited) | — |
| `bench.py` | Synthetic-DB latency benchmark, `RandomEmbedder` | engine, store |
| `cli.py` | `hearth` argparse CLI. The only place `print` is allowed | engine, bench, importers |

## Read path (`recall`)

1. `normalize`: strip a leading wake phrase, collapse whitespace. Fewer than 2 words means an empty result, with no embed call.
2. `embed_query`: per-engine LRU (256 entries) keyed on casefolded text. The bge query instruction is prepended (D-004).
3. `search_text`: the sanitizer quotes each non-stopword token and joins them with OR, ranked by `bm25()`, current facts only.
4. `search_vector`: by default (NumPy, D-026) it's a matmul against an in-memory index keyed on `meta.vec_gen` (D-007). This process's own writes patch that index in place, so there's no reload after a write; another process's writes trigger a full reload (D-021). With `vector_backend = "sqlite-vec"` it's a vec0 KNN query with `k * 4` over-fetch, then a current-only filter.
5. Load the candidate rows and their stored vectors, and compute the exact cosine for **every** candidate, keyword-only ones included.
6. Relevance floor (D-022): keep a candidate if `cos ≥ min_cos` (0.45), or if it has a keyword hit and `cos ≥ min_cos_keyword` (0.0).
7. Score (D-022, D-023): `fusion = "score"` (default) computes `α·cos + (1−α)·kw + entity_boost`, then multiplies by `1 + recency_boost·2^(−age/half_life)`. With α = 1.0, ranking is by meaning, and keywords work through candidates and the floor. `fusion = "rrf"` keeps the original rank fusion for ablation.
8. Graph hop: a stub until v0.3.
9. `min_score` cut, `top_k`, `max_tokens` budget (len/4). Then format the plain block, or `""` when nothing survived.
10. Hand the recalled ids to the writer for `mark_recalled`. The read path itself never writes (D-013, enforced by a test).

Quality is tracked on `tests/data/recall_eval.jsonl` with `bench/recall_eval.py` (hit@1, hit@5, miss rate, false-inject rate).

## Write path (v0.1)

`remember` resolves or creates the subject entity, checks for an exact duplicate (D-011), embeds the passage, and calls `add_fact`. `add_fact` runs as one transaction covering the fact row, FTS (via trigger), the BLOB, vec0, the audit row, and the `vec_gen` bump. After commit, still under the write lock, it patches the NumPy index. LLM extraction and the ADD/UPDATE/DELETE/NONE decision step arrive in v0.2, on the same writer queue.

## Forget

`forget_candidates(query)` only previews matches. `forget(fact_ids)` is the only delete, and there's no query-to-delete path (D-020). A delete removes the fact row, its FTS terms (followed by FTS `optimize`), its BLOB and vec0 row, its relations, the in-memory index row, and the text of its source episode. It also replaces the fact's snapshots in earlier audit rows with `{id, sha256}`. With `secure_delete` on and a WAL checkpoint afterwards, the text and vector bytes don't survive on disk (D-009).

## Concurrency

There is one write connection behind an `RLock` with `BEGIN IMMEDIATE`, and one autocommit read connection per thread. With WAL, readers never block on the writer. Several processes (Hermes and `hearth mcp`) can open the same file; `busy_timeout = 5000` serializes their writes. A DB can move between sqlite-vec and NumPy hosts (D-006).

## Where v0.2 plugs in

- `writer.py`: extraction jobs (scrub → gate → extract → compare → decide → commit) on the existing queue. The Hermes adapter passes `spawn_context_thread` as the `thread_factory`.
- `engine.observe_turn`: inserts episodes synchronously and enqueues extraction.
- `adapters/hermes/`: `HearthProvider` maps `prefetch` → `engine.recall(...).block`, `queue_prefetch` → `engine.warm`, `sync_turn` → `observe_turn`, and the tool calls → the same functions the MCP tools use.
