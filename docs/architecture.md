# Hearth architecture (as built through v0.2)

How the pieces fit together today. The original target design lives in a private spec; this page covers what actually exists, and marks what's stubbed.

```
 CLI (hearth …)            MCP server (stdio / streamable HTTP)        Hermes provider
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
| `redact.py` | Which logged turns carry a forgotten fact: distinctive words, matching rules | nothing |
| `backups.py` | Lists backup files and deletes one by exact name | nothing |
| `store/sqlite.py` | The only module with SQL. FTS sanitizer, both vector backends, forget scrubbing | SQLite, sqlite-vec, NumPy |
| `embed.py` | `Embedder` protocol, `FastEmbedEmbedder`, `l2_normalize`, `model_cache_status` | fastembed |
| `retrieve.py` | `Retriever`: normalize → embed (LRU) → FTS + vec candidates → exact cosine → relevance floor → score fusion (or RRF) → (graph stub) → cut → format | store, embedder |
| `writer.py` | `BackgroundWriter`: non-blocking job queue, injectable thread factory | — |
| `engine.py` | `HearthEngine`: the public API. Wires the store, embedder, retriever, writer and (optional) LLM; owns the core profile | everything above |
| `llm.py` | `LLMClient` protocol, `OpenAICompatClient`, `llm_from_config` | httpx |
| `scrub.py` | Secret redaction before any LLM call | — |
| `text.py` | `WakePhrases`: the one utterance normalizer shared by recall and the write gate | — |
| `extract.py` | Write gate, extraction and decision prompts, pydantic schemas, `Extractor` pipeline | engine, store, LLM |
| `tools.py` | The memory tools (schemas + one implementation) shared by MCP and Hermes | engine |
| `adapters/hermes/` | `HearthProvider` (Hermes `MemoryProvider`), `make_provider` / `register(ctx)`; `plugin_llm.py`: `HermesPluginLLM`; `registry.py`: the process-wide engine registry. Absolute imports only: Hermes execs this folder as an isolated package (D-042) | engine, tools, Hermes `PluginLlm` |
| `status.py` | The `hermes_status` record in the `meta` table (start, pid, provider #, LLM, self-test), shown by `stats` / `doctor` | store |
| `__init__.py` + `plugin.yaml` (repo root) | Hermes directory-plugin wrapper: puts `src/` on `sys.path` and calls `register_memory_provider` (D-037, D-042). The only manifest; not in the wheel | adapters/hermes |
| `adapters/mcp_server.py` | `MCPServer` (MCP SDK v2): thin wrappers over `tools.py` (5 tools) | engine, tools |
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

## Write path

**Direct** (`remember`, CLI, MCP `memory_remember`): resolve or create the subject entity, check for an exact duplicate (D-011), embed, `add_fact`. With an LLM configured, the candidate instead goes through the same decide/commit step as extraction (D-031). `add_fact` is one transaction covering the fact row, FTS (via trigger), the BLOB, vec0 if enabled, the audit row and the `vec_gen` bump. After commit it patches the NumPy index under the write lock (D-021).

**Conversation** (`observe_turn`, Hermes `sync_turn`): one short transaction logs the user and assistant turns (`add_turn`), with any recalled-memory block a host pasted into them removed first (`strip_injected_memory`, D-055). Then the user episode id goes on the writer queue. Never blocks the reply. On the writer thread, `Extractor.process` runs (§10.1, D-031):
1. **Scrub** secrets; a turn that's mostly secret is skipped (`extracted = 2`).
2. **Gate** (on the wake-stripped turn, D-032): too short, a device command, whole-utterance chit-chat, nothing personal, or a question that asserts nothing ("tell me about myself", D-055) → skipped, with no LLM call. Over the hourly cap (D-034) the turn stays pending.
3. **Extract**: one JSON LLM call returns candidate facts with subjects, kinds, dates and relations. The model sees the user's words and, as context only, the assistant's message *before* the turn, never its reply (which can recite memory). A candidate whose names or numbers appear only in that context is dropped (D-055).
4. **Compare**: up to 5 current facts about the same subject, from FTS and vector hits. Any name for the user (`user`, `me`, `owner_names`, learned names) is the user, and such a fact is worded "The user ..." (D-055). A name is learned only from a fact that starts with the user and states it ("The user goes by Ish"); the store records which facts taught it, so forgetting them, or `hearth names --remove`, takes it back.
4b. **Known facts** (D-055): a candidate that only restates a current fact, about any subject or recalled for this turn, is NONE with no LLM call. It counts as a restatement when its words are the same, or when it is at least `dedupe_threshold` similar with no new name or number, the same people, and the same negation. Recalled facts close to a candidate also go to step 5, so a change can become an UPDATE.
5. **Decide**: one JSON LLM call for the batch returns ADD / UPDATE(id) / DELETE(id) / NONE per candidate. The call is skipped when nothing similar exists. Invalid decisions are dropped.
6. **Commit**: `add_fact` / `supersede` / `retract` plus relations, each in its own transaction.
7. **Profile**: rebuild if a user instruction, preference or attribute changed.
8. **Mark** the episode done. An LLM failure leaves it pending, and `extract_pending` / `hearth extract` retry it later.

## Forget

`forget_candidates(query)` only previews matches. `forget(fact_ids)` is the only delete, and there's no query-to-delete path (D-020). A delete removes the fact row, its FTS terms (followed by FTS `optimize`), its BLOB and vec0 row, its relations, the in-memory index row, and the text of its source episode. It also replaces the fact's snapshots in earlier audit rows with `{id, sha256}`. With `secure_delete` on and a WAL checkpoint afterwards, the text and vector bytes don't survive on disk (D-009).

The same transaction also redacts every other logged turn that carries the fact (`redact.py`, D-056): the same statement in any turn; in a user turn, all of the fact's distinctive words (at least two); in a reply or summary, its names, or two thirds of its words if it has none. Matching pending turns leave the queue, and `add_fact` refuses a fact whose source turn was forgotten while the model was reading it. Entities left with no fact and no relation are deleted. The engine checkpoints again after rebuilding the profile, which held the text too. Backup files are only counted and listed (`backups.py`, D-057).

## Concurrency

There is one write connection behind an `RLock` with `BEGIN IMMEDIATE`, and one autocommit read connection per thread. With WAL, readers never block on the writer. Several processes (Hermes and `hearth mcp`) can open the same file; `busy_timeout = 5000` serializes their writes. A DB can move between sqlite-vec and NumPy hosts (D-006).

## Hermes adapter

`HearthProvider` (D-028) maps the hooks: `prefetch` → `recall(...).block` (behind the personal-query gate, D-029), `queue_prefetch` → `warm`, `sync_turn` → `observe_turn`, `system_prompt_block` → the core profile, `on_memory_write` → `remember(decide=False)` on the writer thread, and tools → `hearthmem.tools`. Every thread is created with Hermes's `spawn_context_thread` through `hermes_thread_factory`, so it runs in the caller's profile. Storage is `<hermes_home>/hearth/`. Extraction uses the user's Hermes model through `HermesPluginLLM` (D-035), checked by a startup self-test that falls back to an OpenAI-compatible endpoint or turns extraction off. Provider instances share one engine per DB file and one embedder per process (D-033), through `registry.py`, so copies of the adapter that Hermes execs under its own module names share them too (D-042). Status goes to the DB (`status.py`) and to the `hermes_plugins.hearth` logger (D-038). Installed with `hermes plugins install hvhvuu/hearth-memory`: Hermes loads the repo root as a directory plugin, and its package manager installs the `pyproject.toml` dependencies into its managed environment (D-037).
