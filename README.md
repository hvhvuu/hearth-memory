# Hearth

[![PyPI](https://img.shields.io/pypi/v/hearthmem)](https://pypi.org/project/hearthmem/)
[![Python versions](https://img.shields.io/pypi/pyversions/hearthmem)](https://pypi.org/project/hearthmem/)
[![CI](https://github.com/hvhvuu/hearth-memory/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hvhvuu/hearth-memory/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/hvhvuu/hearth-memory)](https://github.com/hvhvuu/hearth-memory/blob/main/LICENSE)

> Local-first memory engine for voice assistants. **Memory that stays home.**

**Status: alpha (v0.3.2).** The storage core, hybrid recall, CLI, MCP server, background fact extraction and the Hermes Agent provider work and are tested. Under Hermes, extraction uses your own Hermes model, with any OpenAI-compatible endpoint as a fallback. Expect breaking changes until v1.0.

Hearth gives an assistant long-term memory about its user. Everything lives in one local SQLite file, there's no server to run, and nothing leaves the machine. It's built for voice, where every extra second hurts. Recall runs inline *before* the model call: keyword search (SQLite FTS5) and vector search (an in-memory NumPy index by default, or sqlite-vec) gather candidates, which are ranked by semantic similarity, filtered by a relevance floor, and turned into a short block of facts for the prompt. Everything runs on the CPU with a small ONNX embedding model (`BAAI/bge-small-en-v1.5` via fastembed). It needs no GPU and no torch.

- **One file.** Facts, history, keyword index, vectors, entity graph and audit log live together in one SQLite DB (WAL mode).
- **Facts are versioned, not overwritten.** An update closes the old fact and links it to the new one, so you can ask for the timeline.
- **Forget means forget.** A hard delete removes the fact row, its keyword-index terms, its vector, its relations, its text in the audit log, and the conversation turn it came from, and the freed pages on disk are zeroed. Since v0.3.2 it also redacts other logged turns that repeat the fact: replies that recited it, and turns where you said it again. That matching is done by rules on the words, so a loose paraphrase can be missed, and a fact with too few distinctive words is reported instead of guessed at. Backup files are never touched, because they are the way back from an upgrade: `hearth forget` says how many still hold the old text, and `hearth backups` lists and deletes them. Deleting always takes explicit fact ids; a query can only preview. [What forget covers](https://github.com/hvhvuu/hearth-memory/blob/main/docs/hermes.md#what-forget-covers) has the full list.
- **Windows, Linux and macOS**, Python 3.11+. If sqlite-vec can't load on your system, Hearth uses its NumPy index, which is the default anyway.

## Why Hearth

There are good memory layers already. Hearth is narrower on purpose: it's built for a **voice assistant running on modest home hardware with a local model**, and every claim below is measured on that setup.

- **Built for voice latency.** Recall runs inline before the model call within a spoken-reply budget: 27.0 / 34.3 ms p50 / p95 at 10,000 facts on a 2-core mini PC (v0.3.1, [`bench/results/latency-minipc-v0.3.1.json`](https://github.com/hvhvuu/hearth-memory/blob/main/bench/results/latency-minipc-v0.3.1.json)). A personal-query gate skips memory entirely for questions that don't need it, so small talk doesn't drag old facts into the prompt.
- **Works with a small local model.** Fact extraction is tuned and evaluated against a 9B model (Qwen3.5-9B on a consumer GPU), not only large cloud models. In v0.3.1, run through Hearth's whole write path the way Hermes sends it, Qwen3.5-9B handled 64 of 65 test turns correctly in each of 3 runs and never stored memory recited back to it ([`bench/results/extract-compare-qwen3.5-9b-hermes-20261215-204102.json`](https://github.com/hvhvuu/hearth-memory/blob/main/bench/results/extract-compare-qwen3.5-9b-hermes-20261215-204102.json)). Its weak spot is standing instructions ("never spell out web addresses"): with more of them in the test set, it stored 4 of 10 ([`bench/results/extract-compare-qwen3.5-9b-hermes-20270101-202641.json`](https://github.com/hvhvuu/hearth-memory/blob/main/bench/results/extract-compare-qwen3.5-9b-hermes-20270101-202641.json)).
- **Memory you can trust and inspect.** Updates supersede old facts instead of piling up, forgetting is a real delete by id, and (from v0.3) temporary facts expire and the whole memory exports to an Obsidian vault you can browse.
- **Fails closed.** If Hearth can't load or its database can't open, Hermes falls back to its built-in memory and the assistant keeps answering.
- **Tested in daily use.** Hearth runs as the memory of the author's own home voice assistant (Home Assistant → Hermes Agent), and real-use findings drive each release (see [Results by release](#results-by-release)).

## Results by release

Each release adds a row. Numbers come from `bench/` and the eval scripts, except those labeled (manual), which were read by hand and recorded with their method and source. Every number cites a JSON file committed under [`bench/results/`](https://github.com/hvhvuu/hearth-memory/tree/main/bench/results/) (sources below the table; how to reproduce them: [docs/benchmarks.md](https://github.com/hvhvuu/hearth-memory/blob/main/docs/benchmarks.md)).

| Release | Recall hit@1 / hit@5 | Small talk that injected memory | Recall p50 / p95, mini PC, 10k facts | Extraction precision / recall (Qwen3.5-9B) | Voice turn with memory (STT + processing) |
| --- | --- | --- | --- | --- | --- |
| v0.2.2 | 0.77 / 0.90 (41-query set) | 10% | 23.0 / 31.0 ms | not measured (eval added in v0.3) | 0.4–0.5 s + 2.3–2.7 s (GPT model) |
| v0.3 | 0.71 / 0.91 (45-query set; 0.77 / 0.90 on the 41-query set) | 10% | 27.0 / 34.3 ms (v0.3.1) | 1.00 / 0.96 (43-turn test set) | pending |

The recall set grew in v0.3 (4 multi-hop questions such as "where does my sister live"). On the same 41-query set, v0.2.2 and v0.3 score the same. See [decision D-054](https://github.com/hvhvuu/hearth-memory/blob/main/docs/decisions.md).

Sources (file under `bench/results/` → JSON path = number shown; checked by `bench/check_readme.py`):
- v0.2.2: `recall-eval-windows-20261116-025443.json#defaults.hit@1` = 0.77, `recall-eval-windows-20261116-025443.json#defaults.hit@5` = 0.90, `recall-eval-windows-20261116-025443.json#defaults.false_inject_rate` = 10%, `minipc-numpy.json#scenarios.warm.total.p50` = 23.0, `minipc-numpy.json#scenarios.warm.total.p95` = 31.0
- v0.2.2: `manual-voice-20261116.json#stt_s.min` = 0.4 (manual), `manual-voice-20261116.json#stt_s.max` = 0.5 (manual), `manual-voice-20261116.json#processing_s.min` = 2.3 (manual), `manual-voice-20261116.json#processing_s.max` = 2.7 (manual)
- v0.3: `recall-eval-windows-20261214-192235.json#defaults.hit@1` = 0.71, `recall-eval-windows-20261214-192235.json#defaults.hit@5` = 0.91, `recall-eval-windows-20261214-192235.json#defaults.false_inject_rate` = 10%, `recall-compare-windows-20261214-201737.json#cells.2.metrics.hit@1` = 0.77, `recall-compare-windows-20261214-201737.json#cells.2.metrics.hit@5` = 0.90
- v0.3: `latency-minipc-v0.3.1.json#scenarios.warm.total.p50` = 27.0, `latency-minipc-v0.3.1.json#scenarios.warm.total.p95` = 34.3
- v0.3: `extract-eval-qwen3.5-9b-v2-20261214-192325.json#score.pipeline.store_precision` = 1.00, `extract-eval-qwen3.5-9b-v2-20261214-192325.json#score.pipeline.store_recall` = 0.96, `extract-eval-qwen3.5-9b-v2-20261214-192325.json#turns` = 43

**Field notes, first month live (v0.2.2 through v0.3.1, from `hearth report` on the mini PC on 2026-12-22):** 125 user turns are logged (`field-20261221.json#memory.episodes_user` = 125). 12 facts were added in that time (`field-20261221.json#memory.audit_ops.add` = 12), 7 were deleted by hand (`field-20261221.json#memory.audit_ops.forget` = 7), and 5 are current (`field-20261221.json#memory.facts_current` = 5). The deletions were the owner's review: three v0.2.2 mistakes (a device command stored as a standing instruction, a temporary location stored as permanent, a sentence overheard from a TV), which v0.3's device-action gate, prompt v2 and fact expiry target; and the four duplicates v0.3.0 stored from Jarvis's answer to "tell me something about myself", fixed in v0.3.1 ([D-055](https://github.com/hvhvuu/hearth-memory/blob/main/docs/decisions.md)). After that, the v0.3.1 repair only had the name fact left to move onto the user (owner's review).

## Quick start

```bash
pip install hearthmem                # with the MCP server: pip install "hearthmem[mcp]"

hearth init                          # create the DB, download the embedding model (~130 MB, once)
hearth doctor                        # check FTS5, vector backend, model, embed latency

hearth remember "The user's dog is named Biscuit."
hearth remember "Sam lives in Seattle." --subject Sam --subject-type person
hearth recall "Hey Jarvis, what's my puppy called?" --timings
hearth forget "Biscuit"              # shows matching facts with ids; deletes nothing
hearth forget --id 1                 # hard-deletes exactly that fact
hearth backups                       # backup files, which still hold forgotten text
hearth stats
```

Data lives in `%LOCALAPPDATA%\hearth` on Windows and `~/.local/share/hearth` on Linux and macOS. Override it with `--data-dir` or `HEARTH_DATA_DIR`.

### Seed from Hermes's built-in memory

```bash
hearth import-hermes --hermes-home <path-to-hermes-home> --dry-run   # preview
hearth import-hermes --hermes-home <path-to-hermes-home>
```

This reads `memories/USER.md` and `memories/MEMORY.md` (entries separated by `§`). Re-running it is safe because duplicates are skipped.

## Use it with Hermes Agent

Install it as a Hermes plugin, which keeps it across `hermes update`, and make it the memory provider:

```bash
hermes plugins install hvhvuu/hearth-memory --enable
```

Hearth then:
- recalls relevant facts before each model call;
- extracts new facts in the background after each turn;
- keeps a short core profile in the system prompt;
- adds `memory_search` / `memory_about` / `memory_timeline` / `memory_forget` tools.

See [docs/hermes.md](https://github.com/hvhvuu/hearth-memory/blob/main/docs/hermes.md) for setup, extraction options and switching over from Honcho.

## Use it from Claude Desktop, Cursor, or any MCP client

`hearth mcp` serves over stdio, or `hearth mcp --http 8765` serves streamable HTTP on `127.0.0.1`. Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "hearth": {
      "command": "hearth",
      "args": ["mcp"]
    }
  }
}
```

On Windows, if `hearth` isn't on the PATH Claude Desktop sees, use the full path to the executable, for example `C:\\path\\to\\venv\\Scripts\\hearth.exe`.

Tools: `memory_search`, `memory_about`, `memory_timeline`, `memory_forget` (by id, after the user confirms), and `memory_remember`.

## Use it from Python

```python
from hearthmem import Config, HearthEngine

with HearthEngine(Config.load()) as mem:
    mem.remember("The user prefers short spoken answers.", kind="preference")
    result = mem.recall("hey jarvis how should you answer me")
    print(result.block)  # ready to inject into a prompt; "" when nothing is relevant
    print(result.timings_ms)  # embed / fts / vec / fuse / ... / total
```

## Latency

Numbers come only from `bench/` (`hearth bench latency --facts 10000`). Each run records its host in its JSON file under [`bench/results/`](https://github.com/hvhvuu/hearth-memory/tree/main/bench/results/).

| Host | Vector backend | Facts | warm p50 / p95 | right after a write, p50 / p95 |
| --- | --- | --- | --- | --- |
| **Target mini PC**: Ryzen Embedded V1202B (2C/4T), Windows 10 LTSC 1809, Python 3.12 | **NumPy (default)** | 10,000 | **23.0 / 31.0 ms** | **21.5 / 29.6 ms** |
| Target mini PC: Ryzen Embedded V1202B (2C/4T), Windows 10 LTSC 1809, Python 3.12 | sqlite-vec 0.1.9 | 10,000 | 43.2 / 53.6 ms | 43.6 / 52.4 ms |
| Windows 11 laptop, 16 logical CPUs, Python 3.12 | NumPy (default) | 10,000 | 10.7 / 12.0 ms | 10.9 / 12.0 ms |
| Windows 11 laptop, 16 logical CPUs, Python 3.12 | sqlite-vec 0.1.9 | 10,000 | 22.7 / 24.8 ms | 23.0 / 25.0 ms |

The target is recall under 100 ms p95 on the mini PC, and both backends meet it there. NumPy is the default because it's about twice as fast end to end; its vector-search step takes 1.6 ms against 21.7 ms for sqlite-vec. Mini PC results are in [`minipc-numpy.json`](https://github.com/hvhvuu/hearth-memory/blob/main/bench/results/minipc-numpy.json) and [`minipc-sqlite-vec.json`](https://github.com/hvhvuu/hearth-memory/blob/main/bench/results/minipc-sqlite-vec.json).

These times include embedding the query with bge-small on 2 ONNX threads, which takes about 15 ms of each total on the mini PC and about 7 ms on the laptop. Facts get synthetic vectors, and queries use the real model. "Right after a write" adds one fact before every query, which is what background extraction does between turns. The slowest single query on the mini PC took 92 ms, caused by one 76 ms keyword-search spike in the warm run.

## Recall quality

[`tests/data/recall_eval.jsonl`](https://github.com/hvhvuu/hearth-memory/blob/main/tests/data/recall_eval.jsonl) is a small labeled set of spoken-style queries, 10 of which should inject nothing. `python bench/recall_eval.py` scores it with the real model and sweeps the fusion settings. The table is from v0.2.2's version of the set (30 facts, 41 queries); v0.3 added 3 facts and 4 multi-hop queries and scores the same on the old set (D-054).

| Fusion | hit@1 | hit@5 | answerable queries with nothing injected | should-be-empty queries that injected something | facts injected per query |
| --- | --- | --- | --- | --- | --- |
| Default (cosine ranking, relevance floor 0.45, personal-query gate) | 0.77 | 0.90 | 6% | 10% | 2.8 |
| Same, without the personal-query gate | 0.81 | 0.94 | 3% | 90% | 3.6 |
| Spec baseline (RRF, no floor) | 0.74 | 0.97 | 0% | 100% | 5.0 |

The set is small, so treat these as a regression floor, not a benchmark. bge-small's similarity scores for relevant and irrelevant facts overlap a lot, so no similarity cutoff on its own keeps small talk from picking up memories; raising it drops real answers first (for example "can I eat shrimp" → "allergic to shellfish"). The personal-query gate works on the query instead: prefetch runs only when the query has a first-person word or names someone or something Hearth knows about. The one answerable query it drops ("how hot is it going to be today") needs a Fahrenheit preference. That's an instruction, and instructions come first in the core profile that Hermes adds to every system prompt.

## Configuration

Settings load in this order, later wins: defaults, then `<data_dir>/hearth.toml`, then `HEARTH_*` environment variables. Common keys: `top_k` (5), `candidate_k` (20), `max_tokens` (400), `wake_phrases` (`["hey jarvis", "jarvis"]`), `embed_threads` (2), `vector_backend` (`numpy`, the default; `sqlite-vec`; or `auto`, which uses sqlite-vec when it loads), `embedding_model`. Recall tuning: `prefetch_gate` (`personal` | `always`), `fusion` (`score` | `rrf`), `fusion_alpha` (1.0), `min_cos` (0.45), `min_cos_keyword` (0.0), `max_cos_drop` (0, off), `recency_boost` (0.1), `recency_half_life_days` (30). After changing the model, run `hearth reindex`, then re-tune with `bench/recall_eval.py`. To add your own real queries to the eval, put them in `tests/data/recall_eval.local.jsonl` (same format, gitignored), and the script merges them in.

Extraction: `llm_mode` (`openai_compat`; `hermes`, the default under Hermes), `llm_base_url`, `llm_model`, `llm_api_key` (better as the env var `HEARTH_LLM_API_KEY`), `llm_timeout_s` (30), `max_extractions_per_hour` (60), `gate_min_words` (3; contractions count as two words), `gate_patterns` (regexes for device commands and small talk that never reach the LLM). Without an endpoint, turns are still logged, and `hearth extract` processes them later.

## Development

```bash
python -m venv .venv && .venv/Scripts/activate   # Linux: source .venv/bin/activate
pip install -e ".[dev,mcp]"
pytest                    # fast suite; never downloads models or calls LLMs
pytest -m slow            # real-model tests (downloads bge-small once)
ruff check . && ruff format --check . && mypy src
```

## Roadmap

- **v0.2:** Hermes Agent memory provider, async LLM fact extraction (ADD / UPDATE / DELETE / NONE) through your Hermes model or any OpenAI-compatible endpoint, secret scrubbing, core profile, personal-query prefetch gate.
- **v0.3 (in progress):** extraction quality on local models (device-action gate, temporary facts that expire, extraction eval), nightly consolidation, entity graph hops in recall, Obsidian vault export and `hearth facts`.
- **v0.4:** LongMemEval and LoCoMo benchmarks against baselines, optional Neo4j backend.

## License

MIT
