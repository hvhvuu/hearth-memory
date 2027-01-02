# Benchmarks: how each number is measured

Every number in the README comes from a JSON file committed under [`bench/results/`](../bench/results/). The [index there](../bench/results/README.md) lists each file with its date, host, release and command. This page covers how each benchmark works, what it leaves out, and how to reproduce each number with one command.

Two checks run with the test suite:
- `bench/check_readme.py`: every number in the README's "Results by release" table must cite a result file, and match it. Citations of manual measurements must be labeled "(manual)", and a "Field notes" paragraph must cite a `field-*.json` file or say "snapshot pending".
- `bench/index_results.py --check`: the index must list every file.

## Result files

Every script writes its JSON through `hearthmem.results.write_result` (result schema 2, from v0.3; [D-053](decisions.md)). Each file records:

- `schema_version`, `run_id`, `kind`, `timestamp`;
- `command`: the exact command line, with the home folder shown as `~` and URLs as `<url>`;
- `git_sha` and `git_dirty` of the code that ran;
- `allow_dirty`: whether the dirty-tree refusal below was overridden;
- `env`: Hearth, Python and SQLite versions, OS, CPU count, vector backend, embedding model;
- `config`: the effective config, with paths, hosts and keys shown only as `<set>`;
- `dataset`: the dataset's repo-relative name, its SHA-256 and its line count; for synthetic data, the generator and seed;
- the benchmark's aggregates, plus raw per-item results (per query, per turn).

Writing into `bench/results/` from a checkout with uncommitted changes to tracked files is refused, so every committed number can be traced to a commit. `--allow-dirty` overrides the refusal and is recorded in the file. Untracked files don't count as changes. Files written before v0.3 have less; the index marks their command as "not recorded".

The README's own reruns are made from a clean `git worktree` of the commit being measured:

```bash
git worktree add --detach ../hearth-bench HEAD
cd ../hearth-bench
PYTHONPATH=src python bench/recall_eval.py --committed-only   # etc.
```

## Recall latency

**Measures:** time spent inside `recall()` (the prefetch path), step by step:
- `embed`: the query embedding;
- `fts` and `vec`: the two searches;
- `entities`: entity matching;
- `load`: loading facts;
- `fuse`: score fusion;
- `graph`: the graph hop (v0.3);
- `format`: building the prompt block;
- `total`.

It reports p50, p95, max and mean per step, in milliseconds.

**Data:** synthetic. `hearthmem.bench.populate` fills a fresh database with N facts from templates (people, places, things) and with relations: user → sibling, friend or acquaintance; people → places visited.

The fact vectors are random unit vectors. Search cost depends on N and the dimension, not on meaning. `--embed-facts` embeds the facts with the real model instead, which is slower to build and gives the same timings.

Queries always go through the real model (bge-small-en-v1.5, 2 ONNX threads), with the query cache off, so `embed` is measured honestly. Every query either names a known person or uses first person, so the personal-query gate never skips one. The raw per-query timings in the file show this.

**Procedure:**
1. Load the model, outside the timings (`model_load_ms`).
2. Run 10 warm-up queries.
3. Run 200 queries against a quiet database (`warm`).
4. Run 200 more with one fact written before each (`after_write`). Each write happens between turns, the way extraction does in real use, and isn't timed.

Seed 7.

**Leaves out:**
- Hermes's own overhead;
- the time an LLM takes to answer;
- process start-up;
- the first query after a cold start: the warm-up absorbs it.

The mini PC target is under 100 ms p95 (see CLAUDE.md, "Target hardware").

**Reproduce** (on the machine you want numbers for):

```bash
hearth bench latency --facts 10000 --out bench/results/latency-<host>-v<version>-<date>.json
```

Compare two releases by installing each in turn and running the same command, alternating the order. v0.3's before/after numbers used two rounds, v0.2.2 then v0.3.0 each time.

## Recall quality

**Measures:**
- `hit@1` and `hit@5`: over answerable queries, whether the expected fact is ranked first, or appears among the injected facts.
- `miss_rate`: answerable queries where nothing was injected.
- `false_inject_rate`: over small-talk queries that should inject nothing (the README's "small talk that injected memory"), the share that injected something.
- `avg_injected`: facts injected per query.
- `multi_hop`: hit@1 and hit@5 on queries that need the graph hop (v0.3).

**Data:** [`tests/data/recall_eval.jsonl`](../tests/data/recall_eval.jsonl), a hand-labelled set:
- 33 facts, with subjects and relations;
- 35 answerable queries, 4 of them multi-hop;
- 10 that should inject nothing.

The facts are embedded with the real model, and recall runs with the release's defaults. Gitignored local additions (the owner's own queries, D-030) are merged only without `--committed-only`. Committed numbers always use `--committed-only`.

**Ablations:** defaults are scored with the graph hop on and off (`no_graph`). `--graph-sweep` also scores `graph_decay` × `graph_facts_per_entity` × `graph_min_cos` (D-050). The plain run also sweeps the fusion weights and cut-offs and reports the Pareto front.

**Leaves out:**
- Real conversations: the set is small and synthetic, and the queries are typed text, not transcribed speech.
- Statistical significance: with 35 answerable queries, one query moves hit@k by 0.029.

**Reproduce:**

```bash
python bench/recall_eval.py --committed-only --graph-sweep
```

**Comparing releases on the same data.** hit@k is only comparable on the same set, and the set grows. `bench/recall_compare.py` scores several commits on several datasets and lists every query whose outcome changed. Each commit is checked out into a temporary worktree and run in its own process with that release's defaults; each dataset is read from git at a given commit. For example, v0.2.2 against HEAD on both release sets (D-054):

```bash
python bench/recall_compare.py --code d4a9ddd --code HEAD \
    --data d4a9ddd:tests/data/recall_eval.jsonl --data HEAD:tests/data/recall_eval.jsonl
```

## Extraction quality

**Measures:** whether the extractor stores the right thing for a user turn. Each turn is labelled "should store nothing" or "should store a fact matching this pattern, with one of these kinds and this durability". Reported:
- precision, recall and F1 on "should store";
- whether the stored text matches the pattern;
- kind accuracy and durability accuracy;
- per-category accuracy, and the wrong items.

There are two views:
- `llm`: the prompt alone, every turn sent to the model;
- `pipeline`: what Hearth would store. The write gate runs first, then the model, then the filters for device actions and for facts taken from the assistant's words. The README uses `pipeline`.

**Data:** [`tests/data/extract_eval.jsonl`](../tests/data/extract_eval.jsonl), 74 synthetic turns (43 until v0.3.0, 65 in v0.3.1):
- durable facts and temporary facts;
- standing instructions and retractions;
- device commands, questions, small talk;
- since v0.3.2, more standing instructions, and one-off commands that sound like them ("don't read me that one");
- ambient speech, such as a TV in the background;
- since v0.3.1 (D-055):
  - the assistant reciting memory back, as the reply, as the earlier message, or as a pasted `<memory-context>` block, including spoken, second-person recitals like the live one ("Sure! You're Ishaan, a senior studying computer science at CU Boulder...");
  - a bare "yes" to the assistant offering to remember something, which stores nothing on purpose (D-055);
  - questions about the user that assert nothing;
  - restatements of known facts, and real changes to them.

A row can carry:
- `context`: the assistant's message before the turn;
- `forbid`: a pattern no stored fact may match;
- `known`: facts already stored.

`expect` can be `update`. The 16 rows with `known` facts need a store and the decision step, so `bench/extract_eval.py` scores the other 58 and `bench/extract_compare.py` scores all 74.

Only the prompt and these turns are sent to the endpoint.

**Model details recorded:**
- from the endpoint's `/v1/models`: llama.cpp's model metadata (parameter count, file type or quantization, context size);
- the requested temperature (0) and seed;
- the prompt version and the prompt's SHA-256;
- per-turn latency, request count and token counts.

**Leaves out:** the decision step (update or retract against existing facts); `bench/extract_compare.py` covers it. Also any effect of the LLM server being busy with other requests.

**Reproduce:**

```bash
EXTRACT_EVAL_BASE_URL=http://<llama.cpp host>:8080/v1 python bench/extract_eval.py --model qwen3.5-9b
# --prompt v1 scores the v0.2 prompt; --api-key-env NAME for hosted endpoints
```

**End to end, across releases** (`bench/extract_compare.py`, D-055). Measures what each release actually *stores*. Every turn runs through a fresh engine with the row's `known` facts stored, then:
- the turn's prefetch recall;
- `observe_turn` with the reply (and with the earlier message when the row has `context`);
- extraction, the filters, the known-fact check, the decision step, and the commit.

Each `--code` commit runs from its own temporary worktree, in its own process, using only engine APIs every release has. Reported per release:
- rows right;
- precision and recall on "should store";
- updates right;
- rows where recited memory was stored;
- new facts worded "The user ..." but filed under another entity;
- model calls;
- which rows changed between releases.

Unlike `extract_eval.py`, the prompt carries the real date and time, not a fixed one. With llama.cpp at temperature 0, a turn's outcome can still change between runs (across four runs, two of the 60 turns did: `parked_airport` and `instr_no_lists`), so run it more than once.

```bash
EXTRACT_EVAL_BASE_URL=http://<llama.cpp host>:8080/v1 python bench/extract_compare.py \
    --code bfd4c6c --code HEAD --data HEAD:tests/data/extract_eval.jsonl
```

**As Hermes sends it** (`--request-shape hermes`). The default request is the evals' own: system and user messages, JSON mode, temperature 0. Under Hermes, extraction goes through `PluginLlm.complete_structured` instead, and that request differs (Hermes v0.23.2, `agent/plugin_llm.py` and `agent/auxiliary_client.py`):
- the system message is only Hermes's "Respond with a single JSON object ..." line;
- Hearth's prompt is in the user message, followed by `Schema name:`, the whole JSON schema, and then the turn;
- `response_format` is `json_schema` (`strict: false`);
- `temperature` and `max_tokens` only if the caller passes them. v0.3.0 passes neither, so the server's own sampling settings apply; v0.3.1 passes temperature 0.

In this mode each release runs through its own Hermes adapter, over a stand-in for `PluginLlm` that builds that request. It can't reproduce an `extra_body` set on the custom provider in the owner's Hermes config. Without a temperature replies are sampled, so `--repeat N` runs each release N times, and `--rows REGEX` picks rows. The result records the shape and a per-release summary across runs.

Results, Qwen3.5-9B (D-055):
- On the 15 recital and question turns, 10 runs each (`extract-compare-qwen3.5-9b-hermes-20261215-130208.json`), v0.3.0 stored recited memory in 3 to 6 rows of every run, mostly filed under a new "Ishaan" entity: the live bug. v0.3.1 stored none.
- On all 65 turns, 3 runs each (`extract-compare-qwen3.5-9b-hermes-20261215-125431.json`), v0.3.1 got 61 right in every run, against 65 in the evals' own shape (`extract-compare-qwen3.5-9b-20261215-130416.json`). The misses are real facts not stored, and v0.3.0 has the same kind: Hermes's request costs some quality whatever the release.
- With v0.3.1 sending temperature 0 through Hermes (`extract-compare-qwen3.5-9b-hermes-20261215-204102.json`, `-204920.json`): 64 of 65 right in each of 3 runs, and all 15 recital and question turns right in all 10 runs. The one miss left, `instr_no_lists`, passes in the evals' shape.
- On v0.3.2's 74 turns, same prompt, 3 runs each: 68 right in Hermes's shape (`extract-compare-qwen3.5-9b-hermes-20270101-202641.json`) and 71 in the evals' shape (`extract-compare-qwen3.5-9b-20270101-202921.json`). All 6 misses in Hermes's shape are standing instructions. The prompt changes tried against that are in D-059.

```bash
EXTRACT_EVAL_BASE_URL=http://<llama.cpp host>:8080/v1 python bench/extract_compare.py \
    --code bfd4c6c --code HEAD --data HEAD:tests/data/extract_eval.jsonl \
    --request-shape hermes --repeat 3
```

## Consolidation

**Measures:** the nightly job (D-049) on a large database, in two runs. For each run:
- time;
- peak traced Python memory (`tracemalloc`);
- what it did: expired, merged, blocked merges, episodes summarized or deleted.

**Data:** the latency benchmark's synthetic database (random vectors, no model needed), plus planted cases with known answers:
- near-duplicate pairs (cosine ≈ 0.97), which should merge;
- contradiction pairs that differ in a number, which must stay apart;
- temporary facts that expired an hour ago, which should close;
- finished episodes past retention, which should be summarized or deleted;
- old *pending* episodes, which must not be touched.

**Checks recorded in the file:** every planted case went the right way, and the second run changed nothing.

**Leaves out:**
- Real-model similarity: the dedupe guards' behaviour on real text is tested in `tests/test_consolidate.py`.
- Memory outside Python's allocator: SQLite's page cache and NumPy's BLAS buffers.

**Reproduce:**

```bash
python bench/consolidate_bench.py --facts 10000
```

## Field notes (live use)

**Measures:** how Hearth behaves in daily use. `hearth report` reads the live database and a local metrics table:
- counts: turns, gated turns, extractions, facts by kind and durability, expired, superseded, forgotten;
- prefetch gate skip rate;
- recall latency p50/p95, and facts injected per turn;
- extraction latency and failures;
- the last consolidation run.

The metrics table keeps 30 days (`episode_retention_days`) and at most 50,000 rows. It never leaves the machine: Hearth has no telemetry.

**Privacy:** the report contains counts and timings only. No fact text, episode text, entity names, paths or hosts, checked by `tests/test_report.py`. It's still worth reading before committing one.

**Reproduce** (on the machine running Hermes, then in a clone of this repo):

```bash
hearth --data-dir <hermes_home>/hearth report --out field.json
# copy field.json to bench/results/field-v<version>-<date>.json, read it, then:
python bench/index_results.py
```

Writing straight into a `bench/results/` folder needs a clean git checkout of the code that ran (see "Result files"). The plugin as Hermes installed it may not be one, so write the report elsewhere and copy it in.

Field numbers describe one household's use and aren't comparable across homes. Until a report is committed, a README field note must say "snapshot pending". Judgements such as "3 of the 7 facts were wrong" come from reading the facts (`hearth facts --all`), not from the report, and should say so.

## Reproducing the README's "Results by release" table

Each table cell cites its file and JSON path in the Sources list under the table. To rerun a row, check out that release's commit and run:

| Column | Command | JSON path |
| --- | --- | --- |
| Recall hit@1 / hit@5 | `python bench/recall_eval.py --committed-only` | `defaults.hit@1`, `defaults.hit@5` |
| Small talk that injected memory | same file | `defaults.false_inject_rate` |
| Recall p50 / p95, mini PC, 10k facts | `hearth bench latency --facts 10000 --out ...` on the mini PC | `scenarios.warm.total.p50`, `.p95` |
| Extraction precision / recall | `python bench/extract_eval.py --model qwen3.5-9b` | `score.pipeline.store_precision`, `.store_recall` |

The "Voice turn with memory" column comes from the owner's Home Assistant voice pipeline, not from a script in `bench/`. Those numbers are **manual measurements**: read by hand from the pipeline's debug view and recorded in `bench/results/manual-*.json`. Each file has `"manual": true`, the method, the source, the date, the model and the observed values. The README cites them with a "(manual)" label, which the check enforces in both directions. A manual file has no command, commit or raw data, so treat it as an observation, not a benchmark.

After adding a result file:

```bash
python bench/index_results.py   # refresh bench/results/README.md
python bench/check_readme.py    # every cited number still matches
```
