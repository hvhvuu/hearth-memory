# Changelog

One entry per release. Numbers come from committed files under [`bench/results/`](bench/results/) (see [docs/benchmarks.md](docs/benchmarks.md)); design decisions are in [docs/decisions.md](docs/decisions.md).

## v0.3.2 (2027-01-01)

Forget now reaches every copy of the text in the database, `hearth repair` stops reporting harmless entries, and the README's links work on PyPI. No schema change, so v0.3.1 can still open the database.

**Forget**
- Forget also redacts other logged turns that repeat the fact: replies that recited it, turns where you said it again, and summaries of old turns. Before, only the turn the fact came from and the reply to it were redacted (D-056).
- Turns are matched by rules on the words, with no model call: strictly for your own turns, more readily for replies. A fact with too few distinctive words is reported instead of guessed at.
- A restatement still waiting for extraction can't bring the fact back, even if the model is already reading it.
- A person, pet or place known only from the forgotten facts is deleted too, and the old profile text no longer stays on disk until the next write.
- The command and the `memory_forget` tool say how many other turns were redacted, never their text.

**Backups**
- `hearth forget` says how many backup files still hold the old text. It never deletes them: they are the way back from an upgrade.
- New: `hearth backups` lists them, and `hearth backups --delete NAME` deletes one by its exact name (D-057).

**Repair**
- A possession filed under itself ("The user's soundbar ..." under `soundbar`) and an empty entry left over under your name are no longer reported as held (D-058).

**Extraction**
- The prompt is unchanged. Nine new eval turns show that Qwen3.5-9B, asked the way Hermes asks, misses many standing instructions ("never spell out web addresses"): it stores 4 of 10 (`bench/results/extract-compare-qwen3.5-9b-hermes-20270101-202641.json`). Three prompt changes were measured and none was good enough to keep (D-059).
- `bench/extract_compare.py` takes `--base-url`.

**Packaging**
- README links are absolute, so they work on the PyPI page. A test fails on any new relative link, and on a link to a file that doesn't exist.
- Badges, a `Changelog` link on PyPI, and a quick start that begins with `pip install hearthmem`.
- macOS is supported and has its own CI job (Python 3.12).

**Python API:** `MemoryStore.forget` returns a `ForgetReport` instead of a count. `HearthEngine.forget` still returns the deleted facts, with the counts in `.report`.

## v0.3.1 (2026-12-22)

Fixes a v0.3.0 bug seen on the first night live: asking "can you tell me something about myself" twice stored Jarvis's answer, recited from memory, as four new facts. They were filed under a new "Ishaan" entity, duplicated facts about the user, and nightly dedupe refused to merge them (D-055). No schema change, so v0.3.0 can still open the database.

**Facts come only from the user's words**
- The extractor no longer sees the assistant's reply to the turn, which is where recalled memory gets recited. For context it gets the assistant's message *before* the turn, which may be the question the user is answering.
- A recalled-memory block a host pasted into a turn (Hermes's `<memory-context>` fence, or Hearth's own recall and profile blocks) is removed before the turn is stored or extracted.
- A candidate fact whose names or numbers appear only in the assistant's message is dropped. On purpose, that includes a bare "yes" to "Want me to remember that your dentist is Dr. Lee?": it stores nothing.

**Gate**
- A turn that only asks and asserts nothing ("tell me about myself", "what do you know about me", "where am I from?") is skipped with no model call. "where am I from? I moved to Portland" is still extracted.

**Known facts**
- Before an ADD, each candidate is checked against current facts, whatever their subject, and against the facts recalled for that turn. A restatement becomes NONE without a model call.
- Recalled facts close to a candidate go to the decision step, so a real change becomes an UPDATE.

**The user is one entity**
- "user", "the user", "me", the new `owner_names` setting, and names learned from facts all resolve to the user. A fact that starts with one of those names is stored as "The user ...".
- A name is learned only from a fact that starts with the user and states their name ("The user's name is Ishaan", "The user goes by Ish", "The user wants to be called Ish"). "The user's sister wants people to call her Priya" teaches nothing. "The user's name is Ishaan." filed under an entity named Ishaan, as v0.3.0 stored it, teaches it too.
- `hearth names` lists the user's names and where each came from. `hearth names --remove X` drops a learned one. Forgetting the only fact that taught a name drops it too.
- A fact worded "The user ..." is filed under the user, whatever subject the model gave it.
- Dedupe ignores a subject's own names and aliases when it looks for differing names.
- On open, entities that are clearly the user are folded into it, once and in one transaction, after a backup to `memory.db.bak-repair-<timestamp>`. "Clearly" means a person entity whose every fact is worded about the user or repeats one. Their facts that only repeat a fact about the user are merged into it.
- Any other entity that shares a name with the user (a pet, or a person with other facts), or that holds facts worded about the user, is left alone, with a warning in the log when that list changes. `hearth repair --dry-run` lists the names it would learn, the entities it would fold and the ones it holds; `hearth repair --fold ID` folds a held person.
- Set `owner_names` before upgrading (see [docs/hermes.md](docs/hermes.md)).

**Extraction through Hermes**
- Hearth now asks Hermes's plugin LLM for temperature 0, as its own OpenAI-compatible client always did. Before, the server's sampling settings applied. In Hermes's request shape on Qwen3.5-9B that took v0.3.1 from 61 to 64 of 65 turns right in each of 3 runs (`bench/results/extract-compare-qwen3.5-9b-hermes-20261215-204102.json`).

**Evals**
- `tests/data/extract_eval.jsonl` grows from 43 to 65 turns: memory recited back (as Jarvis actually says it), question-only turns, restatements of known facts, real updates, a bare "yes".
- `bench/extract_compare.py` runs every turn through the whole write path of several releases, on a real model. `--request-shape hermes` sends each request the way Hermes's plugin LLM does, which is how Qwen3.5-9B made the live mistake. In that shape, on the 15 recital and question turns, v0.3.0 stored recited memory in every one of 10 runs and v0.3.1 in none (`bench/results/extract-compare-qwen3.5-9b-hermes-20261215-130208.json`).

## v0.3.0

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
