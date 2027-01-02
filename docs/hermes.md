# Hearth as a Hermes Agent memory provider

Hearth plugs into [Hermes Agent](https://github.com/NousResearch/hermes-agent) as its **external memory provider**. Before each model call, it adds a short block of relevant memories to the turn. After each turn, it extracts durable facts in the background, so the reply never waits. It also gives the model four tools for deeper questions. Hermes's built-in `USER.md` / `MEMORY.md` memory keeps working alongside it.

**Verified against:** Hermes Agent **v0.23.2**. CI installs that release, runs `hermes plugins validate` on the repository, and loads Hearth both as a plugin folder and as a pip-installed package. The source read was `agent/memory_provider.py`, `agent/memory_manager.py`, `plugins/memory/__init__.py`, `plugins/plugin_loader.py`, `agent/plugin_llm.py`, `hermes_logging.py` and the `hermes plugins` commands, plus the plugin, provider and package-management docs. If you run a different Hermes version, check `hearth doctor` and the status record below.

## What it does on each turn

| Hermes hook | Hearth |
| --- | --- |
| `system_prompt_block()` | The core profile: your instructions, preferences and attributes, at most about 300 tokens. No LLM call. |
| `prefetch(query)` | Hybrid recall, before the model call. It runs only when the query is about you (a first-person word or a known name); device commands and small talk skip it. Returns `""` when nothing is relevant. |
| `sync_turn(user, assistant)` | Logs the exchange in one short insert, then queues extraction on a background thread. Never blocks the reply. Facts come only from your words: the reply is never shown to the extractor (it may recite recalled memory), and any `<memory-context>` block in the turn is dropped before it's stored (v0.3.1, D-055). |
| `queue_prefetch(query)` | Warms the query-embedding cache in the background. |
| `on_memory_write(...)` | Mirrors Hermes's built-in memory writes as facts. Secrets are skipped. |
| `on_session_end` | Waits a bounded 5 s for queued extraction. |
| Tools | `memory_search`, `memory_about`, `memory_timeline`, `memory_forget` (ids only, after you confirm). |

Every background thread is created with Hermes's `spawn_context_thread`, so work lands in the right profile. Storage lives under the profile's `hermes_home`.

## Install

```bash
hermes plugins install hvhvuu/hearth-memory
```

- **It's a custom source.** Hermes shows a warning banner because the plugin isn't in its reviewed catalog.
- **Answer yes to installing dependencies** (or pass `--yes-deps`), and yes to "Use 'hearth' as the memory provider now?" (or pass `--enable`).
- **Pin a release:** add `--ref <full 40-character commit SHA>`. Hermes doesn't accept tags or short SHAs for this.

**What happens:** Hermes copies the repository into its plugins directory (`<hermes_home>/plugins/`) and reads Hearth's dependencies from its `pyproject.toml`: sqlite-vec, fastembed (with onnxruntime), numpy, httpx and pydantic. Its package manager then builds a fresh managed environment that includes them, and switches over only if that build succeeds; if it fails, the previous environment stays in use. Hearth's dependencies don't go into Hermes's own `uv.lock`, and **`hermes update` re-applies them** to every new environment it builds. That's the difference from a `pip install`, which the next environment rebuild drops.

**To upgrade Hearth,** run the install again, pinned to a newer commit.

*Not verified on a live install yet:* the exact name of the directory Hermes creates under `plugins/`, and whether its package manager also installs `hearthmem` itself as a package (so the `hearth` command exists in Hermes's environment) or only the dependencies. Neither affects the provider; the Windows section below shows how to run the CLI either way.

### Coming from a pip install

If you `pip install`-ed Hearth into Hermes's environment before, remove that copy first, then let Hermes rebuild cleanly:

```powershell
& "<venv>\Scripts\python.exe" -m pip uninstall -y hearthmem   # <venv>: see "Windows" below
hermes plugins install hvhvuu/hearth-memory
hermes pm doctor        # should no longer report the environment as out of sync with uv.lock
```

Your data is untouched; it lives in `<hermes_home>/hearth/`, not in the environment.

Since v0.2.2 a pip-installed copy also loads (through its `hermes_agent.memory_providers` entry point), and if both exist Hermes uses the plugin folder. Still remove the pip copy: the next environment rebuild drops it, and until then Hermes reports the environment as out of sync with `uv.lock`.

## Configure

1. **Turn it on.** If you didn't answer yes at install time, set it in Hermes's `config.yaml` (on Windows, `%LOCALAPPDATA%\hermes\config.yaml`):
   ```yaml
   memory:
     provider: hearth
   ```
   Only one external provider can be active. If you use Honcho now, this replaces it.
2. **Extraction (optional).** With no `hearth.json`, Hearth extracts with **your Hermes model** (see below). To add an OpenAI-compatible endpoint, for example as a fallback, write `<hermes_home>/hearth.json`:
   ```json
   {
     "llm_base_url": "http://localhost:11434/v1",
     "llm_model": "qwen2.5:3b"
   }
   ```
   - To use *only* that endpoint, also set `"llm_mode": "openai_compat"`.
   - An API key goes in Hermes's `.env` as `HEARTH_LLM_API_KEY`, never in `hearth.json`.
   - Any other Hearth setting (see the README's Configuration section) can go in the same file.
   - `"owner_names": ["Ishaan", "Ish"]` (optional): names you go by. Hearth also learns them from what you say about yourself ("my name is ...", "call me ..."), never from what you say about someone else. A fact about any of them is a fact about *you*, never about a separate person (v0.3.1). `hearth names` shows them.
3. **Restart the Hermes gateway,** then check `hermes memory status`.

Data lives in `<hermes_home>/hearth/memory.db`. The embedding model downloads to `<hermes_home>/hearth/models` on first start (about 130 MB, once). The database is listed in `backup_paths`, so Hermes backups include it.

### Extraction: which model?

Extraction is a background JSON call to an LLM, and it never runs on the reply path.

- **`hermes` (the default under Hermes):** extraction uses the model you already run in Hermes, including a ChatGPT/Codex login, with no API key. Hearth calls Hermes's plugin LLM facade (`agent.plugin_llm.PluginLlm`) from a background thread. It registers an auxiliary task called `hearth_extraction`, so you can send extraction to a cheaper model:
  ```yaml
  auxiliary:
    hearth_extraction:
      provider: main   # or another provider
      model: ""        # empty = your main model
  ```
  At startup Hearth runs one tiny self-test call. If it fails, Hearth uses the endpoint above when one is configured; otherwise extraction is off for that run, and turns are still logged. Either way the result is recorded; see "Is it working?" below.
- **`openai_compat`:** any OpenAI-compatible endpoint, such as OpenAI, Ollama, LM Studio or vLLM. Without an endpoint, Hearth still logs turns and recalls everything you add with `hearth remember` or `import-hermes`. `hearth extract` processes the backlog once an endpoint is configured.
- **Rate cap:** at most `max_extractions_per_hour` (default 60) extraction calls per rolling hour, so a chatty session can't burn through your plan's limits. Extra turns wait and are extracted later. Device commands and small talk never reach the LLM at all.

### Running Hermes on a local model (Qwen on llama.cpp)

When Hermes's main model is a local OpenAI-compatible server, Hearth's default extraction (`hermes` mode) uses that same model. Point Hermes at it with `hermes model` → "Custom endpoint", or in `config.yaml`:

```yaml
model:
  provider: custom
  base_url: http://<ai-box>:8080/v1
  default: qwen3.5-9b
```

- **Give llama-server two slots.** Start it with `-np 2`, and a `-c` big enough that each slot keeps Hermes's 64k minimum (`-c 131072`). Hearth's extraction is a background `json_schema` call that can arrive while the server is still speaking the reply to the next turn. Hermes's own docs warn that a single-slot llama.cpp server receiving a `json_schema` request mid-reply can answer the *reply* with that JSON; Hermes delays its own title calls for this reason. Hearth hasn't reproduced this, but a second slot rules it out and keeps extraction from queueing ahead of a reply.
- **Or keep extraction off the main slot entirely:** route the `hearth_extraction` auxiliary task elsewhere, or set `llm_base_url` / `llm_model` / `"llm_mode": "openai_compat"` in `hearth.json` to call a second server directly.
- **`--jinja`** is needed for Hermes's tool calls; Hearth's extraction doesn't need it.
- **Quality:** the extraction eval was run against Qwen3.5-9B on llama.cpp in JSON mode through the `openai_compat` path (decisions D-046): store precision 1.00 and recall 0.96 on 43 turns, a median 0.86 s of model time per turn sent (`bench/results/extract-eval-qwen3.5-9b-v2-20261214-192325.json`). With v0.3.1's 49 prompt-level turns (memory recitals, question-only turns and a bare "yes" added), precision and recall are both 1.00 (`bench/results/extract-eval-qwen3.5-9b-v2-20261215-130454.json`). Through Hermes the request is shaped differently: Hearth's prompt goes in the user message and the format is `json_schema`. Since v0.3.1 Hearth asks for temperature 0 there too; without it the server's sampling applied. In that shape v0.3.1 gets 64 of 65 end-to-end turns right in each of 3 runs, against 61 without a temperature and 65 in the evals' shape (`bench/results/extract-compare-qwen3.5-9b-hermes-20261215-204102.json`, D-055). **Known gap:** in that shape Qwen3.5-9B stores only 4 of 10 standing instructions ("never spell out web addresses", `bench/results/extract-compare-qwen3.5-9b-hermes-20270101-202641.json`, D-059). For a rule that matters, check `hearth facts` and add it with `hearth remember "..." --kind instruction`. Hearth tolerates a leading `<think>` block either way.

## Looking at and maintaining memory

```bash
hearth --data-dir <hermes_home>/hearth facts                  # current facts: id, kind, durability, expiry, dates
hearth --data-dir <hermes_home>/hearth facts --all            # plus replaced, expired and ended ones
hearth --data-dir <hermes_home>/hearth facts --entity Sam     # one person, pet, place...
hearth --data-dir <hermes_home>/hearth consolidate --dry-run  # what the nightly run would change
hearth --data-dir <hermes_home>/hearth consolidate            # run it now
hearth --data-dir <hermes_home>/hearth export-obsidian <vault_dir>
hearth --data-dir <hermes_home>/hearth report               # counts and timings of live use, no text
hearth --data-dir <hermes_home>/hearth repair --dry-run     # entities that are really you, and what would merge
hearth --data-dir <hermes_home>/hearth names                # the names that mean you, and where each came from
hearth --data-dir <hermes_home>/hearth names --remove Ish   # stop treating a learned name as you
hearth --data-dir <hermes_home>/hearth backups              # backup files, which still hold forgotten text
```

- **Nightly consolidation** runs inside Hermes, on the first activity after 03:00 local time, at most once a day. It:
  - closes temporary facts that have expired (they already stopped being recalled when they expired);
  - merges near-duplicate facts about the same subject, but never two facts that differ in a name, a number, a person ("brother" vs "sister") or a "not";
  - shortens finished conversation turns older than 30 days to a one-line summary of the facts they produced, and deletes those that produced none;
  - rebuilds the profile.

  `hearth stats` shows the last run (`consolidation.*`). Settings for `hearth.json`: `consolidate_auto` (default true), `consolidate_hour` (3), `episode_retention_days` (30), `dedupe_threshold` (0.92).
- **Obsidian:** `export-obsidian` writes one note per person, pet or place into `<vault>/Hearth/`, with current facts, links between them and a History section, plus `Index.md`.
  - It's one-way: edits made in Obsidian are overwritten. It only ever rewrites or removes notes that carry `hearth: managed` in their front-matter; your own notes are never touched.
  - Set `"obsidian_vault": "<vault_dir>"` in `hearth.json` to re-export after every nightly run and after every `forget`, so forgotten facts leave the vault too.
- **`hearth report`** summarizes the last 30 days (`--days N`): how many turns were logged, gated and extracted; facts by kind; the prefetch gate's skip rate; facts injected per turn; recall and extraction latency p50/p95; and extraction failures. It holds counts and timings only, never fact text, names or paths. `--out FILE` writes it as a result file. The timings come from a local table in `memory.db` that is pruned with old turns; nothing is sent anywhere. Read it from the machine running Hermes while Hermes runs: the database is in WAL mode, so reading alongside it is safe.
- **Graph recall:** "where does my sister live" can now find a fact stored about your sister (Priya) through the relationship fact that links you to her. Turn it off with `"graph_hop": false`.

## What forget covers

`hearth forget --id N` and the `memory_forget` tool permanently delete the fact and its text from Hearth's database:

- the fact, its search terms, its vector and its links, and its text in the audit log;
- a person, pet or place that Hearth knew only from that fact;
- the conversation turn the fact came from, and the reply to it;
- since v0.3.2, **other logged turns that repeat the fact**: a reply that recited it, you saying it again, and the one-line summary of an old turn. A turn still waiting for extraction is taken out of the queue, so it can't bring the fact back.

Redacted turns read `[forgotten]`. The command prints how many other turns it redacted, never their text.

**How turns are matched.** By rules on the words, with no model call:

- Your own turns are redacted when they make the same statement ("I'm from Lisbon" for "The user is from Lisbon."), or contain every distinctive word of the fact: names, numbers and content words.
- Replies and summaries are redacted more readily: every name in the fact is enough.
- A fact with fewer than two distinctive words ("The user is from Lisbon.") is too short to go by words alone. Forget then redacts only the same statement in your turns, says so, and counts your other turns that share the word.

**What it doesn't cover:**

- **Loose paraphrases.** "I grew up by the Tagus" isn't recognized as being from Lisbon.
- **Older versions of a fact.** Each version replaced by an update or a merge is its own fact. List them with `hearth facts --all` and forget them by id too.
- **Facts forgotten before v0.3.2.** Replies that recited them stay until the nightly run removes old turns (`episode_retention_days`, 30 by default).
- **Backup files** (`memory.db.bak-...`). They are the way back from an upgrade or a repair, so nothing deletes them for you. Forget says how many there are. `hearth backups` lists them, and `hearth backups --delete NAME` deletes one by its exact name.
- **Anything outside Hearth's database:** Hermes's own chat history, `USER.md` / `MEMORY.md`, its logs, and the backups Hermes makes of Hearth's database. An Obsidian vault set in `obsidian_vault` is re-exported after a forget.

## Running the `hearth` command against Hermes's data

The `hearth` CLI's global options, **`--data-dir`, `--config` and `--backend`, go before the subcommand**:

```bash
hearth --data-dir <hermes_home>/hearth doctor          # correct
hearth doctor --data-dir <hermes_home>/hearth          # wrong: "unrecognized arguments"
```

Seed from your existing built-in memory:

```bash
hearth --data-dir <hermes_home>/hearth import-hermes --hermes-home <hermes_home> --dry-run
hearth --data-dir <hermes_home>/hearth import-hermes --hermes-home <hermes_home>
```

On Windows, if `hearth` isn't on your PATH, see "Running the CLI" below.

## Is it working?

Hearth records its status in its own database, so you can check it without Hermes's logs:

```bash
hearth --data-dir <hermes_home>/hearth doctor   # one summary line: "hermes status | ..."
hearth --data-dir <hermes_home>/hearth stats    # every field: hermes_status.pid, .provider, .llm, .self_test, ...
```

The record is rewritten each time Hermes starts the provider. It holds:
- the start time and process id
- the provider instance number, and how many engines are open
- which LLM extraction uses
- the self-test result: `passed`, `failed` with the error and the fallback chosen, `pending`, or `not run`

`pending` that never turns into a result means Hermes exited before the self-test finished.

The same two lines also go to Hermes's logs through the `hermes_plugins.hearth` logger. Hermes's `gateway.log` only admits a few logger names, so this one was chosen to reach it:
- `hearth ready: pid=... provider=#N ...`
- `extraction self-test passed via hermes plugin LLM (...)`, or `... self-test failed ...`

| Log file | What it gets |
| --- | --- |
| `agent.log` | Both lines, at INFO and above. |
| `gateway.log` | Both lines, when Hermes runs as the gateway. |
| `errors.log` | Only failures, at WARNING and above. |

If `logging.level` in `config.yaml` is above INFO, only the failures appear.

After a few voice turns, `hearth --data-dir <hermes_home>/hearth extract --show` lists turns still pending, and `stats` shows `facts_current` growing.

## Upgrading to v0.3.2

v0.3.2 doesn't change the database schema, and it makes no backup of its own. Update the plugin first, then the `hearth` command.

1. **The plugin.** Stop the gateway, install pinned to the release's commit, then start the gateway:
   ```bash
   hermes plugins install hvhvuu/hearth-memory --force --ref <v0.3.2 full commit SHA> --yes-deps
   ```
2. **The command line,** in the separate environment you run `hearth` from:
   ```bash
   pip install --upgrade "hearthmem==0.3.2"
   ```
3. **Check:** `hearth --version`, `hearth --data-dir <hermes_home>/hearth doctor`, and `hearth --data-dir <hermes_home>/hearth repair --dry-run`. A device that holds only its own facts, or an empty entry with your name, is no longer listed as held.
4. `hearth --data-dir <hermes_home>/hearth backups` lists the backups made by earlier upgrades. Delete the ones you no longer need for a rollback.

**Rollback to v0.3.1:** reinstall it, the plugin with `--ref 30f59895244ae7d17f28091ffc2d6491afc784e9` and the command line with `pip install "hearthmem==0.3.1"`. It opens the same database, so there is nothing to restore. Turns that v0.3.2 redacted stay redacted.

## Upgrading to v0.3.1

v0.3.1 fixes the v0.3.0 bug where asking "tell me something about myself" stored Jarvis's answer as new facts about a separate "<your name>" entity (D-055). There's no schema change, so v0.3.0 can still open the database.

1. **Tell Hearth your name.** Stop the gateway and write your name to `<hermes_home>/hearth/hearth.toml`:
   ```toml
   owner_names = ["Ishaan"]
   ```
   Hearth can also learn it from your facts ("The user's name is ..."), but a configured name doesn't depend on that. If `<hermes_home>/hearth.json` exists, Hermes reads that file instead and ignores `hearth.toml`. In that case add `"owner_names": ["Ishaan"]` to `hearth.json`, and give the commands below `--config <hermes_home>/hearth.json`.
2. **See it first.** From a separate environment (for example a throwaway venv with `pip install "git+https://github.com/hvhvuu/hearth-memory@<v0.3.1 full commit SHA>"`), run `hearth --data-dir <hermes_home>/hearth repair --dry-run`. It writes nothing and lists:
   - the names it would learn for you, and the fact each comes from;
   - under folds, each entity it would fold into you, with its number of facts. **Expect the entity named after you** (the live case: `fold entity #N 'Ishaan' (person, 5 current facts)`);
   - under held, each entity it would leave alone, and why: a pet that shares your nickname, a person with other facts, or any entity holding facts worded about you whose name isn't yours.

   If the entity named after you isn't under folds, stop here: check `owner_names` and the config file.
3. **Install** the plugin pinned to the same commit, then start the gateway (the same command as in "Upgrading to v0.3" below, with the v0.3.1 SHA).
4. On its first start Hearth repairs the damage once. It folds the entities the dry run listed under folds. It backs the database up as `memory.db.bak-repair-<UTC time>`, then in one transaction:
   - moves their facts and links onto you;
   - merges the facts that only repeat one already stored about you, keeping the original;
   - deletes the duplicate entity.

   When there's nothing to repair, it writes nothing and makes no backup. `agent.log` shows `hearth: folded N entities into the user ...`. A held entity gets one warning in `agent.log` (again only if the held set changes). Fold a held person with `hearth repair --fold <id>` if it really is you; a pet, place or thing is never folded.
5. Run `hearth --data-dir <hermes_home>/hearth facts`: every fact about you should now be under `user`.

**Rollback to v0.3.0:** reinstall the v0.3.0 commit. The repaired database works there as it is. To also undo the repair, stop the gateway, move `memory.db`, `-wal` and `-shm` aside and copy `memory.db.bak-repair-<UTC time>` to `memory.db`, as in step 4 of Rollback below.

## Upgrading to v0.3

v0.3 changes the database schema (v1 → v2). On the first start of the new version, before changing anything, Hearth copies the database next to itself as `memory.db.bak-v1-<UTC time>`, for example `memory.db.bak-v1-20261215T090000Z`. Then it upgrades in place. The upgrade is idempotent, and if it fails it's rolled back and nothing changes.

1. Install the release pinned to its commit, then restart the gateway:
   ```bash
   hermes plugins install hvhvuu/hearth-memory --force --ref <v0.3.0 full commit SHA> --yes-deps
   ```
2. Check: `hearth --data-dir <hermes_home>/hearth doctor` and `stats`. `agent.log` should show `hearth: upgraded <path>\memory.db from schema v1 to v2; the old file is backed up at ...`.
3. Keep the backup file until you're happy. It's the only way back to v0.2.2, which can't open a v2 database.

**If Hearth can't open its database** (a failed upgrade, a broken `hearth.json`), it doesn't stop Hermes. It logs one WARNING on `hermes_plugins.hearth` (in `errors.log`): "Hearth is OFF for this process and Hermes uses its built-in memory". Every Hearth hook then does nothing, and the memory tools answer "unavailable" until the gateway is restarted. There's no crash loop and no retry storm.

## Rollback

To go back to v0.2.2:

1. **Stop the gateway.**
2. **Optional: keep a list of what v0.3 learned.** Restoring the backup loses every fact stored since the upgrade. While v0.3 is still installed, run `hearth --data-dir <hermes_home>/hearth facts --all --json > facts-v0.3.json`.
3. **Put the code back,** pinned to the v0.2.2 commit. `hermes plugins update` refuses to move a pinned install, and `install --force --ref` is the way to move it:
   ```bash
   hermes plugins install hvhvuu/hearth-memory --force --ref d4a9ddd2ce4a9cded0a836981e862ccf3460d064 --yes-deps
   ```
4. **Restore the database** in `<hermes_home>/hearth/`. Move the v2 files aside, including the `-wal` and `-shm` files, which belong to the v2 database and would corrupt the restored one, then copy the backup in. On Windows:
   ```powershell
   cd "$env:LOCALAPPDATA\hermes\hearth"
   mkdir v0.3-db
   Move-Item memory.db, memory.db-wal, memory.db-shm v0.3-db -ErrorAction SilentlyContinue
   Copy-Item memory.db.bak-v1-<UTC time> memory.db
   ```
5. **Start the gateway** and check `hermes memory status` and `hearth doctor`.

To turn Hearth off without any of that, set `memory.provider` back to its previous value (or remove it) and restart the gateway. Hermes uses its built-in memory, and Hearth's data stays on disk.

## Switching over from Honcho

1. Install as above and set `memory.provider: hearth`. Hermes allows only one external provider, so this is a switch, not a side-by-side run. Keep Honcho's data in case you switch back.
2. Seed with `import-hermes`.
3. Restart the gateway and run `hermes memory status`.
4. Talk to it for a few days. `hearth --data-dir <hermes_home>/hearth recall "<something you said>" --timings` shows what would be injected and how long it took.

To switch back, set `memory.provider` to its previous value. Hearth's data stays on disk.

## Windows

Paths below assume the default Hermes home, `%LOCALAPPDATA%\hermes`.

| What | Where |
| --- | --- |
| Config | `%LOCALAPPDATA%\hermes\config.yaml` |
| Logs | `%LOCALAPPDATA%\hermes\logs\agent.log`, `gateway.log`, `errors.log` |
| Hearth's data | `%LOCALAPPDATA%\hermes\hearth\` |
| Hermes's Python | `...\installs\<id>\environments\<id>\venv` (managed: rebuilt by updates) |

### Finding the live environment from the gateway process

The environment directory changes with every Hermes update, so read it from the running gateway instead of guessing:

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -match 'hermes' -and $_.Name -match '^(python|pythonw|hermes)\.exe$' } |
  Select-Object ProcessId, Name, ExecutablePath, CommandLine | Format-List
```

The `ExecutablePath` of the gateway's `python.exe` is `<venv>\Scripts\python.exe`; `<venv>` is two folders up. If only `hermes.exe` shows up, its child `python.exe` process (same `CommandLine`) is the one you want.

### pip in that environment: `ensurepip`

Hermes builds its environments with uv, so they have no `pip`. Before any `python -m pip ...` in `<venv>` (for example, to uninstall an old Hearth copy), bootstrap it:

```powershell
& "<venv>\Scripts\python.exe" -m ensurepip --upgrade
```

### Don't run `hermes update` or `hermes pm install` while Hearth is pip-installed

Both rebuild Hermes's environment from its lockfile. A Hearth copy that was `pip install`-ed into the old environment isn't carried over, so Hearth silently disappears until you reinstall it. Hermes also reports the environment as out of sync with `uv.lock` while it's there. Use `hermes plugins install hvhvuu/hearth-memory` instead; its dependencies are declared, so updates keep them. If you `pip install -e` for development anyway, reinstall after every Hermes update.

### Running the CLI

If `hearth` isn't on your PATH, run it with Hermes's Python. Whether that works directly depends on whether Hermes installed `hearthmem` as a package; pointing `PYTHONPATH` at the plugin's `src` works either way:

```powershell
$env:PYTHONPATH = "$env:LOCALAPPDATA\hermes\plugins\hearth\src"   # the plugin folder Hermes created
& "<venv>\Scripts\python.exe" -m hearthmem.cli --data-dir "$env:LOCALAPPDATA\hermes\hearth" doctor
```

## Troubleshooting

- **"Hearth is OFF for this process" in `errors.log`:** Hearth couldn't open its database or read `hearth.json`, so Hermes is running on its built-in memory. The warning names the file and the error. Fix it (or roll back, above) and restart the gateway.
- **"Memory provider 'hearth' loaded but no provider instance found":** Hearth v0.2.1 and earlier couldn't be loaded by Hermes's memory loader (D-042). Install v0.2.2 or later. To see why any provider fails to load, run Hermes with `logging.level: DEBUG`; the `plugins.memory` logger prints the import error.
- **`hermes memory status` doesn't list hearth:** the plugin isn't installed or enabled. Check with `hermes plugins list`, then rerun `hermes plugins install hvhvuu/hearth-memory --enable`.
- **Check the plugin's folder name:** Hermes finds directory providers by **folder name**, and `memory.provider` has to match it. After installing, run `Get-ChildItem "$env:LOCALAPPDATA\hermes\plugins"` (or `ls <hermes_home>/plugins`). If the folder is `hearth`, `memory.provider: hearth` is right. If it's `hearth-memory`, that's the provider name Hermes will look up; please report it, because the docs here assume `hearth`. Your memories carry over either way: the data always lives in `<hermes_home>/hearth/memory.db`, whatever the plugin folder is called.
- **The status record shows `self-test FAILED`:** the error is in the record and in `errors.log`. A trust or permission error means Hermes's plugin policy refused the call; see `plugins.entries.hearth.llm` in Hermes's plugin docs. "No credentials" means your Hermes model isn't usable from background tasks; configure an endpoint in `hearth.json` as the fallback.
- **`provider=#N` keeps climbing within one `pid`:** Hermes is re-creating the provider often. That's fine, since instances share one engine and one model per process, but it's worth knowing.
- **Slow first reply after a restart:** the embedding model loads in the background at startup. `hearth --data-dir <hermes_home>/hearth doctor` shows cold and warm embed times.
- **Nothing is being extracted:** `hearth --data-dir <hermes_home>/hearth doctor` shows the extraction setup and the self-test result. `hearth --data-dir <hermes_home>/hearth extract --show` runs the backlog with one line per turn, so you can see what the gate skipped.
