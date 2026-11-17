# Hearth as a Hermes Agent memory provider

Hearth plugs into [Hermes Agent](https://github.com/NousResearch/hermes-agent) as its **external memory provider**. Before each model call, it adds a short block of relevant memories to the turn. After each turn, it extracts durable facts in the background, so the reply never waits. It also gives the model four tools for deeper questions. Hermes's built-in `USER.md` / `MEMORY.md` memory keeps working alongside it.

**Verified against:** Hermes Agent **v0.23.1** (latest stable). The source read was `main` on 2026-11-16: `agent/memory_provider.py`, `agent/memory_manager.py`, `plugins/memory/__init__.py`, `plugins/plugin_loader.py`, `agent/plugin_llm.py` and `hermes_logging.py`, plus the plugin and package-management docs. If you run a different Hermes version, check `hearth doctor` and the status record below.

## What it does on each turn

| Hermes hook | Hearth |
| --- | --- |
| `system_prompt_block()` | The core profile: your instructions, preferences and attributes, at most about 300 tokens. No LLM call. |
| `prefetch(query)` | Hybrid recall, before the model call. It runs only when the query is about you (a first-person word or a known name); device commands and small talk skip it. Returns `""` when nothing is relevant. |
| `sync_turn(user, assistant)` | Logs the exchange in one short insert, then queues extraction on a background thread. Never blocks the reply. |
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

- **"Memory provider 'hearth' loaded but no provider instance found":** Hearth v0.2.1 and earlier couldn't be loaded by Hermes's memory loader (D-042). Install v0.2.2 or later. To see why any provider fails to load, run Hermes with `logging.level: DEBUG`; the `plugins.memory` logger prints the import error.
- **`hermes memory status` doesn't list hearth:** the plugin isn't installed or enabled. Check with `hermes plugins list`, then rerun `hermes plugins install hvhvuu/hearth-memory --enable`.
- **Check the plugin's folder name:** Hermes finds directory providers by **folder name**, and `memory.provider` has to match it. After installing, run `Get-ChildItem "$env:LOCALAPPDATA\hermes\plugins"` (or `ls <hermes_home>/plugins`). If the folder is `hearth`, `memory.provider: hearth` is right. If it's `hearth-memory`, that's the provider name Hermes will look up; please report it, because the docs here assume `hearth`. Your memories carry over either way: the data always lives in `<hermes_home>/hearth/memory.db`, whatever the plugin folder is called.
- **The status record shows `self-test FAILED`:** the error is in the record and in `errors.log`. A trust or permission error means Hermes's plugin policy refused the call; see `plugins.entries.hearth.llm` in Hermes's plugin docs. "No credentials" means your Hermes model isn't usable from background tasks; configure an endpoint in `hearth.json` as the fallback.
- **`provider=#N` keeps climbing within one `pid`:** Hermes is re-creating the provider often. That's fine, since instances share one engine and one model per process, but it's worth knowing.
- **Slow first reply after a restart:** the embedding model loads in the background at startup. `hearth --data-dir <hermes_home>/hearth doctor` shows cold and warm embed times.
- **Nothing is being extracted:** `hearth --data-dir <hermes_home>/hearth doctor` shows the extraction setup and the self-test result. `hearth --data-dir <hermes_home>/hearth extract --show` runs the backlog with one line per turn, so you can see what the gate skipped.
