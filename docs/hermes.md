# Hearth as a Hermes Agent memory provider

Hearth plugs into [Hermes Agent](https://github.com/NousResearch/hermes-agent) as its **external memory provider**. Before each model call, it adds a short block of relevant memories to the turn. After each turn, it extracts durable facts in the background, so the reply never waits. It also gives the model four tools for deeper questions. Hermes's built-in `USER.md` / `MEMORY.md` memory keeps working alongside it.

**Verified against:** Hermes Agent **v0.23.1** (latest stable). The source read was `main` on 2026-11-16: `agent/memory_provider.py`, `agent/memory_manager.py`, `plugins/memory/__init__.py` and `agent/plugin_llm.py`. If you run a different Hermes version, check `hearth doctor` and the startup log lines below.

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

Install into **the same Python environment Hermes runs in**:

```bash
# find Hermes's interpreter, then:
<hermes-python> -m pip install "hearthmem"
```

Hermes discovers the provider through the `hermes_agent.memory_providers` entry point. No files need copying.

## Configure

1. Enable it in Hermes's `config.yaml` (on Windows, `%LOCALAPPDATA%\hermes\config.yaml`):
   ```yaml
   memory:
     provider: hearth
   ```
   Only one external provider can be active. If you use Honcho now, this replaces it.
2. Optional: run `hermes memory setup` to set the extraction fields, or write `<hermes_home>/hearth.json` yourself:
   With no `hearth.json` at all, Hearth extracts with **your Hermes model** (see below). To use or add an OpenAI-compatible endpoint, for example as a fallback:
   ```json
   {
     "llm_base_url": "http://localhost:11434/v1",
     "llm_model": "qwen2.5:3b"
   }
   ```
   To use *only* that endpoint, also set `"llm_mode": "openai_compat"`.
   An API key, if your endpoint needs one, goes in Hermes's `.env` as `HEARTH_LLM_API_KEY`, never in `hearth.json`. Any other Hearth setting (see the README's Configuration section) can go in the same file.
3. Restart the Hermes gateway, then check `hermes memory status`.

Data lives in `<hermes_home>/hearth/memory.db`, and the embedding model downloads to `<hermes_home>/hearth/models` on first start (about 130 MB, once). The database is listed in `backup_paths`, so Hermes backups include it.

### Extraction: which model?

Extraction is a background JSON call to an LLM, and it never runs on the reply path.

- **`hermes` (the default under Hermes):** extraction uses the model you already run in Hermes, including a ChatGPT/Codex login, with no API key. Hearth calls Hermes's plugin LLM facade (`agent.plugin_llm.PluginLlm`) from a background thread. It registers an auxiliary task called `hearth_extraction`, so you can send extraction to a cheaper model:
  ```yaml
  auxiliary:
    hearth_extraction:
      provider: main   # or another provider
      model: ""       # empty = your main model
  ```
  At startup Hearth runs one tiny self-test call and logs the result once. Look for `extraction self-test passed via hermes plugin LLM` in the Hermes log. If the test fails, Hearth uses the endpoint below when one is configured; otherwise extraction is off for that run (turns are still logged) and the log says why.
- **`openai_compat`:** any OpenAI-compatible endpoint, such as OpenAI, Ollama, LM Studio or vLLM. Without an endpoint, Hearth still logs turns and recalls everything you add with `hearth remember` or `import-hermes`. `hearth extract` processes the backlog once an endpoint is configured.
- **Rate cap:** at most `max_extractions_per_hour` (default 60) extraction calls per rolling hour, so a chatty session can't burn through your plan's limits. Extra turns wait and are extracted later. Device commands and small talk never reach the LLM at all.

### Seed from your existing memory

```bash
hearth --data-dir <hermes_home>/hearth import-hermes --hermes-home <hermes_home> --dry-run
hearth --data-dir <hermes_home>/hearth import-hermes --hermes-home <hermes_home>
```

## Switching over from Honcho

1. Install as above and set `memory.provider: hearth`.
2. Seed with `import-hermes`.
3. Restart the gateway and run `hermes memory status`.
4. Talk to it for a few days. `hearth --data-dir <hermes_home>/hearth recall "<something you said>" --timings` shows what would be injected and how long it took.

To switch back, set `memory.provider` to its previous value. Hearth's data stays on disk.

## Troubleshooting

- **Check what Hermes did at startup:** search the Hermes log for `hearth ready`. Each line shows the process id, a provider instance number and how many engines are open. If `provider=#N` keeps climbing within one `pid`, Hermes is re-creating the provider often. That's fine, because instances share one engine and one model per process, but it's worth knowing.
- **`extraction self-test failed`:** the log line includes the reason. A trust or permission error means Hermes's plugin policy refused the call; see `plugins.entries.hearth.llm` in Hermes's plugin docs. "No credentials" means your Hermes model isn't usable from background tasks; configure an endpoint in `hearth.json` as the fallback.

- **`hermes memory status` doesn't list hearth:** Hearth isn't installed in Hermes's environment. Check with `<hermes-python> -m pip show hearthmem`.
- **Slow first reply after a restart:** the embedding model loads in the background at startup. `hearth doctor --data-dir <hermes_home>/hearth` shows cold and warm embed times.
- **Nothing is being extracted:** `hearth doctor` shows the extraction setup. `hearth extract --show` runs the backlog with one line per turn, so you can see what the gate skipped.
