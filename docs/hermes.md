# Hearth as a Hermes Agent memory provider

Hearth plugs into [Hermes Agent](https://github.com/NousResearch/hermes-agent) as its **external memory provider**. Before each model call, it adds a short block of relevant memories to the turn. After each turn, it extracts durable facts in the background, so the reply never waits. It also gives the model four tools for deeper questions. Hermes's built-in `USER.md` / `MEMORY.md` memory keeps working alongside it.

Written against Hermes v0.23.1 (`agent/memory_provider.py` on `main`, checked 2026-11-16).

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
   ```json
   {
     "llm_mode": "openai_compat",
     "llm_base_url": "http://localhost:11434/v1",
     "llm_model": "qwen2.5:3b"
   }
   ```
   An API key, if your endpoint needs one, goes in Hermes's `.env` as `HEARTH_LLM_API_KEY`, never in `hearth.json`. Any other Hearth setting (see the README's Configuration section) can go in the same file.
3. Restart the Hermes gateway, then check `hermes memory status`.

Data lives in `<hermes_home>/hearth/memory.db`, and the embedding model downloads to `<hermes_home>/hearth/models` on first start (about 130 MB, once). The database is listed in `backup_paths`, so Hermes backups include it.

### Extraction: which model?

Extraction is a background JSON call to an LLM, and it never runs on the reply path.

- **`openai_compat` (works today):** any OpenAI-compatible endpoint, such as OpenAI, Ollama, LM Studio or vLLM. Without an endpoint, Hearth still logs turns and recalls everything you add with `hearth remember` or `import-hermes`. `hearth extract` processes the backlog once an endpoint is configured.
- **`hermes` (not built yet):** reuse the model you already have in Hermes, including a ChatGPT/Codex login, with no API key. Hermes doesn't give memory providers its plugin LLM handle, so this needs a decision first. See D-027 in [decisions.md](decisions.md).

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

- **`hermes memory status` doesn't list hearth:** Hearth isn't installed in Hermes's environment. Check with `<hermes-python> -m pip show hearthmem`.
- **Slow first reply after a restart:** the embedding model loads in the background at startup. `hearth doctor --data-dir <hermes_home>/hearth` shows cold and warm embed times.
- **Nothing is being extracted:** `hearth doctor` shows the extraction setup. `hearth extract --show` runs the backlog with one line per turn, so you can see what the gate skipped.
