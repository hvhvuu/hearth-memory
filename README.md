# Hearth

> Local-first memory engine for voice assistants. **Memory that stays home.**

**Status: alpha (v0.1).** The storage core, hybrid recall, CLI and MCP server work and are tested. LLM fact extraction and the Hermes Agent provider come in v0.2. Expect breaking changes until v1.0.

Hearth gives an assistant long-term memory about its user. Everything lives in one local SQLite file, there's no server to run, and nothing leaves the machine. It's built for voice, where every extra second hurts. Recall runs inline *before* the model call: keyword search (SQLite FTS5) and vector search (sqlite-vec, or a NumPy fallback) are fused with Reciprocal Rank Fusion into a short block of relevant facts for the prompt. Everything runs on the CPU with a small ONNX embedding model (`BAAI/bge-small-en-v1.5` via fastembed). It needs no GPU and no torch.

- **One file.** Facts, history, keyword index, vectors, entity graph and audit log live together in one SQLite DB (WAL mode).
- **Facts are versioned, not overwritten.** An update closes the old fact and links it to the new one, so you can ask for the timeline.
- **Forget means forget.** A hard delete removes the fact row, its keyword-index terms, its vector, its relations, and its text from the audit log, and the on-disk pages are zeroed.
- **Windows and Linux**, Python 3.11+.

## Quick start

```bash
pip install "hearthmem[mcp]"        # from a clone: pip install -e ".[dev,mcp]"

hearth init                          # create the DB, download the embedding model (~130 MB, once)
hearth doctor                        # check sqlite-vec, FTS5, model, embed latency

hearth remember "The user's dog is named Biscuit."
hearth remember "Sam lives in Seattle." --subject Sam --subject-type person
hearth recall "Hey Jarvis, what's my puppy called?" --timings
hearth forget --query "Biscuit"      # preview; add --yes to delete, or use --id N
hearth stats
```

Data lives in `%LOCALAPPDATA%\hearth` on Windows and `~/.local/share/hearth` on Linux. Override it with `--data-dir` or `HEARTH_DATA_DIR`.

### Seed from Hermes's built-in memory

```bash
hearth import-hermes --hermes-home <path-to-hermes-home> --dry-run   # preview
hearth import-hermes --hermes-home <path-to-hermes-home>
```

This reads `memories/USER.md` and `memories/MEMORY.md` (entries separated by `§`). Re-running it is safe because duplicates are skipped.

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

Numbers come only from `bench/` (`hearth bench latency --facts 10000`). Each run records its host in its JSON file under [`bench/results/`](bench/results/).

| Host | Vector backend | Facts | recall p50 | recall p95 |
| --- | --- | --- | --- | --- |
| Windows 11 laptop, 16 logical CPUs, Python 3.12 | NumPy | 10,000 | 10.2 ms | 11.6 ms |
| Windows 11 laptop, 16 logical CPUs, Python 3.12 | sqlite-vec 0.1.9 | 10,000 | 21.8 ms | 24.3 ms |
| Target mini PC (Ryzen V1202B, 2C/4T) | — | 10,000 | *not yet measured* | *target < 100 ms* |

These times include embedding the query with bge-small on 2 ONNX threads, which takes about 7 ms of each total on the laptop. Facts get synthetic vectors, and queries use the real model.

## Configuration

Settings load in this order, later wins: defaults, then `<data_dir>/hearth.toml`, then `HEARTH_*` environment variables. Common keys: `top_k` (5), `candidate_k` (20), `max_tokens` (400), `wake_phrases` (`["hey jarvis", "jarvis"]`), `embed_threads` (2), `vector_backend` (`auto` | `sqlite-vec` | `numpy`), `embedding_model`. After changing the model, run `hearth reindex`.

## Development

```bash
python -m venv .venv && .venv/Scripts/activate   # Linux: source .venv/bin/activate
pip install -e ".[dev,mcp]"
pytest                    # fast suite; never downloads models or calls LLMs
pytest -m slow            # real-model tests (downloads bge-small once)
ruff check . && ruff format --check . && mypy src
```

## Roadmap

- **v0.2:** Hermes Agent memory provider, async LLM fact extraction (ADD / UPDATE / DELETE / NONE), secret scrubbing, core profile.
- **v0.3:** entity graph hops in recall, nightly consolidation, local web inspector.
- **v0.4:** LongMemEval and LoCoMo benchmarks against baselines, optional Neo4j backend.

## License

MIT
