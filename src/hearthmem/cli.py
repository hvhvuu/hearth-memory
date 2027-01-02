"""``hearth`` command line (argparse, no extra dependencies)."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sqlite3
import statistics
import sys
import time
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

from ._version import __version__
from .backups import delete_backup, list_backups
from .config import Config
from .embed import FastEmbedEmbedder, model_cache_status
from .engine import HearthEngine
from .errors import HearthError, ModelMismatchError
from .models import ENTITY_TYPES, FACT_KINDS, Fact, ForgetReport, norm_name
from .status import read_status
from .status import summarize as summarize_status
from .store.sqlite import SQLiteStore

log = logging.getLogger("hearthmem.cli")


# ---------------------------------------------------------------- helpers
def _config(args: argparse.Namespace) -> Config:
    overrides: dict[str, Any] = {}
    if getattr(args, "backend", None):
        overrides["vector_backend"] = args.backend
    return Config.load(
        Path(args.config) if args.config else None,
        data_dir=Path(args.data_dir) if args.data_dir else None,
        **overrides,
    )


def _engine(
    args: argparse.Namespace, cfg: Config | None = None, *, auto_consolidate: bool = False
) -> HearthEngine:
    cfg = cfg or _config(args)
    return HearthEngine(cfg, auto_consolidate=auto_consolidate and cfg.consolidate_auto)


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _fact_line(f: Fact) -> str:
    state = "" if f.is_current else f"  [ended {f.valid_to}]"
    since = f" (since {f.valid_from})" if f.valid_from else ""
    return f"#{f.id:<5} {f.kind:<12} {f.text}{since}{state}"


# ---------------------------------------------------------------- commands
def cmd_init(args: argparse.Namespace) -> int:
    cfg = _config(args)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    with _engine(args, cfg) as eng:
        print(f"database:    {cfg.resolved_db_path}  (vector backend: {eng.store.vector_backend})")
        if args.no_model:
            print("model:       skipped (--no-model); it downloads on first use")
            return 0
        print(f"model:       {cfg.embedding_model} -> {cfg.resolved_model_cache_dir}")
        print("             downloading/loading (~130 MB on first run)...", flush=True)
        t0 = time.perf_counter()
        warm = getattr(eng.embedder, "warmup", None)
        if callable(warm):
            warm()
        print(f"             ready in {time.perf_counter() - t0:.1f} s")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = _config(args)
    problems = 0

    def row(status: str, label: str, detail: str) -> None:
        print(f"[{status:<4}] {label:<22} {detail}")

    row("ok", "hearthmem", __version__)
    row("ok", "python", f"{platform.python_version()} ({sys.executable})")
    row("ok", "platform", f"{platform.platform()} | {platform.machine()}")

    conn = sqlite3.connect(":memory:")
    row("ok", "sqlite", sqlite3.sqlite_version)
    try:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        row("ok", "fts5", "available")
    except sqlite3.Error as exc:
        problems += 1
        row("FAIL", "fts5", f"not available: {exc}")
    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        ver = conn.execute("SELECT vec_version()").fetchone()[0]
        used = "" if cfg.vector_backend != "numpy" else " (not used: vector_backend = numpy)"
        row("ok", "sqlite-vec", f"loaded {ver}{used}")
    except Exception as exc:
        if cfg.vector_backend == "numpy":  # the default backend doesn't need it (D-026)
            row("ok", "sqlite-vec", f"not loaded ({exc}); not needed with vector_backend = numpy")
        else:
            row("warn", "sqlite-vec", f"NOT loaded ({exc}); NumPy fallback will be used")
    row("ok", "vector backend", cfg.vector_backend)
    from .adapters.hermes.plugin_llm import plugin_llm_available

    in_hermes = plugin_llm_available()
    row(
        "ok",
        "hermes plugin LLM",
        "agent.plugin_llm.PluginLlm importable (llm_mode = hermes works here)"
        if in_hermes
        else "not importable here (normal outside Hermes's Python environment)",
    )
    if cfg.llm_mode == "hermes":
        detail = "your Hermes model via PluginLlm; self-test runs at Hermes startup"
        row(
            "ok" if in_hermes else "warn",
            "extraction",
            detail
            if in_hermes
            else "llm_mode = hermes only works inside Hermes; here turns are logged, not extracted",
        )
    elif cfg.llm_base_url and cfg.llm_model:
        key = "set" if cfg.llm_api_key else "not set"
        row(
            "ok",
            "extraction",
            f"{cfg.llm_model} at {cfg.llm_base_url} (API key {key}; not contacted)",
        )
    else:
        row(
            "ok",
            "extraction",
            "off (set llm_base_url + llm_model); turns are logged, not extracted",
        )
    conn.close()

    for pkg in ("fastembed", "onnxruntime", "numpy", "mcp"):
        try:
            row("ok", pkg, metadata.version(pkg))
        except metadata.PackageNotFoundError:
            if pkg == "mcp":
                row("warn", pkg, "not installed (pip install 'hearthmem[mcp]' for `hearth mcp`)")
            else:
                problems += 1
                row("FAIL", pkg, "not installed")

    row("ok", "data dir", str(cfg.data_dir))
    db = cfg.resolved_db_path
    if db.exists():
        try:
            with SQLiteStore(
                db,
                embedding_model=cfg.embedding_model,
                embedding_dim=cfg.embedding_dim,
                vector_backend=cfg.vector_backend,
            ) as store:
                s = store.stats()
                hermes_status = read_status(store)
            row(
                "ok",
                "database",
                f"{db} | {s['facts_current']} current facts | backend {s['vector_backend']} | "
                f"{s['db_size_bytes'] / 1e6:.1f} MB | {s['episodes_pending']} turns pending",
            )
            if hermes_status is not None:
                level, text = summarize_status(hermes_status)
                row(level, "hermes status", text)
        except ModelMismatchError as exc:
            problems += 1
            row("FAIL", "database", str(exc))
            # Still show what Hermes recorded: a broken setup is when it matters most.
            with SQLiteStore(
                db,
                embedding_model=cfg.embedding_model,
                embedding_dim=cfg.embedding_dim,
                vector_backend=cfg.vector_backend,
                allow_model_mismatch=True,
            ) as store:
                hermes_status = read_status(store)
            if hermes_status is not None:
                level, text = summarize_status(hermes_status)
                row(level, "hermes status", text)
        except HearthError as exc:
            problems += 1
            row("FAIL", "database", str(exc))
    else:
        row("warn", "database", f"{db} does not exist yet (run `hearth init`)")

    cache = cfg.resolved_model_cache_dir
    cached = model_cache_status(cache, cfg.embedding_model)
    if cached is None and not args.download:
        row(
            "warn",
            "embedding model",
            f"{cfg.embedding_model} not cached in {cache} (run `hearth init`)",
        )
    else:
        try:
            emb = FastEmbedEmbedder(
                cfg.embedding_model,
                dim=cfg.embedding_dim,
                cache_dir=cache,
                threads=cfg.embed_threads,
            )
            t0 = time.perf_counter()
            emb.warmup()
            cold = (time.perf_counter() - t0) * 1000
            times = []
            for i in range(20):
                t1 = time.perf_counter()
                emb.embed_query(f"what does my brother like to do on weekends {i}")
                times.append((time.perf_counter() - t1) * 1000)
            row("ok", "embedding model", f"{cfg.embedding_model} ({cached or cache})")
            row(
                "ok",
                "embed latency",
                f"cold {cold:.0f} ms | warm p50 {statistics.median(times):.1f} ms | "
                f"max {max(times):.1f} ms | {cfg.embed_threads} ONNX threads",
            )
        except Exception as exc:
            problems += 1
            row("FAIL", "embedding model", f"failed to load/run: {exc}")

    print()
    print("all checks passed" if problems == 0 else f"{problems} problem(s) found")
    return 0 if problems == 0 else 1


def cmd_remember(args: argparse.Namespace) -> int:
    with _engine(args) as eng:
        res = eng.remember(
            args.text,
            subject=args.subject,
            kind=args.kind,
            subject_type=args.subject_type,
            valid_from=args.since,
        )
    if args.json:
        _print_json({"action": res.action, "subject": res.subject_name, **res.fact.to_dict()})
    else:
        verb = "remembered" if res.action == "added" else "already known"
        print(f"{verb}: #{res.fact.id} [{res.subject_name}] {res.fact.text}")
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    with _engine(args) as eng:
        res = eng.recall(args.query, top_k=args.k)
    if args.json:
        _print_json(
            {
                "block": res.block,
                "facts": [sf.to_dict() for sf in res.facts],
                "timings_ms": res.timings_ms,
            }
        )
        return 0
    print(res.block or "(no relevant memories)")
    if args.timings:
        print()
        print("timings (ms): " + "  ".join(f"{k}={v:.2f}" for k, v in res.timings_ms.items()))
        for sf in res.facts:
            print(f"  #{sf.fact.id:<5} score={sf.score:.4f} via {'+'.join(sf.sources)}")
    return 0


def cmd_forget(args: argparse.Namespace) -> int:
    with _engine(args) as eng:
        if args.ids:
            deleted = eng.forget(args.ids)
            for f in deleted:
                print(f"forgot #{f.id}: {f.text}")
            missing = set(args.ids) - {f.id for f in deleted}
            for i in sorted(missing):
                print(f"no fact #{i}")
            if deleted:
                _print_forget_notes(deleted.report, len(list_backups(eng.config.resolved_db_path)))
            return 0 if deleted else 1
        # A query only previews. Deleting always takes explicit ids (D-020).
        matches = eng.forget_candidates(args.query)
        if not matches:
            print("no matching facts")
            return 1
        for f in matches:
            print(f"#{f.id}: {f.text}")
        ids = " ".join(f"--id {f.id}" for f in matches)
        print(f"\nnothing deleted. To delete, pass the ids: hearth forget {ids}")
    return 0


def _print_forget_notes(report: ForgetReport, backups: int) -> None:
    """What else a forget touched, and what it couldn't. Counts and ids only, never text."""
    if report.turns_redacted:
        print(f"also redacted {report.turns_redacted} other logged turn(s) that repeated it")
    if report.thin:
        ids = ", ".join(f"#{i}" for i in report.thin)
        left = (
            f"; {report.turns_left} other turn(s) of yours share a word with it and were left alone"
            if report.turns_left
            else ""
        )
        print(f"{ids}: too few distinctive words to recognize every time you said it{left}")
    if backups:
        print(f"{backups} backup file(s) still hold the old text; see: hearth backups")


def cmd_backups(args: argparse.Namespace) -> int:
    """List the database's backup files, or delete one by its exact name (v0.3.2, D-057)."""
    db = _config(args).resolved_db_path
    if args.delete:
        gone = delete_backup(db, args.delete)
        print(f"deleted {gone.name} ({gone.size / 1e6:.1f} MB)")
        return 0
    found = list_backups(db)
    if args.json:
        _print_json(
            [{"name": b.name, "created": b.created.isoformat(), "bytes": b.size} for b in found]
        )
        return 0
    if not found:
        print(f"no backups of {db}")
        return 0
    for b in found:
        print(f"{b.name}  {b.created:%Y-%m-%d %H:%M} UTC  {b.size / 1e6:.1f} MB")
    print(
        "to delete one: hearth backups --delete NAME (it can't be used for a rollback after that)"
    )
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    with _engine(args) as eng:
        s = eng.stats()
    if args.json:
        _print_json(s)
    else:
        for k, v in s.items():
            if isinstance(v, dict):  # e.g. hermes_status, query_cache: one line per field
                for sk, sv in v.items():
                    if isinstance(sv, dict):
                        sv = ", ".join(f"{a}={b}" for a, b in sv.items() if b is not None)
                    print(f"{k + '.' + sk:<28} {sv}")
            else:
                print(f"{k:<28} {v}")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .adapters.mcp_server import run

    with _engine(args, auto_consolidate=True) as eng:
        warm = getattr(eng.embedder, "warmup", None)
        if callable(warm):
            import threading

            threading.Thread(target=warm, name="hearth-warmup", daemon=True).start()
        run(eng, http_port=args.http, host=args.host)
    return 0


def cmd_consolidate(args: argparse.Namespace) -> int:
    """Run consolidation now (the nightly job runs it inside Hermes / the MCP server)."""
    with _engine(args) as eng:
        report = eng.consolidate(dry_run=args.dry_run)
    if args.json:
        _print_json(report.to_dict())
        return 0
    head = "dry run, nothing written: would" if args.dry_run else "done:"
    print(
        f"{head} expire {report.expired} facts, merge {report.merged} near-duplicates "
        f"({report.blocked_merges} kept apart by the guards), summarize "
        f"{report.episodes_summarized} and delete {report.episodes_deleted} old episodes; "
        f"profile {'changed' if report.profile_changed else 'unchanged'} "
        f"({report.duration_ms:.0f} ms)"
    )
    for old, kept in report.merges:
        print(f"  merged #{old} into #{kept}")
    return 0


def cmd_repair(args: argparse.Namespace) -> int:
    """Fold entities that are really the user ("Ishaan", "me") into the user (v0.3.1, D-055).
    Runs on its own whenever Hearth opens the database, folding only what is clearly the user;
    this shows what it did or would do, and ``--fold ID`` folds a held entity too."""
    cfg = _config(args)
    with HearthEngine(cfg, self_repair=False) as eng:
        report = eng.repair_self_entity(dry_run=args.dry_run, fold=args.fold or ())
        names = eng.self_names()
    if args.json:
        _print_json({**report.to_dict(), "self_names": len(names)})
        return 0
    if report.learned:
        verb = "would learn" if args.dry_run else "learned"
        print(f"{verb} {len(report.learned)} name(s) for the user from their facts:")
        for name, ids in report.learned.items():
            print(f"  {name}  (from fact {', '.join(f'#{i}' for i in ids)})")
    for f in report.folds:
        print(f"  fold entity #{f['id']} {f['name']!r} ({f['type']}, {f['facts']} current facts)")
    for h in report.held:
        hint = (
            f"To fold it anyway: hearth repair --fold {h['id']}"
            if h.get("foldable")
            else f"Review its facts: hearth facts --entity {h['name']!r}"
        )
        print(
            f"  held: entity #{h['id']} {h['name']!r} ({h['type']}, {h['facts']} current facts): "
            f"{h['reason']}. {hint}"
        )
    head = "dry run, nothing written: would fold" if args.dry_run else "done: folded"
    print(
        f"{head} {len(report.entities)} entities into the user ({report.facts_moved} facts "
        f"moved, {len(report.merges)} duplicates merged, {len(report.held)} held)"
    )
    for old, kept in report.merges:
        print(f"  merged #{old} into #{kept}")
    if report.backup:
        print(f"backup: {report.backup}")
    return 0


def cmd_names(args: argparse.Namespace) -> int:
    """The names Hearth treats as the user, and where each came from (v0.3.1, D-055)."""
    cfg = _config(args)
    with HearthEngine(cfg, self_repair=False) as eng:
        if args.remove:
            if any(norm_name(n) == norm_name(args.remove) for n in cfg.owner_names):
                print(f"{args.remove!r} is in owner_names in the config; remove it there")
                return 1
            if not eng.remove_self_name(args.remove):
                print(f"{args.remove!r} is not one of the user's learned names")
                return 1
            print(
                f"removed {args.remove!r}: it no longer means the user. Facts already filed "
                "under the user stay there; the facts that taught it won't teach it again"
            )
            return 0
        rows = eng.self_name_report()
        texts = {f.id: f.text for f in eng.get_facts([i for r in rows for i in r["facts"]])}
    if args.json:
        _print_json({"names": rows})
        return 0
    if not rows:
        print("no names besides 'user' (set owner_names in the config, or tell Jarvis yours)")
        return 0
    for r in rows:
        label = {
            "config": "owner_names in the config",
            "fact": "learned from",
            "alias": "an entity folded into the user",
            "pending": "will be learned on next open, from",
        }[r["source"]]
        print(f"{r['name']}: {label}")
        for i in r["facts"]:
            print(f"    #{i} {texts.get(i, '(gone)')}")
    return 0


def _fact_row(f: Fact, subject: str) -> str:
    if f.superseded_by is not None:
        state = f"replaced by #{f.superseded_by} {(f.valid_to or '')[:10]}"
    elif f.is_expired() and f.valid_to is None:
        state = "expired (open until consolidation)"
    elif f.valid_to is not None:
        state = f"ended {f.valid_to[:10]}" + (" (expired)" if f.expires_at else "")
    else:
        state = "current"
    expires = (f.expires_at or "")[:16].replace("T", " ")
    return (
        f"#{f.id:<5} {f.kind:<12} {f.durability:<9} {expires:<16} {(f.valid_from or '')[:10]:<10} "
        f"{f.created_at[:10]:<10} {state:<24} {subject}: {f.text}"
    )


def cmd_facts(args: argparse.Namespace) -> int:
    """List facts with ids, kind, durability, expiry and dates (current only by default)."""
    with _engine(args) as eng:
        if args.entity:
            ent = eng.resolve_entity(args.entity)
            if ent is None or ent.id is None:
                print(f"no entity named {args.entity!r}", file=sys.stderr)
                return 1
            facts = eng.store.facts_about(ent.id, current_only=not args.all)
        else:
            facts = eng.store.all_facts(current_only=not args.all)
        ids = {f.subject_id for f in facts if f.subject_id is not None}
        names = {e.id: e.name for e in eng.store.get_entities(list(ids))}
    if args.json:
        _print_json([{**f.to_dict(), "subject": names.get(f.subject_id or -1)} for f in facts])
        return 0
    print(
        f"{'id':<6} {'kind':<12} {'durable?':<9} {'expires (UTC)':<16} {'since':<10} "
        f"{'noted':<10} {'state':<24} subject: text"
    )
    for f in facts:
        print(_fact_row(f, names.get(f.subject_id or -1, "?")))
    print(f"{len(facts)} {'facts' if args.all else 'current facts'}")
    return 0


def cmd_export_obsidian(args: argparse.Namespace) -> int:
    from .obsidian import MARKER, export_obsidian

    with _engine(args) as eng:
        report = export_obsidian(eng, Path(args.vault_dir))
    if args.json:
        _print_json(report.to_dict())
        return 0
    print(
        f"{report.folder}: {report.notes} notes, {report.written} written, "
        f"{report.unchanged} unchanged, {report.removed} stale notes removed"
    )
    for name in report.skipped:
        print(f"  left alone (no '{MARKER}' marker): {name}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Privacy-safe snapshot of live use: counts and timings only (D-053)."""
    from .report import field_report
    from .results import write_result

    with _engine(args) as eng:
        data = field_report(eng, args.days)
    if args.out:
        write_result(Path(args.out), "field", data, allow_dirty=args.allow_dirty)
        print(f"wrote {args.out}")
    else:
        _print_json(data)
    return 0


def cmd_import_hermes(args: argparse.Namespace) -> int:
    from .importers import find_hermes_files, read_hermes_memory

    home = Path(args.hermes_home).expanduser()
    files = find_hermes_files(home)
    if not files:
        print(f"no USER.md or MEMORY.md under {home} or {home / 'memories'}", file=sys.stderr)
        return 1
    entries = read_hermes_memory(home)
    for target, path in files.items():
        print(f"{target:<7} {path}")
    if args.dry_run:
        for e in entries:
            print(f"  [{e.target}] {e.text}")
        print(f"{len(entries)} entries (dry run, nothing written)")
        return 0
    added = existing = 0
    with _engine(args) as eng:
        for e in entries:
            res = eng.remember(e.text, confidence=1.0 if e.target == "user" else 0.9)
            if res.action == "added":
                added += 1
            else:
                existing += 1
    print(f"imported {added} new facts ({existing} already known)")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    """Run extraction now for logged turns that are still pending."""
    with _engine(args) as eng:
        if eng.extractor is None:
            print(
                "no LLM configured: set llm_base_url and llm_model (see `hearth doctor`)",
                file=sys.stderr,
            )
            return 2
        pending = [e for e in eng.store.pending_episodes(limit=args.limit) if e.role == "user"]
        done = skipped = failed = 0
        for ep in pending:
            out = eng.process_episode(int(ep.id or 0))
            done += out.status == "done"
            skipped += out.status == "skipped"
            failed += out.status == "failed"
            if args.verbose_results:
                print(
                    f"#{ep.id}: {out.status} {out.reason} +{len(out.added)} ~{len(out.updated)} -{len(out.retracted)}"
                )
    print(
        f"{len(pending)} pending: {done} extracted, {skipped} skipped by the gate, {failed} failed"
    )
    return 1 if failed else 0


def cmd_reindex(args: argparse.Namespace) -> int:
    cfg = _config(args)
    emb = FastEmbedEmbedder(
        cfg.embedding_model,
        dim=cfg.embedding_dim,
        cache_dir=cfg.resolved_model_cache_dir,
        threads=cfg.embed_threads,
    )
    store = SQLiteStore(
        cfg.resolved_db_path,
        embedding_model=emb.model_name,
        embedding_dim=emb.dim,
        vector_backend=cfg.vector_backend,
        allow_model_mismatch=True,
    )
    with HearthEngine(cfg, embedder=emb, store=store) as eng:
        t0 = time.perf_counter()
        n = eng.reindex()
    print(f"re-embedded {n} facts with {emb.model_name} in {time.perf_counter() - t0:.1f} s")
    return 0


def cmd_bench_latency(args: argparse.Namespace) -> int:
    from .bench import RandomEmbedder, run_latency, write_report

    cfg = _config(args)
    embedder: Any
    if args.embedder == "random":
        embedder = RandomEmbedder(dim=cfg.embedding_dim)
    else:
        embedder = FastEmbedEmbedder(
            cfg.embedding_model,
            dim=cfg.embedding_dim,
            cache_dir=cfg.resolved_model_cache_dir,
            threads=cfg.embed_threads,
        )
    print(f"building a synthetic DB with {args.facts} facts...", flush=True)
    report = run_latency(
        facts=args.facts,
        queries=args.queries,
        embedder=embedder,
        config=cfg,
        embed_facts=args.embed_facts,
    )
    print(f"populated in {report.populate_s:.1f} s\n")
    print(report.table())
    if args.out:
        write_report(report, Path(args.out), allow_dirty=args.allow_dirty)
        print(f"\nwrote {args.out}")
    return 0


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hearth", description="Hearth: memory that stays home.")
    p.add_argument("--version", action="version", version=f"hearth {__version__}")
    p.add_argument(
        "--data-dir",
        help="data directory (default: %%LOCALAPPDATA%%\\hearth or ~/.local/share/hearth)",
    )
    p.add_argument("--config", help="config file (default: <data-dir>/hearth.toml)")
    p.add_argument(
        "--backend", choices=["auto", "sqlite-vec", "numpy"], help="vector backend override"
    )
    p.add_argument(
        "-v", "--verbose", action="count", default=0, help="-v info, -vv debug (to stderr)"
    )
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    s = sub.add_parser("init", help="create the database and download the embedding model")
    s.add_argument("--no-model", action="store_true", help="skip the model download")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("doctor", help="check the environment and report problems")
    s.add_argument("--download", action="store_true", help="download the model if missing")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("remember", help="store one fact directly")
    s.add_argument("text")
    s.add_argument("--subject", default="user")
    s.add_argument("--subject-type", choices=ENTITY_TYPES)
    s.add_argument("--kind", default="attribute", choices=FACT_KINDS)
    s.add_argument("--since", help="when it became true (ISO date)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_remember)

    s = sub.add_parser("recall", help="show what would be injected for a query")
    s.add_argument("query")
    s.add_argument("--k", type=int, default=None, help="top-k (default from config)")
    s.add_argument("--timings", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_recall)

    s = sub.add_parser(
        "forget", help="hard-delete facts by --id; a query only previews matches and their ids"
    )
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("query", nargs="?", help="show matching facts with ids (deletes nothing)")
    g.add_argument(
        "--id", dest="ids", type=int, action="append", help="fact id to delete (repeatable)"
    )
    s.set_defaults(func=cmd_forget)

    s = sub.add_parser(
        "backups", help="list the database's backup files, which still hold forgotten text"
    )
    s.add_argument("--delete", metavar="NAME", help="delete this backup (exact name from the list)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_backups)

    s = sub.add_parser("stats", help="counts, size and backend")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("mcp", help="run the MCP server (stdio, or --http PORT)")
    s.add_argument("--http", type=int, metavar="PORT", help="serve streamable HTTP on PORT")
    s.add_argument("--host", default="127.0.0.1")
    s.set_defaults(func=cmd_mcp)

    s = sub.add_parser(
        "consolidate",
        help="expire old temporary facts, merge near-duplicates, trim old episodes",
    )
    s.add_argument("--dry-run", action="store_true", help="report what would change; write nothing")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_consolidate)

    s = sub.add_parser(
        "repair",
        help="fold duplicate entities for the user (e.g. their own name) into 'user'",
    )
    s.add_argument("--dry-run", action="store_true", help="report what would change; write nothing")
    s.add_argument(
        "--fold",
        type=int,
        action="append",
        metavar="ID",
        help="also fold this held entity (repeatable; see the dry run)",
    )
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_repair)

    s = sub.add_parser("names", help="list the names that mean the user, and where each came from")
    s.add_argument("--remove", metavar="NAME", help="stop treating a learned name as the user")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_names)

    s = sub.add_parser("facts", help="list facts with ids, kind, durability, expiry and dates")
    s.add_argument("--all", action="store_true", help="include replaced and expired facts")
    s.add_argument("--entity", metavar="NAME", help="only facts about this entity")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_facts)

    s = sub.add_parser(
        "export-obsidian",
        help="write one note per entity into <vault_dir>/Hearth/ (one-way)",
    )
    s.add_argument("vault_dir", help="the Obsidian vault folder (must exist)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_export_obsidian)

    s = sub.add_parser(
        "report", help="privacy-safe snapshot of live use (counts and timings, no text)"
    )
    s.add_argument("--out", help="write it as a result file (JSON) here")
    s.add_argument("--days", type=int, help="metrics window (default: episode_retention_days)")
    s.add_argument(
        "--allow-dirty",
        action="store_true",
        help="allow --out into a bench/results/ folder when this code isn't a clean git checkout",
    )
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("import-hermes", help="seed from Hermes USER.md / MEMORY.md")
    s.add_argument("--hermes-home", required=True, help="Hermes home (contains memories/)")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_import_hermes)

    s = sub.add_parser("extract", help="run fact extraction for logged turns that are pending")
    s.add_argument("--limit", type=int, default=200)
    s.add_argument("--show", dest="verbose_results", action="store_true", help="one line per turn")
    s.set_defaults(func=cmd_extract)

    s = sub.add_parser("reindex", help="re-embed every fact (after changing embedding_model)")
    s.set_defaults(func=cmd_reindex)

    s = sub.add_parser("bench", help="benchmarks")
    bsub = s.add_subparsers(dest="bench_command", required=True, metavar="BENCH")
    b = bsub.add_parser("latency", help="per-step recall latency on a synthetic DB")
    b.add_argument("--facts", type=int, default=10_000)
    b.add_argument("--queries", type=int, default=200)
    b.add_argument(
        "--embedder",
        choices=["fastembed", "random"],
        default="fastembed",
        help="'random' skips the model (measures storage + fusion only)",
    )
    b.add_argument(
        "--embed-facts", action="store_true", help="embed facts with the real model (slow)"
    )
    b.add_argument(
        "--backend",
        choices=["auto", "sqlite-vec", "numpy"],
        default=argparse.SUPPRESS,  # don't clobber the global --backend
        help="vector backend to benchmark",
    )
    b.add_argument("--out", help="write the JSON report here")
    b.add_argument(
        "--allow-dirty",
        action="store_true",
        help="allow writing into bench/results/ from a checkout with uncommitted changes",
    )
    b.set_defaults(func=cmd_bench_latency)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    level = logging.WARNING - 10 * min(args.verbose, 2)
    logging.basicConfig(
        level=level, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s"
    )
    try:
        return int(args.func(args))
    except HearthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # pragma: no cover
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
