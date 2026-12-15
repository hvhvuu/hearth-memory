"""Result files for benchmarks and evals: one schema, with what's needed to reproduce a number.

Every script under ``bench/`` (and ``hearth bench latency``) writes its JSON through
:func:`write_result`, which wraps the script's own payload in an envelope:

- ``schema_version``, ``run_id``, ``kind`` and the exact ``command`` line;
- ``git_sha`` / ``git_dirty`` of the checkout the code ran from (``None`` outside a git checkout);
- ``env``: host, Python, SQLite, Hearth version;
- whatever the script adds: the effective ``config``, the ``dataset`` with its content hash,
  aggregates, and raw per-item results.

Writing into ``bench/results/`` from a checkout with uncommitted changes to tracked files is
refused unless ``allow_dirty`` is passed, and that choice is recorded in the file. Untracked
files (a new result file, say) don't count as dirty.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import shlex
import sqlite3
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._version import __version__
from .config import Config
from .errors import HearthError

RESULT_SCHEMA_VERSION = 2
RESULTS_DIR_PARTS = ("bench", "results")
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")


def git_state(start: Path | None = None) -> tuple[str | None, bool | None]:
    """(HEAD sha, dirty?) of the git checkout containing ``start`` (default: this package)."""
    where = Path(start or Path(__file__).resolve().parent)
    if where.is_file():
        where = where.parent
    try:
        sha = subprocess.run(
            ["git", "-C", str(where), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(where), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    return sha or None, bool(status.strip())


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset_info(path: Path, root: Path | None = None) -> dict[str, Any]:
    """Name (repo-relative when possible), content hash and line count of a dataset file."""
    path = Path(path)
    try:
        name = path.resolve().relative_to(Path(root).resolve()).as_posix() if root else path.name
    except ValueError:
        name = path.name
    data = path.read_bytes()
    return {
        "name": name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "lines": data.count(b"\n"),
    }


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#: Config fields that hold local paths or private hosts: recorded only as set / not set.
_PRIVATE_FIELDS = ("data_dir", "db_path", "model_cache_dir", "obsidian_vault", "llm_base_url")


def public_config(config: Config) -> dict[str, Any]:
    """The effective config for a result file, minus paths, hosts and keys."""
    out = config.to_dict(redact=True)
    for key in _PRIVATE_FIELDS:
        if key in out:
            out[key] = "<set>" if out[key] else None
    if out.get("llm_api_key"):
        out["llm_api_key"] = "<set>"
    return out


def env_info() -> dict[str, Any]:
    return {
        "hearth": __version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
    }


def command_line(argv: Sequence[str] | None = None) -> str:
    """The command as typed: the program as ``hearth`` or ``python <script>``, the home folder
    shown as ``~`` and any URL as ``<url>``, so no user name or private host ends up in a
    committed file."""
    args = [str(a) for a in (sys.argv if argv is None else argv)]
    if not args:
        return ""
    first = Path(args[0])
    if first.stem == "hearth" or (first.stem in ("cli", "__main__") and "hearthmem" in first.parts):
        args[0] = "hearth"
    elif first.suffix == ".py":
        rel = first.name
        with contextlib.suppress(ValueError, OSError):
            rel = first.resolve().relative_to(Path.cwd().resolve()).as_posix()
        args[0] = rel
        args.insert(0, "python")
    else:
        args[0] = first.name
    home = str(Path.home())
    return shlex.join(_URL.sub("<url>", a.replace(home, "~")) for a in args)


def in_results_dir(path: Path) -> bool:
    parts = [p.lower() for p in Path(path).resolve().parent.parts]
    return tuple(parts[-2:]) == RESULTS_DIR_PARTS


def envelope(
    kind: str,
    payload: Mapping[str, Any],
    *,
    argv: Sequence[str] | None = None,
    allow_dirty: bool = False,
    code_dir: Path | None = None,
) -> dict[str, Any]:
    sha, dirty = git_state(code_dir)
    head: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "run_id": uuid.uuid4().hex,
        "kind": kind,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": command_line(argv),
        "git_sha": sha,
        "git_dirty": dirty,
        "allow_dirty": allow_dirty,
        "env": env_info(),
    }
    clash = set(head) & set(payload)
    if clash - {"env"}:
        raise HearthError(f"result payload may not set {sorted(clash)}")
    if "env" in payload:
        head["env"] = {**head["env"], **payload["env"]}
    return {**head, **{k: v for k, v in payload.items() if k != "env"}}


def write_result(
    path: Path,
    kind: str,
    payload: Mapping[str, Any],
    *,
    argv: Sequence[str] | None = None,
    allow_dirty: bool = False,
    code_dir: Path | None = None,
) -> dict[str, Any]:
    """Write ``payload`` wrapped in the envelope. Refuses ``bench/results/`` from a dirty tree."""
    data = envelope(kind, payload, argv=argv, allow_dirty=allow_dirty, code_dir=code_dir)
    if in_results_dir(path) and not allow_dirty and data["git_dirty"] is not False:
        why = "has uncommitted changes" if data["git_dirty"] else "is not a git checkout"
        raise HearthError(
            f"refusing to write {path}: the code checkout {why}, so the result couldn't be "
            "traced to a commit. Commit first, or pass --allow-dirty (recorded in the file)."
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return data
