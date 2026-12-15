"""bench/recall_compare.py: per-query differences between two code versions on one dataset."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "recall_compare", ROOT / "bench" / "recall_compare.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load()


def q(query: str, expected: list[str], got: list[str]) -> dict[str, object]:
    return {"query": query, "expected": expected, "got": got}


def test_diff_reports_only_changed_outcomes() -> None:
    base = [
        q("a", ["x"], ["x", "y"]),  # hit@1 both times
        q("b", ["x"], ["y", "z"]),  # miss -> hit@5
        q("c", [], []),  # small talk: nothing -> injected
        q("d", ["x"], ["y", "x"]),  # same outcome, different order of misses
        q("gone", ["x"], []),  # not in the other run: ignored
    ]
    other = [
        q("a", ["x"], ["x"]),
        q("b", ["x"], ["y", "x"]),
        q("c", [], ["y"]),
        q("d", ["x"], ["z", "x"]),
    ]
    changed = rc.diff(base, other)
    assert [c["query"] for c in changed] == ["b", "c"]
    assert changed[0]["base_hit@5"] is False and changed[0]["other_hit@5"] is True
    assert changed[1]["kind"] == "small talk"


def test_read_dataset_from_git(tmp_path: Path) -> None:
    # CI also runs the suite from a plain copy of the tracked files (no .git; D-041)
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    path, info = rc.read_dataset("HEAD:tests/data/recall_eval.jsonl", tmp_path, 0)
    assert path.read_bytes() and info["commit"] and len(info["sha256"]) == 64
    assert info["queries"] == info["answerable"] + 10


def test_read_dataset_from_file(tmp_path: Path) -> None:
    local = tmp_path / "set.jsonl"
    local.write_text('{"type": "fact", "id": "f", "text": "t"}\n{"query": "q", "expected": []}\n')
    _, info2 = rc.read_dataset(str(local), tmp_path, 1)
    assert (info2["facts"], info2["queries"], info2["answerable"]) == (1, 1, 0)
