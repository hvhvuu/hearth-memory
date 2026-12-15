"""README "Results by release": every number cites a committed result file (bench/check_readme.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_readme", ROOT / "bench" / "check_readme.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cr = _load()

README = """# X

## Results by release

| Release | Recall hit@1 / hit@5 | Small talk | p50 / p95 | Voice |
| --- | --- | --- | --- | --- |
| v0.2.2 | 0.77 / 0.90 | 10% | 23.0 / 31.0 ms | 0.4–0.5 s |
| v0.3 | pending | pending | pending | pending |

Sources:
- v0.2.2: `r.json#defaults.hit@1` = 0.77, `r.json#defaults.hit@5` = 0.90,
  `r.json#defaults.false_inject_rate` = 10%
- v0.2.2: `l.json#scenarios.warm.total.p50` = 23.0, `l.json#scenarios.warm.total.p95` = 31.0
- v0.2.2: `m.json#stt_s.min` = 0.4 (manual), `m.json#stt_s.max` = 0.5 (manual)

Field notes: `field-x.json#memory.facts_current` = 7 facts.

## Quick start
| not | a | results | table 1 |
"""


@pytest.fixture
def results_dir(tmp_path: Path) -> Path:
    files = {
        "r.json": {"defaults": {"hit@1": 0.7742, "hit@5": 0.9032, "false_inject_rate": 0.1}},
        "l.json": {"scenarios": {"warm": {"total": {"p50": 22.95, "p95": 30.952}}}},
        "field-x.json": {"memory": {"facts_current": 7}, "runs": [{"ms": 1.5}]},
        "m.json": {"manual": True, "stt_s": {"min": 0.38, "max": 0.49}},
    }
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


def test_good_readme_passes(results_dir: Path) -> None:
    assert cr.check(README, results_dir) == []


def test_no_section_passes(results_dir: Path) -> None:
    assert cr.check("# X\n\n## Quick start\n| a | 1 |\n", results_dir) == []


def test_rounding_is_half_up_on_the_decimal_value() -> None:
    assert cr.matches(22.95, "23.0", False)  # float round() would give 22.9
    assert cr.matches(0.1, "10", True) and cr.matches(0.1, "10.0", True)
    assert not cr.matches(0.7742, "0.78", False)
    assert cr.matches(7, "7", False)


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("`r.json#defaults.hit@1` = 0.77", "`r.json#defaults.hit@1` = 0.78", "the file says"),
        ("`r.json#defaults.hit@1`", "`gone.json#defaults.hit@1`", "no such file"),
        ("#defaults.hit@1`", "#defaults.hit@2`", "not found"),
        ("| v0.2.2 | 0.77 / 0.90", "| v0.2.2 | 0.79 / 0.90", "which the row doesn't show"),
        ("| v0.3 | pending | pending |", "| v0.3 | 0.70 / 0.91 | pending |", "no citation"),
        ("= 7 facts", "= 8 facts", "the file says"),
        ("#memory.facts_current` = 7", "#memory` = 7", "not a number"),
        ("= 0.4 (manual)", "= 0.4", "add '(manual)'"),
        ("= 23.0,", "= 23.0 (manual),", "not a manual file"),
        (
            "Field notes: `field-x.json#memory.facts_current` = 7 facts.",
            "Field notes: 7 facts.",
            "snapshot pending",
        ),
        ("Field notes: `field-x.json", "Field notes: `l.json", "snapshot pending"),
    ],
)
def test_broken_citations_fail(results_dir: Path, old: str, new: str, error: str) -> None:
    assert old in README
    errors = cr.check(README.replace(old, new), results_dir)
    assert any(error in e for e in errors), errors


def test_field_notes_can_be_marked_pending(results_dir: Path) -> None:
    text = README.replace(
        "Field notes: `field-x.json#memory.facts_current` = 7 facts.",
        "**Field notes, first month (snapshot pending):** 252 turns, 7 facts.",
    )
    assert cr.check(text, results_dir) == []


def test_list_index_paths(results_dir: Path) -> None:
    text = README.replace("= 7 facts.", "= 7 facts, `field-x.json#runs.0.ms` = 1.5 ms.")
    assert cr.check(text, results_dir) == []


def test_repo_readme_citations_hold() -> None:
    """The real README: every cited result file is committed and every cited number matches."""
    errors = cr.check((ROOT / "README.md").read_text(encoding="utf-8"), ROOT / "bench" / "results")
    assert errors == [], "\n".join(errors)


def test_results_index_lists_every_file() -> None:
    """bench/results/README.md is generated from the files; regenerate it after adding one."""
    spec = importlib.util.spec_from_file_location(
        "index_results", ROOT / "bench" / "index_results.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--check"]) == 0, "run: python bench/index_results.py"
    index = (ROOT / "bench" / "results" / "README.md").read_text(encoding="utf-8")
    for path in (ROOT / "bench" / "results").glob("*.json"):
        assert f"[{path.name}]({path.name})" in index
