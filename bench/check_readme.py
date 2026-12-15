"""Check that every number in the README's "Results by release" section is backed by a result file.

A citation looks like this, anywhere in that section (usually a "Sources" list under the table):

    - v0.3: `recall-eval-windows-20261214-185351.json#defaults.hit@1` = 0.71

- the file is a name under ``bench/results/``; ``#`` is followed by a dot path into its JSON
  (list items by index: ``runs.0.ms``);
- the value after ``=`` must equal the JSON value rounded to the decimals shown (half up);
  a trailing ``%`` means the JSON holds a fraction (``0.1`` → ``10%``).

Rules (each failure is one line of output, and the exit code is 1):

1. every cited file exists and every cited path resolves to a number that matches;
2. every table row with a number in it has at least one citation in a line starting with its
   release (``- v0.2.2: ...``);
3. each number cited for a release appears in that release's row, so a citation can't vouch for
   a number the table no longer shows;
4. a file that says ``"manual": true`` (a measurement read by hand, not produced by a script) is
   cited with ``(manual)`` right after the citation, and only such files are;
5. a "Field notes" paragraph cites a ``field-*.json`` file (``hearth report``) or says
   "snapshot pending".

A README without the section passes. Run: ``python bench/check_readme.py [README.md]``.
Stdlib only, so it also runs where Hearth isn't installed.
"""

from __future__ import annotations

import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SECTION = "## Results by release"
CITATION = re.compile(r"`([\w.\-]+\.json)#([^`\s]+)`\s*=\s*([-+]?\d+(?:\.\d+)?)(%?)")
RELEASE_LINE = re.compile(r"^\s*(?:[-*]\s*)?\**\s*(v\d[\w.\-]*?)\**\s*:")
NUMBER = re.compile(r"\d")
MANUAL_LABEL = re.compile(r"\s*\(manual\)")
FIELD_NOTES = re.compile(r"^\s*\**\s*Field notes", re.IGNORECASE)
PENDING = "snapshot pending"


def section_lines(readme: str) -> list[str]:
    lines = readme.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == SECTION:
            out = []
            for rest in lines[i + 1 :]:
                if rest.startswith("## "):
                    break
                out.append(rest)
            return out
    return []


def table_rows(lines: list[str]) -> dict[str, str]:
    """Release → its row, for the first table in the section (header and rule skipped)."""
    rows: dict[str, str] = {}
    table = [ln for ln in lines if ln.lstrip().startswith("|")]
    for ln in table[2:]:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cells and cells[0]:
            rows[cells[0]] = " | ".join(cells[1:])
    return rows


def lookup(data: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(data, list):
            data = data[int(part)]
        elif isinstance(data, dict):
            data = data[part]
        else:
            raise KeyError(part)
    return data


def matches(value: float, shown: str, percent: bool) -> bool:
    try:
        exact = Decimal(str(value)) * (100 if percent else 1)
        want = Decimal(shown)
    except InvalidOperation:
        return False
    step = Decimal(1).scaleb(want.as_tuple().exponent)  # 0.01 for "0.77", 1 for "10"
    return exact.quantize(step, rounding=ROUND_HALF_UP) == want


def check(readme: str, results_dir: Path) -> list[str]:
    lines = section_lines(readme)
    if not lines:
        return []
    errors: list[str] = []
    rows = table_rows(lines)
    cited_for: dict[str, list[str]] = {}
    for ln in lines:
        if ln.lstrip().startswith("|"):
            continue
        tag = RELEASE_LINE.match(ln)
        release = tag.group(1) if tag else None
        found = list(CITATION.finditer(ln))
        cites_field = any(m.group(1).startswith("field-") for m in found)
        if FIELD_NOTES.match(ln) and not cites_field and PENDING not in ln:
            errors.append(f"field notes: cite a bench/results/field-*.json file or say '{PENDING}'")
        for match in found:
            name, path, shown, pct = match.groups()
            label = f"{name}#{path} = {shown}{pct}"
            file = results_dir / name
            if not file.is_file():
                errors.append(f"{label}: no such file bench/results/{name}")
                continue
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
                value = lookup(data, path)
            except (KeyError, IndexError, ValueError):
                errors.append(f"{label}: {path} not found in {name}")
                continue
            manual = isinstance(data, dict) and data.get("manual") is True
            labeled = MANUAL_LABEL.match(ln, match.end()) is not None
            if manual and not labeled:
                errors.append(f"{label}: {name} is a manual measurement; add '(manual)' after it")
            elif labeled and not manual:
                errors.append(f"{label}: labeled (manual), but {name} is not a manual file")
            if isinstance(value, bool) or not isinstance(value, int | float):
                errors.append(f"{label}: {path} is {value!r}, not a number")
            elif not matches(value, shown, bool(pct)):
                errors.append(f"{label}: the file says {value}")
            if release:
                cited_for.setdefault(release, []).append(shown + pct)
    for release, row in rows.items():
        if NUMBER.search(row) and release not in cited_for:
            errors.append(f"row {release}: has numbers but no citation (add '- {release}: ...')")
    for release, shown_values in cited_for.items():
        row = rows.get(release)
        if row is None:
            continue  # a release named only in prose (field notes): nothing to compare with
        for shown in shown_values:
            if not re.search(rf"(?<![\d.]){re.escape(shown)}(?![\d])", row):
                errors.append(f"row {release}: cites {shown}, which the row doesn't show")
    return errors


def main(argv: list[str]) -> int:
    readme = Path(argv[0]) if argv else ROOT / "README.md"
    errors = check(readme.read_text(encoding="utf-8"), ROOT / "bench" / "results")
    for e in errors:
        print(f"{readme.name}: {e}")
    if not errors:
        print(f"{readme.name}: results section OK")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
