"""Fail unless a release tag ``vX.Y.Z`` matches the version in the source.

Used by ``.github/workflows/release.yml`` before anything is built or published. Checks
``src/hearthmem/_version.py`` (the package version, which hatchling reads) and ``plugin.yaml``
(the version Hermes shows for the plugin). Stdlib only; run from the repository root:

    python .github/scripts/check_release_version.py v0.3.1
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TAG = re.compile(r"^v(\d+\.\d+\.\d+)$")
SOURCES = {
    "src/hearthmem/_version.py": re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.M),
    "plugin.yaml": re.compile(r"^version:\s*[\"']?([^\"'\s]+)", re.M),
}


def check(tag: str, root: Path) -> list[str]:
    m = TAG.match(tag)
    if m is None:
        return [f"release tag {tag!r} is not vX.Y.Z"]
    want = m.group(1)
    errors = []
    for rel, pattern in SOURCES.items():
        found = pattern.search((root / rel).read_text(encoding="utf-8"))
        if found is None:
            errors.append(f"{rel}: no version found")
        elif found.group(1) != want:
            errors.append(f"{rel} says {found.group(1)}, but the release tag is {tag}")
    return errors


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: check_release_version.py vX.Y.Z", file=sys.stderr)
        return 2
    errors = check(argv[0], Path.cwd())
    for err in errors:
        print(f"::error::{err}")
    if not errors:
        print(f"{argv[0]} matches the source version")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
