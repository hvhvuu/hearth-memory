"""Does a real Hermes Agent load Hearth as its memory provider? (CI; decision D-042)

Run with Hermes's Python, ``HERMES_HOME`` set, and Hermes's source tree importable:

    python .github/scripts/hermes_load_check.py plugin-dir    # repo copied to $HERMES_HOME/plugins/hearth
    python .github/scripts/hermes_load_check.py entry-point   # hearthmem pip-installed (no plugin dir)

The second case is what broke on the live install: Hermes resolved the entry point's package
directory and exec'd it from disk as an isolated package, so relative imports failed and
``load_memory_provider("hearth")`` returned None.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def main(expect: str) -> int:
    # Hermes logs provider load failures at DEBUG; show them in the CI output.
    logging.basicConfig(level=logging.DEBUG, stream=sys.stderr)
    from agent.memory_provider import MemoryProvider
    from plugins.memory import find_provider_dir, load_memory_provider

    home = Path(os.environ["HERMES_HOME"])
    found = find_provider_dir("hearth")
    print(f"find_provider_dir('hearth') -> {found}")
    provider = load_memory_provider("hearth", register_skills=False)
    print(f"load_memory_provider('hearth') -> {provider!r}")

    problems = []
    if provider is None:
        problems.append("load_memory_provider('hearth') returned None")
    else:
        if not isinstance(provider, MemoryProvider):
            problems.append(f"{type(provider)} is not a Hermes MemoryProvider")
        if getattr(provider, "name", None) != "hearth":
            problems.append(f"provider name is {getattr(provider, 'name', None)!r}, not 'hearth'")
        if not provider.is_available():
            problems.append(f"is_available() is False: {provider.unavailable_reason()}")
    if expect == "plugin-dir" and found != home / "plugins" / "hearth":
        problems.append(f"expected the plugin directory {home / 'plugins' / 'hearth'}, got {found}")
    if expect == "entry-point" and (
        found is None or found.parts[-3:] != ("hearthmem", "adapters", "hermes")
    ):
        problems.append(
            f"expected the entry point's package dir .../hearthmem/adapters/hermes, got {found}"
        )

    for p in problems:
        print(f"FAIL: {p}")
    if not problems:
        print(f"OK: Hermes loaded Hearth ({expect})")
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("plugin-dir", "entry-point"):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
