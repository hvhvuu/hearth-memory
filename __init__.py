"""Hermes MemoryProvider plugin entry point for Hearth (``hermes plugins install hvhvuu/hearth-memory``).

Hermes loads a plugin from the repository root: ``plugin.yaml`` plus this ``__init__.py`` with
``register(ctx)``. Its loader doesn't import ``src/`` layouts (its docs: pip-layout packages
"need a directory-plugin wrapper"), so this file puts ``src/`` on ``sys.path`` and registers the
real provider. Hermes's package manager installs the dependencies listed in ``pyproject.toml``
into its managed environment and re-applies them on ``hermes update`` (D-037). Normal pip
installs never see this file: the wheel ships ``src/hearthmem``.

Hermes recognises a memory-provider directory by a ``register_memory_provider(...)`` call (or a
``MemoryProvider`` subclass) in its ``__init__.py``; a plain re-export of ``register`` is not
detected, and the directory is silently skipped (D-042). So ``register`` below makes the call.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from hearthmem.adapters.hermes import make_provider  # noqa: E402


def register(ctx: Any) -> None:
    """Called by Hermes's memory-plugin discovery: register one new Hearth provider."""
    ctx.register_memory_provider(make_provider(ctx))


__all__ = ["register"]
