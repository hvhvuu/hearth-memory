"""Hermes directory-plugin entry point for Hearth (``hermes plugins install hvhvuu/hearth-memory``).

Hermes loads a plugin from the repository root: ``plugin.yaml`` plus this ``__init__.py`` with
``register(ctx)``. Its loader doesn't import ``src/`` layouts, and its docs say pip-layout
packages "need a directory-plugin wrapper", so this file puts ``src/`` on ``sys.path`` and
re-exports the real provider. Hermes's package manager installs the dependencies listed in
``pyproject.toml`` into its managed environment and re-applies them on ``hermes update``
(decision D-037). Normal pip installs never see this file: the wheel ships ``src/hearthmem``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from hearthmem.adapters.hermes import register  # noqa: E402

__all__ = ["register"]
