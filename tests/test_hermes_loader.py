"""Regression (v0.2.2): Hermes's memory loader execs the adapter directory from disk as an
isolated top-level package, so relative imports beyond it (``from ...config``) broke loading on
the live install: "Memory provider 'hearth' loaded but no provider instance found" (D-042).
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from hearthmem import engine as engine_mod
from tests.fakes import FakeEmbedder

ADAPTER_DIR = Path(__file__).resolve().parent.parent / "src" / "hearthmem" / "adapters" / "hermes"
PKG = "_hermes_user_memory.hermes__source_test"


class Collector:
    """Stands in for Hermes's _ProviderCollector: captures register_memory_provider."""

    def __init__(self) -> None:
        self.provider: Any = None

    def register_memory_provider(self, provider: Any) -> None:
        self.provider = provider


def load_like_hermes(directory: Path, name: str = PKG) -> ModuleType:
    """Mimic plugins/memory + plugin_loader: exec <dir>/__init__.py as package ``name`` and
    pre-register every sibling ``*.py`` as ``name.<stem>`` (the live log failed on
    ``<pkg>.plugin_llm``)."""
    parent = name.rsplit(".", 1)[0]
    sys.modules.setdefault(parent, ModuleType(parent))
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    for sibling in sorted(directory.glob("*.py")):
        if sibling.name == "__init__.py":
            continue
        sub_spec = importlib.util.spec_from_file_location(f"{name}.{sibling.stem}", sibling)
        assert sub_spec is not None and sub_spec.loader is not None
        sub = importlib.util.module_from_spec(sub_spec)
        sys.modules[sub_spec.name] = sub
        sub_spec.loader.exec_module(sub)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(engine_mod, "FastEmbedEmbedder", lambda *a, **k: FakeEmbedder(dim=384))
    yield
    for key in [k for k in sys.modules if k == PKG or k.startswith(PKG + ".")]:
        del sys.modules[key]


def test_adapter_dir_loads_as_an_isolated_package_like_hermes(
    isolated: None, tmp_path: Path
) -> None:
    module = load_like_hermes(ADAPTER_DIR)
    collector = Collector()
    module.register(collector)
    provider = collector.provider
    assert provider is not None, "no provider instance registered"
    assert type(provider).__name__ == "HearthProvider" and provider.name == "hearth"
    # and it actually works when loaded this way, not just imports
    provider.initialize("s", hermes_home=str(tmp_path))
    provider.engine.remember("The user likes tea.", decide=False)
    assert "tea" in provider.prefetch("do I like tea")
    provider.shutdown()
