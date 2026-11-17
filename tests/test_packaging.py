"""The repo root must work as a Hermes directory plugin (D-037, D-042)."""

from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement

import hearthmem
from hearthmem import engine as engine_mod
from tests.fakes import FakeEmbedder
from tests.test_hermes_loader import ADAPTER_DIR, Collector, load_like_hermes

ROOT = Path(__file__).resolve().parent.parent
ROOT_PKG = "_hermes_user_memory.hearth__source_test"

#: Hermes core's exact pins that overlap our dependencies (pyproject.toml on Hermes main,
#: 2026-11-16; numpy only in its voice/audio extras). PM refuses a plugin that can't resolve.
HERMES_PINS = {"httpx": "0.28.1", "pydantic": "2.14.1", "numpy": "2.5.4"}


def _manifest(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and ":" in line:
            key, value = line.split(":", 1)
            out[key.strip()] = value.strip().strip('"')
    return out


def test_root_manifest_is_the_only_one() -> None:
    root = _manifest(ROOT / "plugin.yaml")
    assert root["name"] == "hearth"  # == memory.provider in config.yaml
    assert root["version"] == hearthmem.__version__
    assert root["requires_hermes"].startswith(">=")
    others = [
        p
        for p in ROOT.rglob("plugin.yaml")
        if p != ROOT / "plugin.yaml" and ".venv" not in p.parts and "node_modules" not in p.parts
    ]
    assert others == [], f"extra manifests confuse Hermes's installer: {others}"


def _hermes_detects_provider(directory: Path) -> bool:
    """Hermes v0.23.2 plugins/memory/__init__.py: the cheap text check on __init__.py, then the
    AST fallback (a register_memory_provider(...) call or a MemoryProvider subclass)."""
    source = (directory / "__init__.py").read_text(encoding="utf-8-sig")[:8192]
    if "register_memory_provider" not in source and "MemoryProvider" not in source:
        return False
    for module in directory.glob("*.py"):
        tree = ast.parse(module.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            func = getattr(node, "func", None)
            if isinstance(node, ast.Call) and "register_memory_provider" in (
                getattr(func, "attr", None),
                getattr(func, "id", None),
            ):
                return True
            if isinstance(node, ast.ClassDef) and any(
                (getattr(b, "attr", None) or getattr(b, "id", None)) == "MemoryProvider"
                for b in node.bases
            ):
                return True
    return False


@pytest.mark.parametrize("directory", [ROOT, ADAPTER_DIR], ids=["repo-root", "adapter-dir"])
def test_hermes_recognises_the_provider_directory(directory: Path) -> None:
    """D-042: v0.2.1's root wrapper only re-exported register, so Hermes's discovery skipped the
    plugin folder entirely (find_provider_dir('hearth') -> None with a real Hermes)."""
    assert _hermes_detects_provider(directory)


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(engine_mod, "FastEmbedEmbedder", lambda *a, **k: FakeEmbedder(dim=384))
    yield
    for key in [k for k in sys.modules if k == ROOT_PKG or k.startswith(ROOT_PKG + ".")]:
        del sys.modules[key]


def test_repo_root_loads_like_a_hermes_directory_plugin(fake_model: Any, tmp_path: Path) -> None:
    """Load <root>/__init__.py exactly as Hermes's plugin loader does; register must work."""
    module = load_like_hermes(ROOT, ROOT_PKG)
    collector = Collector()
    module.register(collector)
    provider = collector.provider
    assert provider is not None and type(provider).__name__ == "HearthProvider"
    assert provider.name == "hearth"
    assert str(ROOT / "src") in sys.path
    assert Path(hearthmem.__file__).resolve().is_relative_to(ROOT / "src")
    provider.initialize("s", hermes_home=str(tmp_path))
    provider.shutdown()


def test_dependencies_are_bounded_and_fit_hermes_pins() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    reqs = [Requirement(r) for r in project["dependencies"]]
    for req in reqs:
        assert any(s.operator in ("<", "<=", "~=", "==") for s in req.specifier), (
            f"{req} has no upper bound (Hermes catalog review flags these)"
        )
        if req.name in HERMES_PINS:
            assert req.specifier.contains(HERMES_PINS[req.name]), (
                f"{req} excludes Hermes's pin {req.name}=={HERMES_PINS[req.name]}"
            )
    assert not any(r.name == "mcp" for r in reqs)  # extras never reach Hermes's environment
