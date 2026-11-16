"""The repo root must work as a Hermes directory plugin (D-037)."""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

import hearthmem

ROOT = Path(__file__).resolve().parent.parent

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


def test_root_manifest_matches_the_package() -> None:
    root = _manifest(ROOT / "plugin.yaml")
    inner = _manifest(ROOT / "src" / "hearthmem" / "adapters" / "hermes" / "plugin.yaml")
    assert root["name"] == inner["name"] == "hearth"  # == memory.provider in config.yaml
    assert root["version"] == inner["version"] == hearthmem.__version__
    assert root["requires_hermes"].startswith(">=")


def test_repo_root_loads_like_a_hermes_directory_plugin() -> None:
    """Mimic plugins/plugin_loader.py: import <root>/__init__.py as a package module."""
    spec = importlib.util.spec_from_file_location(
        "hermes_plugins.hearth", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        assert module.register.__module__ == "hearthmem.adapters.hermes"
        assert callable(module.register)
        assert str(ROOT / "src") in sys.path
        assert Path(hearthmem.__file__).resolve().is_relative_to(ROOT / "src")
    finally:
        sys.modules.pop(spec.name, None)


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
