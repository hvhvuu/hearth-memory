"""The README is also the PyPI page, where relative links are broken (v0.3.2)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/hvhvuu/hearth-memory/"
LINK = re.compile(
    r"\]\(\s*<?([^)\s>]+)"  # [text](target) and ![alt](target)
    r"|^\s{0,3}\[[^\]]+\]:\s*<?([^\s>]+)"  # [ref]: target
    r"|(?:href|src)\s*=\s*[\"']([^\"']+)",  # raw HTML
    re.MULTILINE | re.IGNORECASE,
)


def links(markdown: str) -> list[str]:
    text = re.sub(r"^```.*?^```", "", markdown, flags=re.MULTILINE | re.DOTALL)
    return [next(g for g in m.groups() if g) for m in LINK.finditer(text)]


def relative(markdown: str) -> list[str]:
    return [t for t in links(markdown) if not re.match(r"(?:https?://|mailto:|#)", t)]


def broken(markdown: str) -> list[str]:
    """Links into this repository's main branch whose file doesn't exist here, or that say
    ``blob`` for a folder or ``tree`` for a file."""
    out = []
    for target in links(markdown):
        m = re.match(re.escape(REPO) + r"(blob|tree)/main/([^#?]*)", target)
        if m is not None:
            path = ROOT / m.group(2)
            if not (path.is_file() if m.group(1) == "blob" else path.is_dir()):
                out.append(target)
    return out


README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_has_no_relative_links() -> None:
    assert len(links(README)) > 10
    assert relative(README) == []


def test_readme_links_into_the_repository_exist() -> None:
    assert broken(README) == []


@pytest.mark.parametrize(
    "line",
    ["see [docs](docs/hermes.md)", "![x](img.png)", "[ref]: ./docs/a.md", '<img src="a.png">'],
)
def test_relative_links_are_caught(line: str) -> None:
    assert len(relative(f"# T\n\n{line}\n")) == 1


def test_missing_files_are_caught() -> None:
    assert broken(f"[a]({REPO}blob/main/docs/nope.md) [b]({REPO}blob/main/docs)") != []
    assert broken(f"[a]({REPO}blob/main/README.md#x) [b]({REPO}tree/main/docs/)") == []


def test_changelog_url() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["urls"]["Changelog"] == f"{REPO}blob/main/CHANGELOG.md"
