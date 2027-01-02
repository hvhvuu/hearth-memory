"""``hearth backups``: list and delete by exact name, nothing else (v0.3.2, D-057)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hearthmem.backups import delete_backup, list_backups
from hearthmem.cli import main
from hearthmem.errors import HearthError

NAMES = [
    "memory.db.bak-v1-20261215T090000Z",
    "memory.db.bak-repair-20261216T100000Z",
    "memory.db.bak-repair-20261216T100000Z-2",
]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "memory.db").write_bytes(b"live")
    for name in NAMES:
        (tmp_path / name).write_bytes(b"x" * 10)
    for other in (  # not backups Hearth made of this database
        "memory.db-wal",
        "memory.db.bak",
        "memory.db.bak-mine",
        "other.db.bak-v1-20261215T090000Z",
        "memory.db.bak-v1-99999999T999999Z",
    ):
        (tmp_path / other).write_bytes(b"keep")
    (tmp_path / "memory.db.bak-v1-20260101T000000Z").mkdir()
    return tmp_path


def test_list(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert [b.name for b in list_backups(folder / "memory.db")] == NAMES
    assert main(["--data-dir", str(folder), "backups"]) == 0
    out = capsys.readouterr().out
    assert "memory.db.bak-v1-20261215T090000Z  2026-12-15 09:00 UTC  0.0 MB" in out
    assert "other.db" not in out and "bak-mine" not in out
    assert main(["--data-dir", str(folder), "backups", "--json"]) == 0
    assert [b["name"] for b in json.loads(capsys.readouterr().out)] == NAMES


def test_listing_opens_and_creates_nothing(tmp_path: Path) -> None:
    missing = tmp_path / "nowhere"
    assert main(["--data-dir", str(missing), "backups"]) == 0
    assert not missing.exists()


def test_delete_takes_an_exact_listed_name(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {p.name for p in folder.iterdir()}
    for bad in (
        "memory.db",
        "memory.db.bak",
        "memory.db.bak-mine",
        "memory.db.bak-*",
        NAMES[0].upper(),
        f"./{NAMES[0]}",
        str(folder / NAMES[0]),
        "",
    ):
        with pytest.raises(HearthError):
            delete_backup(folder / "memory.db", bad)
    assert {p.name for p in folder.iterdir()} == before
    (folder / f"{NAMES[0]}-wal").write_bytes(b"old text")  # someone opened the backup once
    assert main(["--data-dir", str(folder), "backups", "--delete", NAMES[0]]) == 0
    assert "deleted" in capsys.readouterr().out
    assert before - {p.name for p in folder.iterdir()} == {NAMES[0]}
    assert not (folder / f"{NAMES[0]}-wal").exists()
    assert main(["--data-dir", str(folder), "backups", "--delete", NAMES[0]]) == 2
