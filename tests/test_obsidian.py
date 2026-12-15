"""v0.3 stage 4: one-way Obsidian export and `hearth facts` (D-051)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from hearthmem import Config, HearthEngine, cli
from hearthmem import engine as engine_mod
from hearthmem.errors import HearthError
from hearthmem.models import Fact, format_ts
from hearthmem.obsidian import MARKER, export_obsidian, is_managed, note_names, safe_name
from tests.fakes import FakeEmbedder


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    v = tmp_path / "vault"
    v.mkdir()
    (v / "Daily note.md").write_text("mine\n", encoding="utf-8")
    return v


@pytest.fixture
def make_engine(tmp_path: Path) -> Iterator[Callable[..., HearthEngine]]:
    engines: list[HearthEngine] = []

    def make(**cfg: Any) -> HearthEngine:
        config = Config.load(data_dir=tmp_path / "data", env={}, prefetch_gate="always", **cfg)
        eng = HearthEngine(config, embedder=FakeEmbedder(dim=64), llm=None)
        engines.append(eng)
        return eng

    yield make
    for e in engines:
        e.close()


def add(eng: HearthEngine, text: str, subject: int, **kw: Any) -> int:
    f = Fact(None, text, subject, **kw)
    eng.store.add_fact(f, eng.embedder.embed_passages([text])[0])
    return int(f.id or 0)


def seed(eng: HearthEngine) -> dict[str, int]:
    user = eng.self_entity_id()
    sam = eng.store.upsert_entity("Sam", "person", aliases=["Sammy"])
    link = add(eng, "The user's brother is named Sam.", user, kind="relationship")
    eng.store.upsert_relation(user, "brother", sam, fact_id=link)
    job = add(eng, "Sam works as a software engineer.", sam, valid_from="2021-03")
    old = add(eng, "The user drinks oat milk lattes.", user, kind="preference")
    new = Fact(None, "The user drinks black coffee now.", user, kind="preference")
    eng.store.supersede(old, new, eng.embedder.embed_passages([new.text])[0], "changed")
    past = format_ts(datetime.now(UTC) - timedelta(hours=1))
    parked = add(eng, "The user parked on level 3.", user, durability="temporary", expires_at=past)
    soon = format_ts(datetime.now(UTC) + timedelta(days=2))
    trip = add(eng, "The user is in Lisbon this week.", user, durability="temporary",
               expires_at=soon)  # fmt: skip
    return {"user": user, "sam": sam, "link": link, "job": job, "old": old,
            "new": int(new.id or 0), "parked": parked, "trip": trip}  # fmt: skip


def read(vault: Path, name: str) -> str:
    return (vault / "Hearth" / f"{name}.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- export
def test_export_writes_notes_links_history_and_index(
    make_engine: Callable[..., HearthEngine], vault: Path
) -> None:
    eng = make_engine()
    ids = seed(eng)
    report = export_obsidian(eng, vault)
    assert sorted(p.name for p in (vault / "Hearth").iterdir()) == ["Index.md", "Me.md", "Sam.md"]
    assert report.notes == report.written == 3 and not report.skipped

    me = read(vault, "Me")
    assert me.startswith(f"---\n{MARKER}\nid: {ids['user']}\ntype: self\n")
    current, history = me.split("## History")
    assert "The user drinks black coffee now." in current
    assert "temporary until" in current and "Lisbon" in current
    assert "- brother → [[Sam]]" in current
    assert "oat milk" in history and f"by id {ids['new']}" in history
    assert "parked on level 3" in history and "expired" in history

    sam = read(vault, "Sam")
    assert 'aliases: ["Sammy"]' in sam and "type: person" in sam
    assert "since 2021-03" in sam and "[[Me]] → brother" in sam
    index = read(vault, "Index")
    assert "[[Me]]" in index and "[[Sam]] (1)" in index
    assert (vault / "Daily note.md").read_text(encoding="utf-8") == "mine\n"


def test_second_export_writes_nothing(
    make_engine: Callable[..., HearthEngine], vault: Path
) -> None:
    eng = make_engine()
    seed(eng)
    export_obsidian(eng, vault)
    stamps = {p.name: p.stat().st_mtime_ns for p in (vault / "Hearth").iterdir()}
    again = export_obsidian(eng, vault)
    assert again.written == 0 and again.unchanged == 3
    assert {p.name: p.stat().st_mtime_ns for p in (vault / "Hearth").iterdir()} == stamps


def test_unmanaged_files_are_never_touched(
    make_engine: Callable[..., HearthEngine], vault: Path
) -> None:
    eng = make_engine()
    seed(eng)
    folder = vault / "Hearth"
    folder.mkdir()
    (folder / "Sam.md").write_text("---\ntags: family\n---\nmy notes on Sam\n", encoding="utf-8")
    (folder / "Old stuff.md").write_text("keep me\n", encoding="utf-8")
    report = export_obsidian(eng, vault)
    assert (folder / "Sam.md").read_text(encoding="utf-8").endswith("my notes on Sam\n")
    assert (folder / "Old stuff.md").read_text(encoding="utf-8") == "keep me\n"
    assert (folder / "Sam (person 2).md").is_file()
    assert "[[Sam (person 2)]]" in read(vault, "Me")
    assert report.removed == 0


def test_forget_removes_the_text_from_the_vault(
    make_engine: Callable[..., HearthEngine], vault: Path
) -> None:
    eng = make_engine(obsidian_vault=vault)
    ids = seed(eng)
    export_obsidian(eng, vault)
    assert "software engineer" in read(vault, "Sam")
    eng.forget([ids["job"], ids["link"]])
    assert eng.flush(5)
    text = "".join(p.read_text(encoding="utf-8") for p in (vault / "Hearth").glob("*.md"))
    assert "software engineer" not in text and "brother is named Sam" not in text
    # Sam has no facts and no current relations left: the managed note goes
    assert not (vault / "Hearth" / "Sam.md").exists()
    assert (vault / "Daily note.md").exists()


def test_consolidation_exports_when_configured(
    make_engine: Callable[..., HearthEngine], vault: Path
) -> None:
    eng = make_engine(obsidian_vault=vault)
    seed(eng)
    report = eng.consolidate()
    assert report.exported == 3 and report.expired == 1
    assert "parked on level 3" in read(vault, "Me").split("## History")[1]
    assert eng.consolidate().exported == 0  # nothing changed


def test_missing_vault_is_an_error(
    make_engine: Callable[..., HearthEngine], tmp_path: Path
) -> None:
    eng = make_engine()
    with pytest.raises(HearthError, match="does not exist"):
        export_obsidian(eng, tmp_path / "nope")
    assert not (tmp_path / "nope").exists()


def test_failed_export_never_breaks_consolidation(
    make_engine: Callable[..., HearthEngine], tmp_path: Path
) -> None:
    eng = make_engine(obsidian_vault=tmp_path / "missing-vault")
    seed(eng)
    assert eng.consolidate().exported is None


def test_names() -> None:
    assert safe_name('a/b\\c:d*e?"f<g>h|i') == "a-b-c-d-e--f-g-h-i"
    assert safe_name("CON") == "CON_" and safe_name("  ..  ") == "unnamed"
    assert safe_name("[[x]] #tag ^id") == "--x-- -tag -id"
    from hearthmem.models import Entity

    names = note_names(
        [
            Entity(1, "user", "self"),
            Entity(2, "sam", "person"),
            Entity(3, "Sam", "pet"),
            Entity(4, "Index", "thing"),
        ],
        blocked=["Biscuit"],
    )
    assert names == {1: "Me", 2: "sam", 3: "Sam (pet 3)", 4: "Index (thing 4)"}
    assert note_names([Entity(5, "biscuit", "pet")], blocked=["Biscuit"]) == {5: "biscuit (pet 5)"}


def test_is_managed(tmp_path: Path) -> None:
    p = tmp_path / "n.md"
    p.write_text(f"---\nid: 1\n{MARKER}\n---\nbody\n", encoding="utf-8")
    assert is_managed(p)
    p.write_text(f"body\n{MARKER}\n", encoding="utf-8")
    assert not is_managed(p)
    p.write_text(f"---\nid: 1\n---\n{MARKER}\n", encoding="utf-8")
    assert not is_managed(p)
    assert not is_managed(tmp_path / "missing.md")


# ---------------------------------------------------------------- CLI
@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def factory(model_name: str = "x", *, dim: int = 384, **_: Any) -> FakeEmbedder:
        return FakeEmbedder(dim=dim, model_name="fake-cli")

    monkeypatch.setattr(engine_mod, "FastEmbedEmbedder", factory)
    monkeypatch.setattr(cli, "FastEmbedEmbedder", factory)


@pytest.mark.usefixtures("fake_model")
def test_cli_facts_and_export(
    tmp_path: Path, vault: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def run(*argv: str) -> int:
        return cli.main(["--data-dir", str(tmp_path / "d"), *argv])

    assert run("init", "--no-model") == 0
    assert run("remember", "The user likes jazz.") == 0
    assert run("remember", "Sam works nights.", "--subject", "Sam", "--subject-type", "person") == 0
    capsys.readouterr()
    assert run("facts") == 0
    out = capsys.readouterr().out
    assert "#1" in out and "user: The user likes jazz." in out and "2 current facts" in out
    assert run("facts", "--entity", "Sam", "--json") == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row["subject"] == "Sam" and row["durability"] == "durable"
    assert run("facts", "--entity", "Nobody") == 1
    capsys.readouterr()
    assert run("export-obsidian", str(vault)) == 0
    assert "3 notes, 3 written" in capsys.readouterr().out
    assert run("export-obsidian", str(vault), "--json") == 0
    assert json.loads(capsys.readouterr().out)["unchanged"] == 3
