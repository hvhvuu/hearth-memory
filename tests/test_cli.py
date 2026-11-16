from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hearthmem import cli, engine
from hearthmem.importers import find_hermes_files, parse_entries
from tests.fakes import FakeEmbedder


@pytest.fixture(autouse=True)
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def factory(model_name: str = "x", *, dim: int = 384, **_: Any) -> FakeEmbedder:
        return FakeEmbedder(dim=dim, model_name="fake-cli")

    monkeypatch.setattr(engine, "FastEmbedEmbedder", factory)
    monkeypatch.setattr(cli, "FastEmbedEmbedder", factory)


def run(tmp_path: Path, *argv: str) -> int:
    return cli.main(["--data-dir", str(tmp_path), *argv])


def test_remember_recall_stats_forget(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(tmp_path, "init", "--no-model") == 0
    assert run(tmp_path, "remember", "The user's dog is named Biscuit.") == 0
    assert "remembered: #1 [user]" in capsys.readouterr().out
    assert run(tmp_path, "remember", "The user's dog is named Biscuit.") == 0
    assert "already known" in capsys.readouterr().out
    assert (
        run(
            tmp_path,
            "remember",
            "Sam lives in Seattle.",
            "--subject",
            "Sam",
            "--subject-type",
            "person",
            "--json",
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["subject"] == "Sam"

    assert run(tmp_path, "recall", "Hey Jarvis, what's my dog called, Biscuit?", "--timings") == 0
    out = capsys.readouterr().out
    assert "- The user's dog is named Biscuit." in out and "timings (ms)" in out
    assert run(tmp_path, "recall", "Biscuit dog name", "--json") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["facts"][0]["id"] == 1 and "total" in data["timings_ms"]

    assert run(tmp_path, "stats", "--json") == 0
    assert json.loads(capsys.readouterr().out)["facts_current"] == 2

    assert run(tmp_path, "forget", "--query", "Biscuit") == 0
    assert "would forget #1" in capsys.readouterr().out
    assert run(tmp_path, "forget", "--id", "1", "--id", "99") == 0
    out = capsys.readouterr().out
    assert "forgot #1" in out and "no fact #99" in out
    assert run(tmp_path, "forget", "--query", "Biscuit", "--yes") == 1  # nothing left to match


def test_model_mismatch_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tmp_path, "remember", "The user likes tea.")
    capsys.readouterr()
    (tmp_path / "hearth.toml").write_text('embedding_model = "other/model"\n')
    # the fake factory ignores the name, so emulate a real mismatch with a different dim
    (tmp_path / "hearth.toml").write_text("embedding_dim = 128\n")
    assert run(tmp_path, "stats") == 2
    assert "reindex" in capsys.readouterr().err
    assert run(tmp_path, "reindex") == 0
    assert "re-embedded 1 facts" in capsys.readouterr().out
    assert run(tmp_path, "stats") == 0


def test_doctor_without_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = run(tmp_path, "doctor")
    out = capsys.readouterr().out
    assert "sqlite" in out and "fts5" in out and "sqlite-vec" in out
    assert "does not exist yet" in out and "not cached" in out
    assert code == 0


def test_bench_latency_random_embedder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_file = tmp_path / "res" / "latency.json"
    assert (
        run(
            tmp_path,
            "bench",
            "latency",
            "--facts",
            "300",
            "--queries",
            "20",
            "--embedder",
            "random",
            "--out",
            str(out_file),
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "p95 ms" in text and "total" in text
    data = json.loads(out_file.read_text())
    assert data["facts"] == 300 and {"embed", "fts", "vec", "total"} <= set(data["steps_ms"])
    assert data["steps_ms"]["total"]["p95"] >= data["steps_ms"]["total"]["p50"]


# ---------------------------------------------------------------- import-hermes
HERMES_USER = "User's name is Ishaan.\n§\nPrefers short spoken answers.\nKeep it under two sentences.\n§\n§\n  Lives in Boulder.  \n"


def test_parse_entries_section_sign_and_lines() -> None:
    assert parse_entries(HERMES_USER) == [
        "User's name is Ishaan.",
        "Prefers short spoken answers. Keep it under two sentences.",
        "Lives in Boulder.",
    ]
    assert parse_entries("﻿# Notes\n- likes tea\n* likes tea\n2. owns a bike\n\n") == [
        "likes tea",
        "owns a bike",
    ]
    assert parse_entries("") == []


def test_import_hermes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = tmp_path / "hermes"
    (home / "memories").mkdir(parents=True)
    (home / "memories" / "USER.md").write_text(HERMES_USER, encoding="utf-8")
    (home / "MEMORY.md").write_text("Home Assistant runs in a Hyper-V VM.\n", encoding="utf-8")
    assert set(find_hermes_files(home)) == {"user", "memory"}
    data = tmp_path / "data"

    assert run(data, "import-hermes", "--hermes-home", str(home), "--dry-run") == 0
    assert "4 entries (dry run" in capsys.readouterr().out
    assert run(data, "import-hermes", "--hermes-home", str(home)) == 0
    assert "imported 4 new facts (0 already known)" in capsys.readouterr().out
    assert run(data, "import-hermes", "--hermes-home", str(home)) == 0  # idempotent
    assert "imported 0 new facts (4 already known)" in capsys.readouterr().out
    assert run(data, "import-hermes", "--hermes-home", str(tmp_path / "nope")) == 1
