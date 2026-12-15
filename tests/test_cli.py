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
    assert run(tmp_path, "recall", "what is my dog Biscuit called", "--json") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["facts"][0]["id"] == 1 and "total" in data["timings_ms"]

    assert run(tmp_path, "stats", "--json") == 0
    assert json.loads(capsys.readouterr().out)["facts_current"] == 2

    assert run(tmp_path, "forget", "Biscuit") == 0  # a query only previews
    out = capsys.readouterr().out
    assert "#1: The user's dog is named Biscuit." in out and "nothing deleted" in out
    assert "hearth forget --id 1" in out
    assert run(tmp_path, "stats", "--json") == 0
    assert json.loads(capsys.readouterr().out)["facts_current"] == 2
    assert run(tmp_path, "forget", "--id", "1", "--id", "99") == 0
    out = capsys.readouterr().out
    assert "forgot #1" in out and "no fact #99" in out
    assert run(tmp_path, "forget", "Biscuit") == 1  # nothing left to match
    with pytest.raises(SystemExit):  # the old delete-by-query flag is gone
        run(tmp_path, "forget", "Biscuit", "--yes")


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
    assert "hermes plugin LLM" in out and "not importable here" in out
    assert "vector backend         numpy" in out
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
    assert "warm p95" in text and "after_write p95" in text and "total" in text
    data = json.loads(out_file.read_text())
    assert data["facts"] == 300 and set(data["scenarios"]) == {"warm", "after_write"}
    for scenario in data["scenarios"].values():
        assert {"embed", "fts", "vec", "total"} <= set(scenario)
        assert scenario["total"]["p95"] >= scenario["total"]["p50"]


def test_bench_numpy_after_write_does_not_reload(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """D-021: own writes patch the NumPy index in place, so recall-after-write never reloads."""
    out_file = tmp_path / "latency.json"
    args = ("bench", "latency", "--facts", "200", "--queries", "15", "--embedder", "random")
    assert run(tmp_path, *args, "--backend", "numpy", "--out", str(out_file)) == 0
    assert "full reloads during timing: warm=0, after_write=0" in capsys.readouterr().out
    assert json.loads(out_file.read_text())["np_reloads"] == {"warm": 0, "after_write": 0}


# ---------------------------------------------------------------- import-hermes
HERMES_USER = "User's name is Ishaan.\n§\nPrefers short spoken answers.\nKeep it under two sentences.\n§\n§\n  Lives in Boulder.  \n"


def test_parse_entries_section_sign_and_lines() -> None:
    assert parse_entries(HERMES_USER) == [
        "User's name is Ishaan.",
        "Prefers short spoken answers. Keep it under two sentences.",
        "Lives in Boulder.",
    ]
    assert parse_entries("\ufeff# Notes\n- likes tea\n* likes tea\n2. owns a bike\n\n") == [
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


def test_extract_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run(tmp_path, "extract") == 2  # no LLM configured
    assert "no LLM configured" in capsys.readouterr().err

    from tests.fakes import FakeLLM

    llm = FakeLLM(responses={"Denver": {"facts": [{"text": "The user lives in Denver."}]}})
    monkeypatch.setattr(engine, "llm_from_config", lambda cfg: None)
    with engine.HearthEngine(engine.Config.load(data_dir=tmp_path, env={})) as eng:
        eng.observe_turn("I moved to Denver last month", "Nice!", "s1")
        eng.observe_turn("turn off the lights", "Done.", "s1")
    monkeypatch.setattr(engine, "llm_from_config", lambda cfg: llm)
    assert run(tmp_path, "extract", "--show") == 0
    out = capsys.readouterr().out
    assert "2 pending: 1 extracted, 1 skipped by the gate, 0 failed" in out
    assert run(tmp_path, "doctor") in (0, 1)
    assert "extraction" in capsys.readouterr().out


def test_stats_and_doctor_show_hermes_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from hearthmem.status import update_status

    assert run(tmp_path, "init", "--no-model") == 0
    with engine.HearthEngine(engine.Config.load(data_dir=tmp_path, env={})) as eng:
        update_status(
            eng.store,
            {
                "started_at": "2026-11-16T20:00:00Z",
                "pid": 4242,
                "provider": 3,
                "engines_open": 1,
                "llm": "hermes plugin LLM (task=main model)",
            },
        )
        update_status(
            eng.store,
            {"self_test": {"result": "failed", "error": "no credentials", "fallback": "off"}},
        )
    capsys.readouterr()
    assert run(tmp_path, "stats") == 0
    out = capsys.readouterr().out
    assert "hermes_status.pid" in out and "4242" in out and "result=failed" in out
    run(tmp_path, "doctor")
    out = capsys.readouterr().out
    assert (
        "hermes status" in out and "pid 4242" in out and "self-test FAILED: no credentials" in out
    )


def test_report_writes_a_result_file_without_paths(tmp_path: Path) -> None:
    out = tmp_path / "out" / "field.json"
    assert run(tmp_path / "data", "remember", "The user's dog is named Biscuit.") == 0
    assert run(tmp_path / "data", "report", "--out", str(out)) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["kind"] == "field" and data["schema_version"] == 2
    assert data["memory"]["facts_current"] == 1
    text = json.dumps(data)
    assert "Biscuit" not in text and str(tmp_path) not in text
    assert str(Path.home()) not in text
