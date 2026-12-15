"""Result-file envelope (schema v2, D-053): provenance, dirty-tree refusal, no private paths."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hearthmem import results
from hearthmem.config import Config
from hearthmem.errors import HearthError
from hearthmem.results import (
    RESULT_SCHEMA_VERSION,
    command_line,
    dataset_info,
    envelope,
    in_results_dir,
    public_config,
    write_result,
)


def test_envelope_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(results, "git_state", lambda _=None: ("abc123", False))
    data = envelope("recall-eval", {"metrics": {"hit@1": 0.5}, "env": {"model": "m"}}, argv=["x"])
    assert data["schema_version"] == RESULT_SCHEMA_VERSION == 2
    assert len(data["run_id"]) == 32 and data["kind"] == "recall-eval"
    assert data["git_sha"] == "abc123" and data["git_dirty"] is False
    assert data["allow_dirty"] is False
    assert data["env"]["model"] == "m" and data["env"]["python"]  # merged, not replaced
    assert data["metrics"] == {"hit@1": 0.5}
    assert envelope("k", {}, argv=["x"])["run_id"] != data["run_id"]


def test_payload_cannot_override_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(results, "git_state", lambda _=None: ("abc", False))
    with pytest.raises(HearthError, match="git_sha"):
        envelope("k", {"git_sha": "forged"}, argv=["x"])


@pytest.mark.parametrize(
    ("state", "ok"),
    [(("abc", False), True), (("abc", True), False), ((None, None), False)],
)
def test_results_dir_needs_a_clean_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: tuple[str | None, bool | None],
    ok: bool,
) -> None:
    monkeypatch.setattr(results, "git_state", lambda _=None: state)
    target = tmp_path / "bench" / "results" / "r.json"
    if ok:
        write_result(target, "k", {}, argv=["x"])
    else:
        with pytest.raises(HearthError, match="allow-dirty"):
            write_result(target, "k", {}, argv=["x"])
        assert not target.exists()
        data = write_result(target, "k", {}, argv=["x"], allow_dirty=True)
        assert data["allow_dirty"] is True
        assert json.loads(target.read_text(encoding="utf-8"))["allow_dirty"] is True
    # anywhere else is always allowed: scratch runs
    write_result(tmp_path / "scratch" / "r.json", "k", {}, argv=["x"])


def test_in_results_dir(tmp_path: Path) -> None:
    assert in_results_dir(tmp_path / "bench" / "results" / "a.json")
    assert in_results_dir(tmp_path / "Bench" / "Results" / "a.json")
    assert not in_results_dir(tmp_path / "results" / "a.json")
    assert not in_results_dir(tmp_path / "bench" / "results" / "sub" / "a.json")


def test_git_state_on_a_real_checkout(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    try:
        git("init", "-q")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    (tmp_path / "a.txt").write_text("1", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "init")
    sha, dirty = results.git_state(tmp_path)
    assert sha and len(sha) == 40 and dirty is False
    (tmp_path / "new.json").write_text("{}", encoding="utf-8")  # untracked: still clean
    assert results.git_state(tmp_path)[1] is False
    (tmp_path / "a.txt").write_text("2", encoding="utf-8")
    assert results.git_state(tmp_path)[1] is True
    assert results.git_state(tmp_path.parent / "no-such-dir") == (None, None)


def test_command_line_hides_home_and_normalizes_program() -> None:
    home = str(Path.home())
    script = str(Path.cwd() / "bench" / "recall_eval.py")
    cmd = command_line([script, "--out", str(Path(home) / "x" / "r.json")])
    assert cmd.startswith("python bench/recall_eval.py --out ")
    assert home not in cmd and "~" in cmd
    hearth = str(Path(home) / ".venv" / "Scripts" / "hearth.exe")
    assert command_line([hearth, "bench", "latency", "--facts", "10000"]) == (
        "hearth bench latency --facts 10000"
    )
    assert command_line(["python", "-c", "x"]).startswith("python")
    cmd = command_line([script, "--base-url", "http://192.0.2.7:8080/v1", "--url=https://h/v1"])
    assert cmd.endswith("--base-url '<url>' '--url=<url>'") and "192.0.2.7" not in cmd
    assert command_line([]) == ""


def test_public_config_hides_paths_hosts_and_keys(tmp_path: Path) -> None:
    cfg = Config.load(
        data_dir=tmp_path,
        env={},
        llm_base_url="http://192.0.2.7:8080/v1",
        llm_api_key="sk-secret",
        obsidian_vault=str(tmp_path / "vault"),
    )
    out = public_config(cfg)
    text = json.dumps(out)
    assert str(tmp_path) not in text and "192.0.2.7" not in text and "sk-secret" not in text
    assert out["llm_base_url"] == "<set>" and out["llm_api_key"] == "<set>"
    assert out["data_dir"] == "<set>" and out["obsidian_vault"] == "<set>"
    assert out["top_k"] == cfg.top_k  # tuning knobs are kept
    assert public_config(Config.load(data_dir=tmp_path, env={}))["llm_api_key"] in (None, "")


def test_dataset_info(tmp_path: Path) -> None:
    root = tmp_path
    path = root / "tests" / "data" / "set.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(b'{"a": 1}\n{"a": 2}\n')
    info = dataset_info(path, root)
    assert info["name"] == "tests/data/set.jsonl" and info["lines"] == 2
    assert len(info["sha256"]) == 64
    path.write_bytes(b'{"a": 1}\n{"a": 3}\n')
    assert dataset_info(path, root)["sha256"] != info["sha256"]
    assert dataset_info(path, root / "elsewhere")["name"] == "set.jsonl"
