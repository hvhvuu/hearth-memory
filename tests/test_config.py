from __future__ import annotations

import json
from pathlib import Path

import pytest

from hearthmem import Config, ConfigError
from hearthmem.config import default_data_dir


def test_defaults_match_spec(tmp_path: Path) -> None:
    cfg = Config.load(data_dir=tmp_path, env={})
    assert cfg.resolved_db_path == tmp_path / "memory.db"
    assert cfg.resolved_model_cache_dir == tmp_path / "models"
    assert (cfg.top_k, cfg.candidate_k, cfg.max_tokens) == (5, 20, 400)
    assert (cfg.entity_boost, cfg.recency_weight, cfg.recency_half_life_days) == (0.02, 0.01, 30.0)
    assert cfg.embedding_model == "BAAI/bge-small-en-v1.5" and cfg.embed_threads == 2
    assert cfg.wake_phrases == ["hey jarvis", "jarvis"]
    assert cfg.vector_backend == "numpy"  # D-026: measured faster on the target mini PC
    assert default_data_dir().name == "hearth"


def test_file_then_env_then_overrides(tmp_path: Path) -> None:
    (tmp_path / "hearth.toml").write_text(
        'top_k = 7\nwake_phrases = ["ok computer"]\nllm_api_key = "sk-x"\n'
    )
    env = {
        "HEARTH_TOP_K": "9",
        "HEARTH_MIN_SCORE": "0.25",
        "HEARTH_UNRELATED": "ignored",
        "OTHER": "1",
    }
    cfg = Config.load(data_dir=tmp_path, env=env)
    assert cfg.top_k == 9 and cfg.min_score == 0.25 and cfg.wake_phrases == ["ok computer"]
    assert cfg.to_dict()["llm_api_key"] == "***"
    assert Config.load(data_dir=tmp_path, env=env, top_k=3).top_k == 3


def test_env_data_dir_and_lists(tmp_path: Path) -> None:
    env = {
        "HEARTH_DATA_DIR": str(tmp_path),
        "HEARTH_WAKE_PHRASES": "hey hearth, computer",
        "HEARTH_DB_PATH": "",
    }
    cfg = Config.load(env=env)
    assert (
        cfg.data_dir == tmp_path
        and cfg.wake_phrases == ["hey hearth", "computer"]
        and cfg.db_path is None
    )
    cfg2 = Config.load(env={"HEARTH_DATA_DIR": str(tmp_path), "HEARTH_WAKE_PHRASES": '["a b"]'})
    assert cfg2.wake_phrases == ["a b"]


def test_json_file_and_hearth_table(tmp_path: Path) -> None:
    (tmp_path / "hearth.json").write_text(json.dumps({"candidate_k": 30}))
    assert Config.load(data_dir=tmp_path, env={}).candidate_k == 30
    toml = tmp_path / "custom.toml"
    toml.write_text("[hearth]\nmax_tokens = 100\n")
    assert Config.load(toml, data_dir=tmp_path, env={}).max_tokens == 100


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("bogus_key = 1\n", "unknown config key"),
        ('top_k = "many"\n', "invalid value"),
        ("top_k = 0\n", "top_k must be > 0"),
        ('recall_mode = "psychic"\n', "recall_mode"),
        ('vector_backend = "faiss"\n', "vector_backend"),
        ("not toml at all [[[\n", "invalid config file"),
    ],
)
def test_bad_config_raises(tmp_path: Path, content: str, match: str) -> None:
    (tmp_path / "hearth.toml").write_text(content)
    with pytest.raises(ConfigError, match=match):
        Config.load(data_dir=tmp_path, env={})
