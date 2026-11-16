from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hearthmem import Config, HearthEngine
from hearthmem.config import ENV_PREFIX
from hearthmem.embed import clear_shared_embedders
from hearthmem.store import SQLiteStore
from tests.fakes import FakeEmbedder


@pytest.fixture(autouse=True)
def _fresh_shared_embedders() -> Iterator[None]:
    """The process-wide embedder cache (D-033) must not leak fakes between tests."""
    clear_shared_embedders()
    yield
    clear_shared_embedders()


@pytest.fixture(autouse=True)
def _isolate_hearth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must not see the developer's or CI runner's HEARTH_* settings.

    Without this, e.g. HEARTH_MODEL_CACHE_DIR pointing at a cached model made the CLI doctor
    test load a real model path. Tests that exercise env loading pass ``env=`` explicitly.
    """
    for key in list(os.environ):
        if key.startswith(ENV_PREFIX):
            monkeypatch.delenv(key)


def _sqlite_vec_available() -> bool:
    try:
        import sqlite_vec

        conn = sqlite3.connect(":memory:")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.close()
    except Exception:
        return False
    return True


SQLITE_VEC = _sqlite_vec_available()
BACKENDS = [
    pytest.param(
        "sqlite-vec",
        marks=pytest.mark.skipif(not SQLITE_VEC, reason="sqlite-vec not loadable here"),
    ),
    "numpy",
]

FIXED_NOW = datetime(2026, 11, 15, 12, 0, 0, tzinfo=UTC)

SYNONYMS = {"puppy": "dog", "called": "named", "pup": "dog", "hound": "dog"}


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dim=64, synonyms=SYNONYMS)


@pytest.fixture(params=BACKENDS)
def backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


@pytest.fixture
def store(db_path: Path, embedder: FakeEmbedder, backend: str) -> Iterator[SQLiteStore]:
    s = SQLiteStore(
        db_path,
        embedding_model=embedder.model_name,
        embedding_dim=embedder.dim,
        vector_backend=backend,
    )
    yield s
    s.close()


@pytest.fixture
def config(tmp_path: Path, backend: str) -> Config:
    return Config.load(data_dir=tmp_path, env={}, vector_backend=backend, prefetch_gate="always")


@pytest.fixture
def engine(config: Config, embedder: FakeEmbedder) -> Iterator[HearthEngine]:
    eng = HearthEngine(config, embedder=embedder, clock=lambda: FIXED_NOW)
    yield eng
    eng.close()
