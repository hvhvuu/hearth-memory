"""Embedders. ``FastEmbedEmbedder`` runs bge-small on the CPU via ONNX (no torch)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

log = logging.getLogger(__name__)

Vector = npt.NDArray[np.float32]
Matrix = npt.NDArray[np.float32]

#: bge models expect this instruction on queries (not passages). fastembed 0.9 does NOT add it
#: in ``query_embed`` (it just calls ``embed``), so we prepend it ourselves; see decisions D-004.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@runtime_checkable
class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_query(self, text: str) -> Vector:
        """Shape (dim,), float32, L2-normalized."""
        ...

    def embed_passages(self, texts: Sequence[str]) -> Matrix:
        """Shape (n, dim), float32, rows L2-normalized."""
        ...


def l2_normalize(arr: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """Normalize a vector or the rows of a matrix to unit length (zero rows stay zero)."""
    a = np.asarray(arr, dtype=np.float32)
    # np.asarray(..., dtype=float32) keeps the return type precise on every NumPy: the 2.4 stubs
    # (the last NumPy for Python 3.11) type `a / n` and `linalg.norm(keepdims=True)` as Any.
    if a.ndim == 1:
        n = float(np.linalg.norm(a))
        return np.asarray(a / n, dtype=np.float32) if n > 0 else a
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.asarray(a / norms, dtype=np.float32)


class FastEmbedEmbedder:
    """Lazy-loading wrapper around ``fastembed.TextEmbedding``.

    The model is loaded on first use (or by :meth:`warmup`). The first load downloads
    ~130 MB into ``cache_dir`` unless it is already cached.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        dim: int = 384,
        cache_dir: Path | None = None,
        threads: int = 2,
    ) -> None:
        self.model_name = model_name
        self.dim = dim
        self.cache_dir = cache_dir
        self.threads = threads
        self._model: Any = None
        self._lock = threading.Lock()
        self._query_prefix = BGE_QUERY_INSTRUCTION if "bge-" in model_name.lower() else ""

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                if self.cache_dir is not None:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                log.info(
                    "loading embedding model %s (first run downloads ~130 MB to %s)",
                    self.model_name,
                    self.cache_dir or "fastembed's default cache",
                )
                t0 = time.perf_counter()
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir) if self.cache_dir else None,
                    threads=self.threads,
                )
                log.info("embedding model ready in %.1f s", time.perf_counter() - t0)
        return self._model

    def warmup(self) -> None:
        """Load the model and run one tiny embedding so the first real request is warm."""
        self.embed_query("warmup")

    def embed_query(self, text: str) -> Vector:
        model = self._load()
        out = next(iter(model.query_embed(self._query_prefix + text)))
        return self._check(l2_normalize(out))

    def embed_passages(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        model = self._load()
        rows = list(model.passage_embed(list(texts)))
        return self._check(l2_normalize(np.vstack(rows)))

    def _check(self, arr: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        if arr.shape[-1] != self.dim:
            raise ValueError(
                f"model {self.model_name} returned dimension {arr.shape[-1]}, config says {self.dim}"
            )
        return arr


def model_cache_status(cache_dir: Path, model_name: str) -> Path | None:
    """Return the cached model directory if it looks present (used by ``hearth doctor``)."""
    if not cache_dir.is_dir():
        return None
    short = model_name.split("/")[-1].lower()
    for p in cache_dir.iterdir():
        if p.is_dir() and short in p.name.lower() and any(p.rglob("*.onnx")):
            return p
    return None


# ---------------------------------------------------------------- process-wide sharing (D-033)
_SHARED: dict[tuple[object, ...], Embedder] = {}
_SHARED_LOCK = threading.Lock()


def shared_embedder(key: tuple[object, ...], factory: Callable[[], Embedder]) -> Embedder:
    """Return the process-wide embedder for ``key``, creating it with ``factory`` once.

    Embedding models hold no per-user or per-profile state, so sharing one across engines and
    Hermes profiles is safe; it saves a cold model load and its RAM for every extra engine.
    """
    with _SHARED_LOCK:
        emb = _SHARED.get(key)
        if emb is None:
            emb = factory()
            _SHARED[key] = emb
        return emb


def clear_shared_embedders() -> None:
    """Forget all shared embedders (tests, or after changing models in a long-lived process)."""
    with _SHARED_LOCK:
        _SHARED.clear()
