"""Configuration: defaults, then a TOML/JSON file, then ``HEARTH_*`` environment variables (later wins)."""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from .errors import ConfigError
from .extract import DEFAULT_GATE_PATTERNS

ENV_PREFIX = "HEARTH_"
CONFIG_FILENAMES = ("hearth.toml", "hearth.json")


def default_data_dir() -> Path:
    """``%LOCALAPPDATA%\\hearth`` on Windows, ``$XDG_DATA_HOME/hearth`` or ``~/.local/share/hearth`` elsewhere."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "hearth"
        return Path.home() / "AppData" / "Local" / "hearth"
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg) if xdg else Path.home() / ".local" / "share") / "hearth"


@dataclass(slots=True)
class Config:
    """All tunables. Paths left as ``None`` are derived from ``data_dir``."""

    data_dir: Path = field(default_factory=default_data_dir)
    db_path: Path | None = None
    model_cache_dir: Path | None = None

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embed_threads: int = 2

    llm_mode: str = "openai_compat"
    llm_timeout_s: float = 30.0
    #: Cap on LLM extraction calls per rolling hour (D-034); 0 = no cap. Over it, turns stay
    #: pending and drain later, so a chatty session can't exhaust a subscription's limits.
    max_extractions_per_hour: int = 60
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None

    recall_mode: str = "prefetch"
    top_k: int = 5
    candidate_k: int = 20
    max_tokens: int = 400
    min_score: float = 0.0
    #: "score" (default; D-016): alpha*cosine + (1-alpha)*keyword. "rrf": spec §8 rank fusion.
    #: Defaults tuned on tests/data/recall_eval.jsonl with bge-small (decisions D-022): on that
    #: set keyword weight never helped ranking, so alpha=1 ranks by meaning and keywords feed
    #: candidates + the gate. The gate is a noise floor: higher cutoffs drop real answers.
    fusion: str = "score"
    fusion_alpha: float = 1.0
    #: D-015 relevance gate: keep a candidate if cosine >= min_cos, or if it has a keyword hit
    #: and cosine >= min_cos_keyword. Nothing passes -> nothing is injected. Set both to -1 to
    #: disable. Model-specific: re-tune with bench/recall_eval.py if embedding_model changes.
    min_cos: float = 0.45
    min_cos_keyword: float = 0.0
    #: Relative cutoff (D-029): also drop facts whose cosine is more than this below the
    #: query's best match. 0 disables it.
    max_cos_drop: float = 0.0
    entity_boost: float = 0.02
    recency_weight: float = 0.01  # additive, rrf mode only
    recency_boost: float = 0.1  # multiplicative, score mode: score *= 1 + boost * recency
    recency_half_life_days: float = 30.0  # true half-life: recency = 2 ** (-age / half_life)
    wake_phrases: list[str] = field(default_factory=lambda: ["hey jarvis", "jarvis"])
    #: Names the user goes by ("Ishaan", "Ish"). With "user", "me" and names learned from facts
    #: ("The user's name is ..."), they all mean the one ``user`` entity (v0.3.1, D-055).
    owner_names: list[str] = field(default_factory=list)
    query_cache_size: int = 256

    #: numpy (default; D-026: about 2x faster recall than sqlite-vec at 10k facts on the target
    #: mini PC) | sqlite-vec | auto (sqlite-vec when it loads, else numpy).
    vector_backend: str = "numpy"
    #: Consolidation (v0.3, D-049): finished episodes older than this are summarized (or
    #: deleted when they produced no facts). Pending ones are never touched.
    episode_retention_days: int = 30
    #: Run consolidation inside long-lived engines (Hermes provider, MCP server): at most once
    #: per day, on the first activity after ``consolidate_hour`` local time. The CLI and the
    #: Python API never run it on their own; ``hearth consolidate`` runs it on demand.
    consolidate_auto: bool = True
    consolidate_hour: int = 3
    #: Dedupe merges current facts about the same subject above this cosine, unless the older
    #: one has a name or number the newer one lacks, or only one of them is negated (D-049).
    dedupe_threshold: float = 0.92
    #: Graph hop in recall (v0.3, step 7, D-050): current facts one relation away from the
    #: query's entities, at ``graph_decay`` x the parent's score. The brief's 0.8 was written for
    #: RRF scores; under score fusion it never changed a result on the eval set, 1.0 did.
    graph_hop: bool = True
    graph_decay: float = 1.0
    graph_facts_per_entity: int = 2
    #: A graph-added fact must still be this close to the query. Lower than ``min_cos``: the
    #: answer to "what does my partner do" sat at 0.40 from the query.
    graph_min_cos: float = 0.35
    #: Obsidian vault to export into (``<vault>/Hearth/``) after each consolidation and forget;
    #: unset = never exported automatically (D-051).
    obsidian_vault: Path | None = None
    #: Write gate (§10.1 step 2): turns shorter than this, or matching a pattern, skip the LLM.
    gate_min_words: int = 3  # contractions count as two words, so "I'm vegetarian" passes (D-032)
    gate_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_GATE_PATTERNS))
    #: Read gate (re-review item 1, D-029): "personal" runs prefetch only for queries with a
    #: first-person word or a known entity name; "always" runs it for every query.
    prefetch_gate: str = "personal"
    log_level: str = "INFO"

    # ------------------------------------------------------------------ derived
    @property
    def resolved_db_path(self) -> Path:
        return self.db_path if self.db_path is not None else self.data_dir / "memory.db"

    @property
    def resolved_model_cache_dir(self) -> Path:
        return (
            self.model_cache_dir if self.model_cache_dir is not None else self.data_dir / "models"
        )

    def validate(self) -> Config:
        if self.recall_mode not in ("prefetch", "tools", "both"):
            raise ConfigError(f"recall_mode must be prefetch|tools|both, got {self.recall_mode!r}")
        if self.vector_backend not in ("auto", "sqlite-vec", "numpy"):
            raise ConfigError(
                f"vector_backend must be auto|sqlite-vec|numpy, got {self.vector_backend!r}"
            )
        for name in ("top_k", "candidate_k", "max_tokens", "embedding_dim", "embed_threads"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"{name} must be > 0")
        if self.llm_mode not in ("openai_compat", "hermes"):
            raise ConfigError(f"llm_mode must be openai_compat|hermes, got {self.llm_mode!r}")
        if self.prefetch_gate not in ("personal", "always"):
            raise ConfigError(f"prefetch_gate must be personal|always, got {self.prefetch_gate!r}")
        if self.fusion not in ("score", "rrf"):
            raise ConfigError(f"fusion must be score|rrf, got {self.fusion!r}")
        if not 0.0 <= self.fusion_alpha <= 1.0:
            raise ConfigError("fusion_alpha must be between 0 and 1")
        if self.recency_half_life_days <= 0:
            raise ConfigError("recency_half_life_days must be > 0")
        if not 0 <= self.consolidate_hour <= 23:
            raise ConfigError("consolidate_hour must be between 0 and 23")
        if not 0.0 < self.dedupe_threshold <= 1.0:
            raise ConfigError("dedupe_threshold must be in (0, 1]")
        if self.episode_retention_days < 1:
            raise ConfigError("episode_retention_days must be >= 1")
        if not 0.0 < self.graph_decay <= 1.0:
            raise ConfigError("graph_decay must be in (0, 1]")
        return self

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(
        cls,
        path: Path | None = None,
        *,
        data_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
        **overrides: Any,
    ) -> Config:
        """Build a config: defaults, then file, then env, then explicit ``overrides``.

        The file is ``path`` if given, else ``<data_dir>/hearth.toml`` (or ``hearth.json``) if it
        exists. ``data_dir`` itself can come from the argument or ``HEARTH_DATA_DIR``.
        """
        env = os.environ if env is None else env
        cfg = cls()
        env_dir = env.get(f"{ENV_PREFIX}DATA_DIR")
        if data_dir is not None:
            cfg.data_dir = Path(data_dir)
        elif env_dir:
            cfg.data_dir = Path(env_dir)

        file_path = path
        if file_path is None:
            for name in CONFIG_FILENAMES:
                cand = cfg.data_dir / name
                if cand.is_file():
                    file_path = cand
                    break
        if file_path is not None:
            cfg = cfg.merged(_read_file(Path(file_path)), source=str(file_path))
            if data_dir is not None:  # an explicit argument beats the file
                cfg.data_dir = Path(data_dir)

        env_values = {
            k[len(ENV_PREFIX) :].lower(): v
            for k, v in env.items()
            if k.startswith(ENV_PREFIX) and k[len(ENV_PREFIX) :].lower() in _field_names()
        }
        if data_dir is not None:
            env_values.pop("data_dir", None)
        cfg = cfg.merged(env_values, source="environment")
        if overrides:
            cfg = cfg.merged(overrides, source="arguments")
        return cfg.validate()

    def merged(self, values: Mapping[str, Any], *, source: str = "values") -> Config:
        """Return a copy with ``values`` applied. String values are coerced to the field's type."""
        known = _field_types()
        changes: dict[str, Any] = {}
        for key, raw in values.items():
            if key not in known:
                raise ConfigError(f"unknown config key {key!r} in {source}")
            changes[key] = _coerce(key, known[key], raw, source)
        return replace(self, **changes)

    def to_dict(self, *, redact: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, Path):
                val = str(val)
            if redact and f.name == "llm_api_key" and val:
                val = "***"
            out[f.name] = val
        return out


def _field_names() -> set[str]:
    return {f.name for f in fields(Config)}


def _field_types() -> dict[str, str]:
    # annotations are strings because of `from __future__ import annotations`
    return {f.name: str(f.type) for f in fields(Config)}


def _read_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    try:
        if path.suffix.lower() == ".json":
            data = json.loads(raw.decode("utf-8-sig"))
        else:
            data = tomllib.loads(raw.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ConfigError(f"invalid config file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config file {path} must contain a table/object at the top level")
    # Allow an optional [hearth] table in TOML.
    if isinstance(data.get("hearth"), dict):
        data = data["hearth"]
    result: dict[str, Any] = data
    return result


def _coerce(key: str, type_name: str, raw: Any, source: str) -> Any:
    optional = "None" in type_name
    if raw is None or (optional and isinstance(raw, str) and raw.strip() == ""):
        if optional:
            return None
        raise ConfigError(f"{key} cannot be empty ({source})")
    try:
        if "Path" in type_name:
            return Path(raw)
        if type_name.startswith("list"):
            if isinstance(raw, str):
                text = raw.strip()
                items = json.loads(text) if text.startswith("[") else text.split(",")
            else:
                items = list(raw)
            return [str(i).strip() for i in items if str(i).strip()]
        if type_name.startswith("bool"):
            if isinstance(raw, bool):
                return raw
            text = str(raw).strip().lower()
            if text in ("1", "true", "yes", "on"):
                return True
            if text in ("0", "false", "no", "off"):
                return False
            raise ValueError("not a boolean")
        if type_name.startswith("int"):
            if isinstance(raw, bool):
                raise ValueError("bool is not an int")
            return int(raw)
        if type_name.startswith("float"):
            return float(raw)
        return str(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid value for {key} ({source}): {raw!r}") from exc
