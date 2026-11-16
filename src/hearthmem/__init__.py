"""Hearth: local-first memory engine for voice assistants. Memory that stays home."""

from ._version import __version__
from .config import Config
from .engine import HearthEngine
from .errors import ConfigError, HearthError, ModelMismatchError, StoreError

__all__ = [
    "Config",
    "ConfigError",
    "HearthEngine",
    "HearthError",
    "ModelMismatchError",
    "StoreError",
    "__version__",
]
