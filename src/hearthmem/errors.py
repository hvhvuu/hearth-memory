"""Exception hierarchy. Every error Hearth raises on purpose is a ``HearthError``."""

from __future__ import annotations


class HearthError(Exception):
    """Base class for all Hearth errors."""


class ConfigError(HearthError):
    """Invalid or unreadable configuration."""


class StoreError(HearthError):
    """Storage-layer failure (schema, migration, I/O)."""


class ModelMismatchError(StoreError):
    """The database was built with a different embedding model or dimension."""


class LLMError(HearthError):
    """An LLM call failed (transport, HTTP status, or an unusable reply after one retry)."""
