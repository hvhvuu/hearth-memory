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


class TurnForgottenError(StoreError):
    """A fact can't be stored from a turn the user has since asked to forget."""


class LLMError(HearthError):
    """An LLM call failed (transport, HTTP status, or an unusable reply after one retry)."""


class LLMUnavailableError(LLMError):
    """The LLM can't be used at all (e.g. Hermes's plugin trust policy denied the call).

    Unlike a transient ``LLMError``, retrying every turn won't help; callers disable or fall back.
    """
