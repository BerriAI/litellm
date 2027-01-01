"""
Which model rows the router already serves, so a reconcile only does work for the rows that changed.

A reload reads every row of ``LiteLLM_ProxyModelTable``. Decrypting, validating and comparing each
one on the event loop is what made a one-model change cost as much as loading them all.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from litellm.secret_managers.main import get_secret
from litellm.types.router import holds_secret_pointer


@dataclass(frozen=True, slots=True)
class _ServedRow:
    secret_references: tuple[str, ...]
    fingerprint: bytes


def secret_reference(key: str, value: object) -> str | None:
    """The ``os.environ/`` reference a loader expands for this param, or None when it stays as written."""
    if isinstance(value, str) and value.startswith("os.environ/") and not holds_secret_pointer(key):
        return value
    return None


def _digest(value: object) -> bytes:
    return hashlib.sha256(repr(value).encode()).digest()


def db_row_digest(row: object, context: tuple[object, ...]) -> bytes:
    """The row as read, so taken before loading it writes its decrypted params back into it. ``context``
    is whatever else decides what the row loads as."""
    columns: Final = ("model_name", "litellm_params", "model_info", "blocked")
    audit: Final = ("created_at", "updated_at", "created_by", "updated_by")
    return _digest((context, tuple(getattr(row, name, None) for name in columns + audit)))


def _fingerprint(row_digest: bytes, secrets: Sequence[object], entry: Mapping[str, object]) -> bytes:
    return _digest((row_digest, tuple(secrets), entry))


class ServedDbRows:
    """Holds a hash per row and never the row, its params or its secrets."""

    def __init__(self) -> None:
        self._rows: dict[str, _ServedRow] = {}

    def is_served(self, model_id: str, row_digest: bytes, entry: Mapping[str, object] | None) -> bool:
        """Whether ``entry``, the router's live one, is still what this same row was loaded as. A
        secret the row points at is read again, so a rotated one is still picked up."""
        served: Final = self._rows.get(model_id)
        return (
            served is not None
            and entry is not None
            and served.fingerprint
            == _fingerprint(row_digest, tuple(get_secret(name) for name in served.secret_references), entry)
        )

    def remember(
        self, model_id: str, row_digest: bytes, secrets: Mapping[str, object], entry: Mapping[str, object] | None
    ) -> None:
        """``secrets`` maps each reference the row holds to the value it was loaded with."""
        if entry is not None:
            self._rows[model_id] = _ServedRow(
                secret_references=tuple(secrets),
                fingerprint=_fingerprint(row_digest, tuple(secrets.values()), entry),
            )

    def keep_only(self, model_ids: frozenset[str]) -> None:
        self._rows = {model_id: served for model_id, served in self._rows.items() if model_id in model_ids}
