"""
The model rows the router already serves, so a reconcile only does work for the rows that changed.

A reload reads every row of ``LiteLLM_ProxyModelTable``. Decrypting, validating and comparing each
one on the event loop is what made a one-model change cost as much as loading them all.
"""

from collections.abc import Hashable, Mapping
from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Final

from litellm.secret_managers.main import get_secret
from litellm.types.router import holds_secret_pointer


@dataclass(frozen=True, slots=True)
class DbRowSnapshot:
    model_id: str
    model_name: str
    litellm_params: Mapping[str, object]
    model_info: object
    audit: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class _ServedRow:
    row: DbRowSnapshot
    secrets: tuple[tuple[str, object], ...]
    entry: Mapping[str, object]


def secret_reference(key: str, value: object) -> str | None:
    """The ``os.environ/`` reference a loader expands for this param, or None when it stays as written."""
    if isinstance(value, str) and value.startswith("os.environ/") and not holds_secret_pointer(key):
        return value
    return None


def db_row_snapshot(row: object, model_name: str, litellm_params: Mapping[str, object]) -> DbRowSnapshot:
    """The row as read, copied because loading it writes its decrypted params back into it."""
    model_info: Final[object] = getattr(row, "model_info", None)
    return DbRowSnapshot(
        model_id=str(getattr(row, "model_id", None)),
        model_name=model_name,
        litellm_params=dict(litellm_params),
        model_info=copy(model_info),
        audit=tuple(
            getattr(row, name, None) for name in ("blocked", "created_at", "updated_at", "created_by", "updated_by")
        ),
    )


class ServedDbRows:
    def __init__(self) -> None:
        self._context: Hashable = None
        self._rows: dict[str, _ServedRow] = {}

    def for_context(self, context: Hashable) -> "ServedDbRows":
        """These rows, forgotten when what turns a row into a deployment changed since."""
        if context != self._context:
            self._context = context
            self._rows = {}
        return self

    def is_served(self, row: DbRowSnapshot, entry: Mapping[str, object] | None) -> bool:
        """Whether ``entry``, the router's live one, is still what this same row was loaded as. A
        secret the row points at is read again, so a rotated one is still picked up."""
        served: Final = self._rows.get(row.model_id)
        return (
            served is not None
            and served.entry == entry
            and served.row == row
            and all(get_secret(reference) == value for reference, value in served.secrets)
        )

    def remember(
        self, row: DbRowSnapshot, secrets: tuple[tuple[str, object], ...], entry: Mapping[str, object] | None
    ) -> None:
        if entry is not None:
            self._rows[row.model_id] = _ServedRow(row=row, secrets=secrets, entry=deepcopy(entry))

    def keep_only(self, model_ids: frozenset[str]) -> None:
        self._rows = {model_id: served for model_id, served in self._rows.items() if model_id in model_ids}
