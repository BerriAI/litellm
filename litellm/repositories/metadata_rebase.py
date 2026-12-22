import json
from collections.abc import Mapping
from typing import Final, Literal, TypeAlias

from pydantic import TypeAdapter, ValidationError

from litellm.repositories.budget_limits_repository import BudgetLimitsTransaction

MetadataTable: TypeAlias = Literal["LiteLLM_VerificationToken", "LiteLLM_TeamTable"]

_LOCKED_METADATA_SQL: Final[Mapping[MetadataTable, str]] = {
    "LiteLLM_VerificationToken": 'SELECT metadata FROM "LiteLLM_VerificationToken" WHERE token = $1::text FOR UPDATE',
    "LiteLLM_TeamTable": 'SELECT metadata FROM "LiteLLM_TeamTable" WHERE team_id = $1::text FOR UPDATE',
}
_METADATA: Final = TypeAdapter(dict[str, object])


def _metadata_object(value: object) -> Mapping[str, object] | None:
    try:
        return _METADATA.validate_json(value) if isinstance(value, str) else _METADATA.validate_python(value)
    except ValidationError:
        return None


def _same_json(left: object, right: object) -> bool:
    """Python calls 1, 1.0 and True equal, but they are different JSON values."""
    return json.dumps(left, sort_keys=True, default=str) == json.dumps(right, sort_keys=True, default=str)


def without_unchanged_metadata(original: object, data: Mapping[str, object]) -> Mapping[str, object]:
    if "metadata" not in data or data["metadata"] is None:
        return data
    if not _same_json(_metadata_object(data["metadata"]), _metadata_object(original) or {}):
        return data
    return {key: value for key, value in data.items() if key != "metadata"}


async def lock_metadata(
    transaction: BudgetLimitsTransaction, table: MetadataTable, row_id: str
) -> Mapping[str, object] | None:
    rows: Final = await transaction.query_raw(_LOCKED_METADATA_SQL[table], row_id)
    return (_metadata_object(rows[0]["metadata"]) or {}) if rows else None


async def rebase_metadata_update(
    transaction: BudgetLimitsTransaction,
    table: MetadataTable,
    row_id: str,
    original: object,
    data: Mapping[str, object],
) -> Mapping[str, object]:
    """Lock the row and carry only the metadata keys this update changed since ``original`` onto what is stored now."""
    settled: Final = without_unchanged_metadata(original, data)
    requested: Final = _metadata_object(settled.get("metadata"))
    if requested is None:
        return settled
    current: Final = await lock_metadata(transaction, table, row_id)
    if current is None:
        return settled
    before: Final = _metadata_object(original) or {}
    removed: Final = before.keys() - requested.keys()
    kept: Final = {key: value for key, value in current.items() if key not in removed}
    changed: Final = {
        key: value for key, value in requested.items() if key not in before or not _same_json(before[key], value)
    }
    return {**settled, "metadata": json.dumps({**kept, **changed})}
