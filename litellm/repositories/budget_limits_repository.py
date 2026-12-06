import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, TypeVar

from pydantic import TypeAdapter, ValidationError

from litellm.models.team import BudgetLimitEntry
from litellm.proxy.common_utils.timezone_utils import get_budget_reset_time

BudgetLimitsTable: TypeAlias = Literal[
    "LiteLLM_VerificationToken", "LiteLLM_TeamTable", "LiteLLM_UserTable", "LiteLLM_BudgetTable"
]

_ID_COLUMNS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "LiteLLM_VerificationToken": "token",
        "LiteLLM_TeamTable": "team_id",
        "LiteLLM_UserTable": "user_id",
        "LiteLLM_BudgetTable": "budget_id",
    }
)
_WINDOWS: Final[TypeAdapter[tuple[Mapping[str, object], ...] | None]] = TypeAdapter(
    tuple[Mapping[str, object], ...] | None
)


class BudgetLimitsTransaction(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...

    async def execute_raw(self, query: str, *args: object) -> int: ...


async def compare_and_swap_budget_limits(
    transaction: BudgetLimitsTransaction,
    table: str,
    row_id: str,
    expected_json: str,
    updated_json: str,
) -> bool:
    query: Final = (
        f"UPDATE \"{table}\" SET budget_limits = $3::text::jsonb, updated_at = (NOW() AT TIME ZONE 'UTC')"
        f' WHERE "{_ID_COLUMNS[table]}" = $1::text'
        " AND COALESCE(budget_limits::jsonb, 'null'::jsonb) = $2::text::jsonb"
    )
    return await transaction.execute_raw(query, row_id, expected_json, updated_json) == 1


async def lock_budget_limits(
    transaction: BudgetLimitsTransaction, table: BudgetLimitsTable, row_id: str
) -> tuple[Mapping[str, object], ...] | None:
    rows: Final = await transaction.query_raw(
        f'SELECT budget_limits FROM "{table}" WHERE "{_ID_COLUMNS[table]}" = $1::text FOR UPDATE', row_id
    )
    if not rows:
        return None
    raw: Final = rows[0]["budget_limits"]
    return (_WINDOWS.validate_json(raw) if isinstance(raw, str) else _WINDOWS.validate_python(raw)) or ()


def _rebase_window(
    window: Mapping[str, object],
    original: Mapping[str, BudgetLimitEntry | Mapping[str, object]],
    current: Mapping[str, Mapping[str, object]],
) -> Mapping[str, object]:
    duration: Final = str(window["budget_duration"])
    original_window: Final = original.get(duration)
    current_window: Final = current.get(duration)
    if original_window is None or current_window is None:
        return window
    try:
        before: Final = BudgetLimitEntry.model_validate(original_window)
        after: Final = BudgetLimitEntry.model_validate(current_window)
    except ValidationError:
        return window
    if after.reset_at is None or (before.reset_at == after.reset_at and before.window_start == after.window_start):
        return window
    if before.model_dump(exclude={"reset_at", "window_start"}) != after.model_dump(
        exclude={"reset_at", "window_start"}
    ):
        return window
    return {
        **{key: value for key, value in window.items() if key not in ("reset_at", "window_start")},
        "reset_at": after.reset_at.isoformat(),
        **({"window_start": after.window_start.isoformat()} if after.window_start is not None else {}),
    }


async def rebase_budget_limits_update(
    transaction: BudgetLimitsTransaction,
    table: BudgetLimitsTable,
    row_id: str,
    original: Sequence[BudgetLimitEntry | Mapping[str, object]] | None,
    data: Mapping[str, object],
) -> Mapping[str, object]:
    """Lock and rebase the payload before the caller writes it in this same transaction."""
    scheduled: Final = await _rebase_budget_duration_update(transaction, table, row_id, data)
    if "budget_limits" not in scheduled:
        return scheduled
    current: Final = await lock_budget_limits(transaction, table, row_id)
    raw: Final = scheduled["budget_limits"]
    requested: Final = _WINDOWS.validate_json(raw) if isinstance(raw, str) else _WINDOWS.validate_python(raw)
    if not requested or current is None:
        return scheduled
    before: Final = MappingProxyType(
        {
            original_duration: window
            for window in original or ()
            if isinstance(
                original_duration := window.budget_duration
                if isinstance(window, BudgetLimitEntry)
                else window.get("budget_duration"),
                str,
            )
        }
    )
    after: Final = MappingProxyType(
        {duration: window for window in current if isinstance(duration := window.get("budget_duration"), str)}
    )
    rebased: Final = tuple(_rebase_window(window, before, after) for window in requested)
    if rebased == requested:
        return scheduled
    return {**scheduled, "budget_limits": json.dumps(rebased)}


async def _rebase_budget_duration_update(
    transaction: BudgetLimitsTransaction,
    table: BudgetLimitsTable,
    row_id: str,
    data: Mapping[str, object],
) -> Mapping[str, object]:
    if "budget_duration" not in data:
        return data
    rows: Final = await transaction.query_raw(
        f'SELECT budget_duration, budget_reset_at FROM "{table}" WHERE "{_ID_COLUMNS[table]}" = $1::text FOR UPDATE',
        row_id,
    )
    current: Final[Mapping[str, object]] = rows[0] if rows else {}
    duration: Final = data["budget_duration"]
    if (
        isinstance(duration, str)
        and duration == current.get("budget_duration")
        and current.get("budget_reset_at") is not None
    ):
        return {key: value for key, value in data.items() if key != "budget_reset_at"}
    return {
        **data,
        "budget_reset_at": get_budget_reset_time(duration) if isinstance(duration, str) else None,
    }


ResetRecordTable: TypeAlias = Literal["LiteLLM_VerificationToken", "LiteLLM_TeamTable", "LiteLLM_UserTable"]


class ResetRecordTransaction(BudgetLimitsTransaction, Protocol):
    @property
    def litellm_verificationtoken(self) -> "TableActions[prisma_models.LiteLLM_VerificationToken]": ...

    @property
    def litellm_usertable(self) -> "TableActions[prisma_models.LiteLLM_UserTable]": ...

    @property
    def litellm_teamtable(self) -> "TableActions[prisma_models.LiteLLM_TeamTable]": ...


_RESET_RECORD_KEY: Final = "litellm_budget_reset"
_LOCK_RESET_RECORD_SQL: Final[Mapping[ResetRecordTable, str]] = MappingProxyType(
    {
        "LiteLLM_VerificationToken": "SELECT metadata->'litellm_budget_reset' AS record FROM \"LiteLLM_VerificationToken\""
        " WHERE token = $1::text FOR UPDATE",
        "LiteLLM_TeamTable": "SELECT metadata->'litellm_budget_reset' AS record FROM \"LiteLLM_TeamTable\""
        " WHERE team_id = $1::text FOR UPDATE",
        "LiteLLM_UserTable": "SELECT metadata->'litellm_budget_reset' AS record FROM \"LiteLLM_UserTable\""
        " WHERE user_id = $1::text FOR UPDATE",
    }
)
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])


def _metadata_object(value: object) -> Mapping[str, object] | None:
    try:
        return _JSON_OBJECT.validate_json(value) if isinstance(value, str) else _JSON_OBJECT.validate_python(value)
    except ValidationError:
        return None


def _stored_record(rows: Sequence[Mapping[str, object]]) -> Mapping[str, object] | None:
    return _metadata_object(rows[0].get("record")) if rows else None


def without_reset_record(data: Mapping[str, object]) -> Mapping[str, object]:
    """The payload with any caller-supplied reset record removed from its JSON-object metadata, for writes that may
    create the row and so have no stored record to keep."""
    requested: Final = data.get("metadata")
    replacement: Final = _metadata_object(requested) if "metadata" in data else None
    if replacement is None or _RESET_RECORD_KEY not in replacement:
        return data
    stripped: Final = {key: value for key, value in replacement.items() if key != _RESET_RECORD_KEY}
    return {**data, "metadata": json.dumps(stripped) if isinstance(requested, str) else stripped}


async def preserve_reset_record(
    transaction: BudgetLimitsTransaction, table: ResetRecordTable, row_id: str, data: Mapping[str, object]
) -> Mapping[str, object]:
    """Keeps the row's budget reset record through a metadata replacement written in this same transaction.

    The row stays locked until the caller's write commits, so a reset can neither land between the read and the
    write nor be overwritten by it, and a caller can never set the record itself. A replacement that is not a JSON
    object is written as given, which drops the record and leaves later late charges billed in full.
    """
    if "metadata" not in data:
        return data
    requested: Final = data["metadata"]
    replacement: Final = _metadata_object(requested)
    if replacement is None:
        return data
    record: Final = _stored_record(await transaction.query_raw(_LOCK_RESET_RECORD_SQL[table], row_id))
    merged: Final = {
        **{key: value for key, value in replacement.items() if key != _RESET_RECORD_KEY},
        **({_RESET_RECORD_KEY: record} if record is not None else {}),
    }
    return {**data, "metadata": json.dumps(merged) if isinstance(requested, str) else merged}


_Written = TypeVar("_Written")


class TransactionSource(Protocol):
    def reset_record_tx(self) -> AbstractAsyncContextManager[ResetRecordTransaction]: ...


async def write_preserving_reset_record(
    prisma_client: TransactionSource,
    table: ResetRecordTable,
    row_id: str,
    data: Mapping[str, object],
    write: Callable[[ResetRecordTransaction, Mapping[str, object]], Awaitable[_Written]],
) -> _Written:
    """Write a key, user, or team metadata replacement in one transaction that keeps the row's reset record."""
    async with prisma_client.reset_record_tx() as transaction:
        return await write(transaction, await preserve_reset_record(transaction, table, row_id, data))


if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.repositories.prisma_protocols import TableActions
