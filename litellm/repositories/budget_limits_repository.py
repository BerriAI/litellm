import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from pydantic import TypeAdapter, ValidationError

from litellm.models.team import BudgetLimitEntry
from litellm.proxy.common_utils.timezone_utils import get_budget_reset_time
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions as database_transactions

BudgetLimitsTable: TypeAlias = Literal[
    "LiteLLM_VerificationToken", "LiteLLM_TeamTable", "LiteLLM_UserTable", "LiteLLM_BudgetTable"
]

_WINDOWS: Final[TypeAdapter[tuple[Mapping[str, object], ...] | None]] = TypeAdapter(
    tuple[Mapping[str, object], ...] | None
)


async def compare_and_swap_budget_limits(
    transaction: database_transactions.QueryTransaction,
    table: str,
    row_id: str,
    expected_json: str,
    updated_json: str,
) -> bool:
    if table == "LiteLLM_UserTable":
        return (
            await database_rows.UserRowsRepository(transaction).compare_window_limits(
                row_id, expected_json, updated_json
            )
            == 1
        )
    if table == "LiteLLM_VerificationToken":
        return (
            await database_rows.KeyLookupRowsRepository(transaction).compare_window_limits(
                row_id, expected_json, updated_json
            )
            == 1
        )
    if table == "LiteLLM_TeamTable":
        return (
            await database_rows.TeamRowsRepository(transaction).compare_window_limits(
                row_id, expected_json, updated_json
            )
            == 1
        )
    if table == "LiteLLM_BudgetTable":
        return (
            await database_rows.BudgetRowsRepository(transaction).compare_window_limits(
                row_id, expected_json, updated_json
            )
            == 1
        )
    raise ValueError(f"Unsupported budget table {table}")


async def lock_budget_limits(
    transaction: database_transactions.QueryTransaction, table: BudgetLimitsTable, row_id: str
) -> tuple[Mapping[str, object], ...] | None:
    return decode_window_limits(await _locked_window_settings(transaction, table, row_id))


async def _locked_window_settings(
    transaction: database_transactions.QueryTransaction, table: BudgetLimitsTable, row_id: str
) -> Sequence[Mapping[str, object]]:
    if table == "LiteLLM_VerificationToken":
        return await database_rows.KeyLookupRowsRepository(transaction).lock_key_window_settings(row_id)
    if table == "LiteLLM_TeamTable":
        return await database_rows.TeamRowsRepository(transaction).lock_team_window_settings(row_id)
    if table == "LiteLLM_UserTable":
        return await database_rows.UserRowsRepository(transaction).lock_user_window_settings(row_id)
    if table == "LiteLLM_BudgetTable":
        return await database_rows.BudgetRowsRepository(transaction).lock_budget_window_settings(row_id)
    raise ValueError(f"Unsupported budget table {table}")


def decode_window_limits(rows: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...] | None:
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
    transaction: database_transactions.QueryTransaction,
    table: BudgetLimitsTable,
    row_id: str,
    original: Sequence[BudgetLimitEntry | Mapping[str, object]] | None,
    data: Mapping[str, object],
) -> Mapping[str, object]:
    """Lock and rebase the payload before the caller writes it in this same transaction."""
    if "budget_duration" not in data and "budget_limits" not in data:
        return data
    rows: Final = await _locked_window_settings(transaction, table, row_id)
    scheduled: Final = _rebase_budget_duration_update(rows[0] if rows else {}, data)
    if "budget_limits" not in scheduled:
        return scheduled
    current: Final = decode_window_limits(rows)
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


def _rebase_budget_duration_update(
    current: Mapping[str, object],
    data: Mapping[str, object],
) -> Mapping[str, object]:
    if "budget_duration" not in data:
        return data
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
