from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.repositories.rust_database import utc

_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)

_COLUMNS: Final[tuple[str, ...]] = (
    "request_id",
    "call_type",
    "api_key",
    "spend",
    "total_tokens",
    "prompt_tokens",
    "completion_tokens",
    "startTime",
    "endTime",
    "request_duration_ms",
    "completionStartTime",
    "model",
    "model_id",
    "model_group",
    "custom_llm_provider",
    "api_base",
    "user",
    "metadata",
    "cache_hit",
    "cache_key",
    "request_tags",
    "team_id",
    "organization_id",
    "end_user",
    "requester_ip_address",
    "messages",
    "response",
    "session_id",
    "status",
    "mcp_namespaced_tool_name",
    "billing_agent_id",
    "agent_id",
    "proxy_server_request",
    "litellm_call_id",
    "created_at",
    "updated_at",
)
_INT_COLUMNS: Final = frozenset({"total_tokens", "prompt_tokens", "completion_tokens", "request_duration_ms"})
_JSON_COLUMNS: Final = frozenset({"metadata", "request_tags", "messages", "response", "proxy_server_request"})


class RejectedSpendLogRow(ValueError):
    """A row the raw insert cannot encode, so it is isolated like a row Postgres refuses."""


def _json_value(column: str, value: object, *, prisma_scalars: bool) -> object:
    if prisma_scalars and isinstance(value, float) and column in _INT_COLUMNS and -(1 << 31) <= value < (1 << 31):
        return int(value)
    if isinstance(value, datetime):
        return (utc(value) if prisma_scalars else value).isoformat()
    if column not in _JSON_COLUMNS or not isinstance(value, str):
        return value
    try:
        return _JSON.validate_json(value)
    except ValidationError as error:
        raise RejectedSpendLogRow(f"Spend log column {column} is not valid JSON") from error


_DEFAULTS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "api_key": "",
        "spend": 0.0,
        "total_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "model": "",
        "model_id": "",
        "model_group": "",
        "custom_llm_provider": "",
        "api_base": "",
        "user": "",
        "metadata": "{}",
        "cache_hit": "",
        "cache_key": "",
        "request_tags": "[]",
        "messages": "{}",
        "response": "{}",
        "proxy_server_request": "{}",
    }
)


def _fields(row: Mapping[str, object], *, prisma_scalars: bool) -> Mapping[str, object]:
    if not frozenset(row).issubset(_COLUMNS):
        raise RejectedSpendLogRow("Spend log insert requires matching known columns")
    return {key: _json_value(key, value, prisma_scalars=prisma_scalars) for key, value in row.items()}


def encode_cost_update(row: Mapping[str, object]) -> str:
    fields: Final = {field: value for field, value in row.items() if field != "request_id"}
    return safe_dumps(
        {"updated_at": datetime.now(timezone.utc).isoformat(), **_fields(fields, prisma_scalars=True)},
        non_finite_as_null=True,
    )


def encode_spend_logs(rows: Sequence[Mapping[str, object]], *, legacy: bool = False) -> str:
    if not rows:
        raise ValueError("Spend log insert requires at least one row")
    fields: Final = frozenset(rows[0]) | {"created_at", "updated_at"}
    if not legacy and any(frozenset(row) | {"created_at", "updated_at"} != fields for row in rows):
        raise RejectedSpendLogRow("Spend log insert requires matching known columns")
    now: Final = datetime.now(timezone.utc).isoformat()
    return safe_dumps(
        tuple(
            {"created_at": now, "updated_at": now, **_fields({**_DEFAULTS, **row}, prisma_scalars=legacy)}
            for row in rows
        ),
        non_finite_as_null=True,
    )
