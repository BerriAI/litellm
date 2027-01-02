import json
import logging
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Final
from uuid import NAMESPACE_OID, uuid5

_SPEND_LOGS_BLOCK: Final = re.compile(r"^[ \t]*model\s+LiteLLM_SpendLogs\s*\{(.*?)\n\s*\}", re.MULTILINE | re.DOTALL)
_SCALAR_FIELD: Final = re.compile(r"^\s*(\w+)\s+(String|Int|Float|DateTime|Boolean)(\?)?(?=\s|$)", re.MULTILINE)
_DATETIME_TEXT: Final = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:(?:[0-5][0-9]|60)(?:\.[0-9]+)?"
    r"(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)
_MODULE_SCHEMA_PATH: Final = Path(__file__).resolve().parent.parent / "schema.prisma"
_APP_SCHEMA_PATH: Final = Path("/app/schema.prisma")
_EPOCH_UTC: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)
_EMPTY_BY_TYPE: Final[Mapping[str, object]] = MappingProxyType(
    {
        "String": "",
        "Int": 0,
        "Float": 0,
        "Boolean": False,
        "DateTime": _EPOCH_UTC,
    }
)
_STRING_OR_BYTES: Final = (str, bytes, bytearray)
_CONTAINER_TYPES: Final = (Mapping, Sequence, AbstractSet)
FALLBACK_SPEND_LOG_COLUMNS: Final[Mapping[str, tuple[str, bool]]] = MappingProxyType(
    {
        "request_id": ("String", False),
        "call_type": ("String", False),
        "api_key": ("String", False),
        "spend": ("Float", False),
        "total_tokens": ("Int", False),
        "prompt_tokens": ("Int", False),
        "completion_tokens": ("Int", False),
        "startTime": ("DateTime", False),
        "endTime": ("DateTime", False),
        "request_duration_ms": ("Int", True),
        "completionStartTime": ("DateTime", True),
        "model": ("String", False),
        "model_id": ("String", True),
        "model_group": ("String", True),
        "custom_llm_provider": ("String", True),
        "api_base": ("String", True),
        "user": ("String", True),
        "cache_hit": ("String", True),
        "cache_key": ("String", True),
        "team_id": ("String", True),
        "organization_id": ("String", True),
        "end_user": ("String", True),
        "requester_ip_address": ("String", True),
        "session_id": ("String", True),
        "status": ("String", True),
        "mcp_namespaced_tool_name": ("String", True),
        "billing_agent_id": ("String", True),
        "agent_id": ("String", True),
        "litellm_call_id": ("String", True),
        "created_at": ("DateTime", False),
        "updated_at": ("DateTime", False),
    }
)


def _schema_candidates() -> tuple[Path, ...]:
    env_path: Final = os.environ.get("PRISMA_SCHEMA_PATH")
    return (
        *((Path(env_path),) if env_path else ()),
        _MODULE_SCHEMA_PATH,
        _APP_SCHEMA_PATH,
    )


def _spend_log_scalar_columns(schema_path: Path) -> Mapping[str, tuple[str, bool]] | None:
    block: Final = _SPEND_LOGS_BLOCK.search(schema_path.read_text(encoding="utf-8"))
    if block is None:
        return None
    return MappingProxyType(
        {field.group(1): (field.group(2), field.group(3) == "?") for field in _SCALAR_FIELD.finditer(block.group(1))}
    )


def load_spend_log_scalar_columns(
    candidates: Iterable[Path] | None = None,
) -> Mapping[str, tuple[str, bool]]:
    paths: Final = _schema_candidates() if candidates is None else candidates
    for path in paths:
        try:
            if path.is_file() and (columns := _spend_log_scalar_columns(path)) is not None:
                return columns
        except OSError:
            continue
    logging.getLogger(__name__).warning("No LiteLLM_SpendLogs schema found; using fallback spend-log columns")
    return FALLBACK_SPEND_LOG_COLUMNS


_SPEND_LOG_COLUMNS: Final = load_spend_log_scalar_columns()
_SPEND_LOG_COLUMN_ITEMS: Final = tuple(_SPEND_LOG_COLUMNS.items())
_NON_CONTAINER_EXACT_TYPES: Final[frozenset[type]] = frozenset(
    (str, bytes, bytearray, int, float, bool, datetime, type(None))
)
_CONTAINER_EXACT_TYPES: Final[frozenset[type]] = frozenset((dict, list, tuple, set, frozenset))
_INT32_MIN: Final = -(1 << 31)
_INT32_MAX: Final = 1 << 31
_INT64_MIN: Final = -(2**63)
_INT64_MAX: Final = 2**63


def _matches_int_type(value: object, vt: type) -> bool:
    if vt is int and isinstance(value, int):
        return _INT32_MIN <= value < _INT32_MAX
    if vt is float and isinstance(value, float):
        return _INT32_MIN <= value < _INT32_MAX
    if vt is bool or isinstance(value, bool):
        return False
    return isinstance(value, (int, float)) and _INT32_MIN <= value < _INT32_MAX


def _matches_float_type(value: object, vt: type) -> bool:
    if vt is float and isinstance(value, float):
        return isfinite(value)
    if vt is int and isinstance(value, int):
        return _INT64_MIN <= value < _INT64_MAX
    if vt is bool or isinstance(value, bool):
        return False
    return isfinite(value) if isinstance(value, float) else isinstance(value, int) and _INT64_MIN <= value < _INT64_MAX


def _matches_datetime_type(value: object, vt: type) -> bool:
    if vt is datetime or isinstance(value, datetime):
        return True
    if not isinstance(value, str) or _DATETIME_TEXT.fullmatch(value) is None:
        return False
    try:
        datetime.fromisoformat(value[:16])
    except ValueError:
        return False
    return True


def _matches_scalar_type(value: object, column_type: str, optional: bool, containers_only: bool) -> bool:
    vt: Final = type(value)
    if containers_only:
        if vt in _NON_CONTAINER_EXACT_TYPES:
            return True
        if vt in _CONTAINER_EXACT_TYPES:
            return False
        return not _is_container(value)
    if value is None:
        return optional
    if column_type == "String":
        return vt is str or isinstance(value, str)
    if column_type == "Int":
        return _matches_int_type(value, vt)
    if column_type == "Float":
        return _matches_float_type(value, vt)
    if column_type == "DateTime":
        return _matches_datetime_type(value, vt)
    if column_type == "Boolean":
        return vt is bool or isinstance(value, bool)
    return False


def _as_text(value: object) -> str:
    return value.isoformat() if isinstance(value, datetime) else str(value)


def _is_container(value: object) -> bool:
    vt: Final = type(value)
    if vt in _NON_CONTAINER_EXACT_TYPES:
        return False
    if vt in _CONTAINER_EXACT_TYPES:
        return True
    return not isinstance(value, _STRING_OR_BYTES) and isinstance(value, _CONTAINER_TYPES)


def _canonical_row_text(row: Mapping[str, object]) -> str:
    """Text that is the same before and after a Redis round trip; JSON turns every key into a string first."""
    return json.dumps(json.loads(json.dumps(dict(row), default=_as_text)), sort_keys=True)


def _has_container_column(row: Mapping[str, object]) -> bool:
    for column, _ in _SPEND_LOG_COLUMN_ITEMS:
        if column not in row:
            continue
        value = row[column]
        vt = type(value)
        if vt in _NON_CONTAINER_EXACT_TYPES:
            continue
        if vt in _CONTAINER_EXACT_TYPES or _is_container(value):
            return True
    return False


def _has_mismatched_column(row: Mapping[str, object]) -> bool:
    for column, (column_type, optional) in _SPEND_LOG_COLUMN_ITEMS:
        if column in row and not _matches_scalar_type(row[column], column_type, optional, False):
            return True
    return False


def conform_spend_log_columns(row: Mapping[str, object], *, containers_only: bool = False) -> Mapping[str, object]:
    if containers_only:
        if not _has_container_column(row):
            return row
        container_replacements: Final = {
            column: None if optional else _EMPTY_BY_TYPE[column_type]
            for column, (column_type, optional) in _SPEND_LOG_COLUMN_ITEMS
            if column in row and _is_container(row[column])
        }
        return {**row, **container_replacements}

    if not _has_mismatched_column(row):
        return row
    replacements: Final = {
        column: None if optional else _EMPTY_BY_TYPE[column_type]
        for column, (column_type, optional) in _SPEND_LOG_COLUMN_ITEMS
        if column in row and not _matches_scalar_type(row[column], column_type, optional, False)
    }
    if "request_id" in replacements:
        return {
            **row,
            **replacements,
            "request_id": f"recovered-{uuid5(NAMESPACE_OID, _canonical_row_text(row))}",
        }
    return {**row, **replacements}
