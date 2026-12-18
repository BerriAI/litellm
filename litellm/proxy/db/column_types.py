import os
import re
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final

_SPEND_LOGS_BLOCK: Final = re.compile(r"model\s+LiteLLM_SpendLogs\s*\{(.*?)\n\s*\}", re.DOTALL)
_SCALAR_FIELD: Final = re.compile(r"^\s*(\w+)\s+(String|Int|Float|DateTime|Boolean)(\?)?(?=\s|$)", re.MULTILINE)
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


def _spend_log_scalar_columns(schema_path: Path) -> Mapping[str, tuple[str, bool]]:
    block: Final = _SPEND_LOGS_BLOCK.search(schema_path.read_text(encoding="utf-8"))
    if block is None:
        raise RuntimeError(f"model LiteLLM_SpendLogs not found in {schema_path}")
    return MappingProxyType(
        {field.group(1): (field.group(2), field.group(3) == "?") for field in _SCALAR_FIELD.finditer(block.group(1))}
    )


def load_spend_log_scalar_columns(
    candidates: Iterable[Path] | None = None,
) -> Mapping[str, tuple[str, bool]]:
    paths: Final = _schema_candidates() if candidates is None else candidates
    for path in paths:
        try:
            if path.is_file():
                return _spend_log_scalar_columns(path)
        except OSError:
            continue
    return FALLBACK_SPEND_LOG_COLUMNS


_SPEND_LOG_COLUMNS: Final = load_spend_log_scalar_columns()


def _is_container(value: object) -> bool:
    return not isinstance(value, _STRING_OR_BYTES) and isinstance(value, _CONTAINER_TYPES)


def conform_spend_log_columns(row: Mapping[str, object]) -> Mapping[str, object]:
    replacements: Final = {
        column: None if optional else _EMPTY_BY_TYPE[column_type]
        for column, (column_type, optional) in _SPEND_LOG_COLUMNS.items()
        if _is_container(row.get(column))
    }
    return {**row, **replacements} if replacements else row
