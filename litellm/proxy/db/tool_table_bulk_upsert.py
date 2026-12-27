import uuid
from collections.abc import Iterator, Mapping, Sequence
from typing import Final

from litellm.constants import POSTGRES_MAX_BIND_PARAMETERS
from litellm.proxy._types import ToolDiscoveryQueueItem

_ROWS_PER_UPSERT: Final = POSTGRES_MAX_BIND_PARAMETERS // 10


def tool_upsert_chunks(items: Sequence[ToolDiscoveryQueueItem]) -> Iterator[Sequence[ToolDiscoveryQueueItem]]:
    for start in range(0, len(items), _ROWS_PER_UPSERT):
        yield items[start : start + _ROWS_PER_UPSERT]


def tool_discovery_rows(items: Sequence[ToolDiscoveryQueueItem]) -> tuple[Mapping[str, object], ...]:
    return tuple(
        {
            "tool_id": str(uuid.uuid4()),
            "tool_name": item.get("tool_name", ""),
            "origin": item.get("origin") or "user_defined",
            "call_count": item.get("call_count", 1),
            "created_by": item.get("created_by") or "system",
            "key_hash": item.get("key_hash"),
            "team_id": item.get("team_id"),
            "key_alias": item.get("key_alias"),
            "user_agent": item.get("user_agent"),
        }
        for item in items
    )
