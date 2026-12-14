"""
Every admin write to an agent raises its version and records a snapshot of the written row in the same
transaction, so the history holds every version from an agent's first snapshot to its live one.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import timedelta
from types import MappingProxyType
from typing import Final, Protocol, TypeVar

from fastapi import HTTPException
from pydantic import ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type
from litellm.types.agents import AgentResponse

SNAPSHOT_INCLUDE: Final[Mapping[str, object]] = MappingProxyType({"object_permission": True, "identity": True})
WRITE_BUDGET: Final = timedelta(seconds=60)
STALE_DETAIL: Final = "Agent changed since it was loaded, reload it and retry"
RACED_DETAIL: Final = "Agent changed while saving, retry the request"
HISTORY_DETAIL: Final = "Failed to write the agent version history, nothing was saved"
_RESOURCE_TYPE: Final = "agent"

T = TypeVar("T")


class VersionedAgentRow(Protocol):
    @property
    def agent_id(self) -> str: ...

    @property
    def version(self) -> int: ...

    def model_dump(self) -> Mapping[str, object]: ...


class ResourceVersionTable(Protocol):
    async def create_many(self, data: Sequence[Mapping[str, object]]) -> int: ...


class AgentVersionConflict(Exception):
    def __init__(self, agent_id: str, expected: int, written: int) -> None:
        super().__init__(f"agent {agent_id} was written at version {written}, expected {expected + 1}")


class AgentHistoryWriteError(Exception):
    pass


def _agent_config(stored: AgentResponse) -> str:
    from litellm.proxy.agent_endpoints.endpoints import (
        _redact_sensitive_agent_fields,  # pyright: ignore[reportPrivateUsage]  # the admin GET's own redaction; endpoints imports this module
    )

    agent: Final = _redact_sensitive_agent_fields((stored,), is_admin=True, request_base_url="")[0]
    headers: Final = (
        None if agent.static_headers is None else {name: REDACTED_BY_LITELM_STRING for name in agent.static_headers}
    )
    return safe_dumps(
        agent.model_copy(update={"static_headers": headers}).model_dump(
            mode="json",
            exclude={
                "spend": True,
                "version": True,
                "created_at": True,
                "updated_at": True,
                "keys": True,
                "jwt_auth_configured": True,
                "search_score": True,
                "identity": {"last_authenticated_at"},
            },
        )
    )


def deployed_snapshot(row: VersionedAgentRow, created_by: str) -> tuple[Mapping[str, object], ...]:
    """Empty for a row this release cannot read, such as one bound by a newer release's identity provider."""
    try:
        stored: Final = AgentResponse.model_validate(row.model_dump())
    except ValidationError:
        verbose_proxy_logger.warning("agent %s version %s has no snapshot: unreadable here", row.agent_id, row.version)
        return ()
    snapshot: Final = MappingProxyType(
        {
            "resource_type": _RESOURCE_TYPE,
            "resource_id": row.agent_id,
            "version": row.version,
            "kind": "deployed",
            "config": _agent_config(stored),
            "created_by": created_by,
        }
    )
    return (snapshot,)


def write_snapshots(
    read: VersionedAgentRow, written: VersionedAgentRow, created_by: str
) -> tuple[Mapping[str, object], ...]:
    """Written at version 1 means nothing was written since the read, so a pre-versioning agent's read is version 0."""
    first: Final = deployed_snapshot(read, created_by) if written.version == 1 else ()
    return (*first, *deployed_snapshot(written, created_by))


def delete_snapshots(deleted: VersionedAgentRow, deleted_by: str) -> tuple[Mapping[str, object], ...]:
    first: Final = deployed_snapshot(deleted, deleted_by) if deleted.version == 0 else ()
    tombstone: Final = MappingProxyType(
        {
            "resource_type": _RESOURCE_TYPE,
            "resource_id": deleted.agent_id,
            "version": deleted.version + 1,
            "kind": "tombstone",
            "created_by": deleted_by,
        }
    )
    return (*first, tombstone)


async def record_snapshots(table: ResourceVersionTable, snapshots: Sequence[Mapping[str, object]]) -> None:
    if not snapshots:
        return
    try:
        await table.create_many(data=[dict(snapshot) for snapshot in snapshots])
    except Exception as e:
        raise AgentHistoryWriteError(HISTORY_DETAIL) from e


def check_version(agent_id: str, expected: int, written: VersionedAgentRow, written_by: str) -> None:
    if written.version != expected + 1:
        raise AgentVersionConflict(agent_id, expected, written.version)
    verbose_proxy_logger.info("agent %s version %s -> %s by %s", agent_id, expected, written.version, written_by)


async def retry_once_on_conflict(
    attempt: Callable[[], Awaitable[T]],
    client_version: int | None,
    before_refusal: Callable[[], Awaitable[None]],
) -> T:
    """A client-sent version is never retried: the client's form is stale and only a reload fixes it.
    ``before_refusal`` runs before a 409 so the reload the 409 asks for serves the stored version."""
    try:
        return await attempt()
    except AgentVersionConflict as conflict:
        verbose_proxy_logger.warning("agent write conflict: %s", conflict)
        if client_version is not None:
            await before_refusal()
            raise HTTPException(status_code=409, detail=STALE_DETAIL) from conflict
    try:
        return await attempt()
    except AgentVersionConflict as conflict:
        verbose_proxy_logger.warning("agent write conflict after a re-read: %s", conflict)
        await before_refusal()
        raise HTTPException(status_code=409, detail=RACED_DETAIL) from conflict


async def publish_agent_change() -> None:
    await publish_config_change_for_object_type("litellm_agentstable")
