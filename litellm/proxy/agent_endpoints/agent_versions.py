# interface-ok: the history contract every admin agent writer shares
"""Every admin write to an agent raises its version and records a snapshot in the same transaction."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import timedelta
from types import MappingProxyType
from typing import Final, Protocol, TypeVar

from fastapi import HTTPException
from pydantic import ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy.agent_endpoints.agent_redaction import redact_agent_secrets
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.types.agents import AgentResponse

SNAPSHOT_INCLUDE: Final[Mapping[str, object]] = MappingProxyType({"object_permission": True, "identity": True})
WRITE_BUDGET: Final = timedelta(seconds=60)
STALE_DETAIL: Final = "Agent changed since it was loaded, reload it and retry"
RACED_DETAIL: Final = "Agent changed while saving, retry the request"
HISTORY_DETAIL: Final = "Failed to write the agent version history, nothing was saved"
_RESOURCE_TYPE: Final = "agent"
_NOT_CONFIGURATION: Final = (
    "spend",
    "version",
    "created_at",
    "updated_at",
    "keys",
    "jwt_auth_configured",
    "search_score",
)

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
    pass


class AgentHistoryWriteError(Exception):
    pass


def from_newer_release(error: ValidationError) -> bool:
    """The row names an identity provider a newer release added, which the mixed-release limitation covers."""
    return all(detail["loc"][:2] == ("identity", "provider") for detail in error.errors())


def _agent_config(stored: AgentResponse) -> str:
    agent: Final = redact_agent_secrets(stored)
    headers: Final = (
        None if agent.static_headers is None else {name: REDACTED_BY_LITELM_STRING for name in agent.static_headers}
    )
    return safe_dumps(
        agent.model_copy(update={"static_headers": headers}).model_dump(
            mode="json",
            exclude={**dict.fromkeys(_NOT_CONFIGURATION, True), "identity": {"last_authenticated_at"}},
        )
    )


def deployed_snapshot(row: VersionedAgentRow, created_by: str) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "resource_type": _RESOURCE_TYPE,
            "resource_id": row.agent_id,
            "version": row.version,
            "kind": "deployed",
            "config": _agent_config(AgentResponse.model_validate(row.model_dump())),
            "created_by": created_by,
        }
    )


def write_snapshots(
    read: VersionedAgentRow, written: VersionedAgentRow, created_by: str
) -> tuple[Mapping[str, object], ...]:
    """Written at version 1 means nothing was written since the read, so a pre-versioning agent's read is version 0."""
    first: Final = (deployed_snapshot(read, created_by),) if written.version == 1 else ()
    return (*first, deployed_snapshot(written, created_by))


def tombstone(deleted: VersionedAgentRow, deleted_by: str) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "resource_type": _RESOURCE_TYPE,
            "resource_id": deleted.agent_id,
            "version": deleted.version + 1,
            "kind": "tombstone",
            "created_by": deleted_by,
        }
    )


async def record_snapshots(table: ResourceVersionTable, snapshots: Sequence[Mapping[str, object]]) -> None:
    """An outage keeps its own error, so callers map it as they map any other outage."""
    if not snapshots:
        return
    try:
        await table.create_many(data=[dict(snapshot) for snapshot in snapshots])
    except Exception as e:
        if PrismaDBExceptionHandler.is_database_infrastructure_error(e):
            raise
        raise AgentHistoryWriteError(HISTORY_DETAIL) from e


async def retry_once_on_conflict(attempt: Callable[[], Awaitable[T]], client_version: int | None) -> T:
    """A client-sent version is never retried: the client's form is stale and only a reload fixes it."""
    try:
        return await attempt()
    except AgentVersionConflict as conflict:
        verbose_proxy_logger.warning("agent write conflict: %s", conflict)
        if client_version is not None:
            raise HTTPException(status_code=409, detail=STALE_DETAIL) from conflict
    try:
        return await attempt()
    except AgentVersionConflict as conflict:
        verbose_proxy_logger.warning("agent write conflict after a re-read: %s", conflict)
        raise HTTPException(status_code=409, detail=RACED_DETAIL) from conflict
