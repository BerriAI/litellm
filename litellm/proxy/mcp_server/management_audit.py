from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from litellm.proxy.mcp_server.management_views import management_origin
from litellm.repositories.table_repositories import AuditLogRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AuditLog

    from litellm.proxy.utils import PrismaClient

MCP_AUDIT_SERVER_TABLE: Final = "LiteLLM_MCPServerTable"
MCP_AUDIT_TOOLSET_TABLE: Final = "LiteLLM_MCPToolsetTable"


class MCPAuditTransition(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    approval_status: Literal["active", "approved", "pending_review", "rejected"] | None = None
    transport: Literal["http", "sse", "stdio"] | None = None
    server_name: str | None = None
    alias: str | None = None
    description: str | None = None
    origin: str | None = None
    allowed_tools: tuple[str, ...] | None = None
    timeout: float | None = None
    rpm: int | None = None
    max_concurrent_requests: int | None = None
    available_on_public_internet: bool | None = None
    allow_all_keys: bool | None = None

    @field_validator("origin")
    @classmethod
    def _safe_origin(cls, value: str | None) -> str | None:
        return management_origin(value)


class MCPAuditEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    updated_at: datetime
    actor: str
    effective_subject: str
    table_name: str
    object_id: str
    action: Literal["created", "updated", "deleted"]
    outcome: Literal["committed"] = "committed"
    changed_fields: tuple[str, ...] = ()
    before: MCPAuditTransition | None = None
    after: MCPAuditTransition | None = None


class MCPAuditPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    events: tuple[MCPAuditEvent, ...]
    total: int


class MCPAuditPrincipal(BaseModel):
    model_config = ConfigDict(frozen=True)

    actor: str
    subject: str


def _transition(value: object) -> MCPAuditTransition | None:
    try:
        parsed: Final = (
            MCPAuditTransition.model_validate_json(value)
            if isinstance(value, str)
            else MCPAuditTransition.model_validate(value)
        )
    except ValidationError:
        return None
    return parsed


def changed_audit_fields(
    before: MCPAuditTransition | None, after: MCPAuditTransition | None
) -> tuple[str, ...]:
    previous: Final[Mapping[str, object]] = before.model_dump(exclude_none=True) if before is not None else {}
    current: Final[Mapping[str, object]] = after.model_dump(exclude_none=True) if after is not None else {}
    return tuple(field for field in MCPAuditTransition.model_fields if previous.get(field) != current.get(field))


def _changed_values(snapshot: MCPAuditTransition | None, fields: tuple[str, ...]) -> MCPAuditTransition | None:
    if snapshot is None or not fields:
        return None
    return MCPAuditTransition.model_validate(_changed_snapshot(snapshot, fields))


def _changed_snapshot(snapshot: MCPAuditTransition, fields: tuple[str, ...]) -> Mapping[str, object]:
    values: Final[Mapping[str, object]] = snapshot.model_dump()
    return MappingProxyType({field: values[field] for field in fields if field in values})


def _event(row: "LiteLLM_AuditLog") -> MCPAuditEvent:
    before: Final = _transition(row.before_value)
    after: Final = _transition(row.updated_values)
    changed: Final = changed_audit_fields(before, after)
    return MCPAuditEvent(
        id=row.id,
        updated_at=row.updated_at,
        actor=row.changed_by,
        effective_subject=_effective_subject(row.updated_values)
        or _effective_subject(row.before_value)
        or row.changed_by,
        table_name=row.table_name,
        object_id=row.object_id,
        action="created" if row.action == "created" else "deleted" if row.action == "deleted" else "updated",
        before=_changed_values(before, changed),
        after=_changed_values(after, changed),
        changed_fields=changed,
    )


def _effective_subject(value: object) -> str | None:
    try:
        record: Final = (
            _AuditStoredValue.model_validate_json(value)
            if isinstance(value, str)
            else _AuditStoredValue.model_validate(value)
        )
    except ValidationError:
        return None
    return record.effective_subject


class _AuditStoredValue(MCPAuditTransition):
    effective_subject: str | None = None


def audit_snapshot(snapshot: MCPAuditTransition, principal: MCPAuditPrincipal, fields: tuple[str, ...]) -> str:
    value: Final = _AuditStoredValue(effective_subject=principal.subject)
    return value.model_copy(update=_changed_snapshot(snapshot, fields)).model_dump_json(exclude_none=True)


async def list_mcp_audit_events(prisma: "PrismaClient", *, limit: int, offset: int) -> MCPAuditPage:
    table: Final = AuditLogRepository(prisma, use_writer=True).table
    where: Final = {
        "table_name": {"in": [MCP_AUDIT_SERVER_TABLE, MCP_AUDIT_TOOLSET_TABLE]},
        "action": {"in": ["created", "updated", "deleted"]},
    }
    rows: Final = await table.find_many(
        where=where, take=limit, skip=offset, order=[{"updated_at": "desc"}, {"id": "desc"}]
    )
    return MCPAuditPage(events=tuple(_event(row) for row in rows), total=await table.count(where=where))


async def get_mcp_audit_event(prisma: "PrismaClient", event_id: str) -> MCPAuditEvent | None:
    table: Final = AuditLogRepository(prisma, use_writer=True).table
    row: Final = await table.find_first(
        where={
            "id": event_id,
            "table_name": {"in": [MCP_AUDIT_SERVER_TABLE, MCP_AUDIT_TOOLSET_TABLE]},
            "action": {"in": ["created", "updated", "deleted"]},
        }
    )
    return _event(row) if row is not None else None
