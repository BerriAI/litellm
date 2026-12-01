from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import MCPApprovalStatus
from litellm.proxy.auth.mcp_rbac import sanitize_server_origin
from litellm.types.mcp import MCPAuth

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

MCP_SERVER_AUDIT_TABLE: Final = "LiteLLM_MCPServerTable"
MCP_TOOLSET_AUDIT_TABLE: Final = "LiteLLM_MCPToolsetTable"

MCP_AUDIT_TABLE_NAMES: Final[frozenset[str]] = frozenset(
    {
        MCP_SERVER_AUDIT_TABLE,
        MCP_TOOLSET_AUDIT_TABLE,
    }
)

_SAFE_AUDIT_SERVER_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "server_id",
        "server_name",
        "alias",
        "description",
        "transport",
        "spec_version",
        "auth_type",
        "allowed_tools",
        "approval_status",
        "review_notes",
        "available_on_public_internet",
        "allow_all_keys",
        "url_origin",
    }
)


class MCPAuditTransition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    from_status: str | None = None
    to_status: str | None = None
    review_notes: str | None = None


class MCPAuditWritePayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    action: Literal["create", "update", "delete"]
    table_name: Literal["LiteLLM_MCPServerTable", "LiteLLM_MCPToolsetTable"] = MCP_SERVER_AUDIT_TABLE
    object_id: str
    changed_by: str
    changed_fields: tuple[str, ...] = ()
    before_value: Mapping[str, object] | None = None
    after_value: Mapping[str, object] | None = None
    transition: MCPAuditTransition | None = None
    outcome: Literal["success"] = "success"
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class MCPAuditLogEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    updated_at: datetime
    changed_by: str
    action: str
    table_name: str
    object_id: str
    changed_fields: tuple[str, ...] = ()
    before_value: Mapping[str, object] | None = None
    after_value: Mapping[str, object] | None = None
    transition: MCPAuditTransition | None = None
    outcome: str = "success"


class MCPAuditListResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    audit_logs: tuple[MCPAuditLogEntry, ...]
    total: int
    page: int
    page_size: int
    total_pages: int


def sanitize_server_for_audit(server: LiteLLM_MCPServerTable | None) -> Mapping[str, object] | None:
    if server is None:
        return None
    raw_transport: Final = server.transport.value
    raw_auth: Final = server.auth_type.value if isinstance(server.auth_type, MCPAuth) else server.auth_type
    raw_status: Final = (
        server.approval_status.value
        if isinstance(server.approval_status, MCPApprovalStatus)
        else server.approval_status
    )
    return {
        "server_id": server.server_id,
        "server_name": server.server_name,
        "alias": server.alias,
        "description": server.description,
        "transport": raw_transport,
        "auth_type": raw_auth,
        "allowed_tools": list(server.allowed_tools),
        "approval_status": raw_status,
        "review_notes": server.review_notes,
        "available_on_public_internet": bool(server.available_on_public_internet),
        "allow_all_keys": bool(server.allow_all_keys),
        "url_origin": sanitize_server_origin(server.url),
    }


def _compute_changed_fields(
    before_safe: Mapping[str, object] | None,
    after_safe: Mapping[str, object] | None,
) -> tuple[str, ...]:
    if before_safe is not None and after_safe is not None:
        return tuple(sorted(k for k in _SAFE_AUDIT_SERVER_FIELDS if before_safe.get(k) != after_safe.get(k)))
    if after_safe is not None:
        return tuple(sorted(k for k, v in after_safe.items() if v is not None))
    if before_safe is not None:
        return tuple(sorted(k for k, v in before_safe.items() if v is not None))
    return ()


def build_mcp_server_audit_payload(
    *,
    action: Literal["create", "update", "delete"],
    object_id: str,
    verified_actor: str,
    before: LiteLLM_MCPServerTable | None = None,
    after: LiteLLM_MCPServerTable | None = None,
    transition: MCPAuditTransition | None = None,
) -> MCPAuditWritePayload:
    before_safe: Final = sanitize_server_for_audit(before)
    after_safe: Final = sanitize_server_for_audit(after)
    changed: Final = _compute_changed_fields(before_safe, after_safe)

    return MCPAuditWritePayload(
        action=action,
        table_name=MCP_SERVER_AUDIT_TABLE,
        object_id=object_id,
        changed_by=verified_actor,
        changed_fields=changed,
        before_value=before_safe,
        after_value=after_safe,
        transition=transition,
    )


def build_prisma_audit_create_data(entry: MCPAuditWritePayload) -> Mapping[str, object]:
    updated_envelope: Final[Mapping[str, object]] = {
        "schema_version": "mcp_audit_v1",
        "outcome": entry.outcome,
        "changed_fields": list(entry.changed_fields),
        "after": dict(entry.after_value) if entry.after_value is not None else None,
        "transition": entry.transition.model_dump() if entry.transition is not None else None,
    }
    base_data: Final[Mapping[str, object]] = {
        "id": entry.event_id,
        "updated_at": entry.updated_at,
        "changed_by": entry.changed_by,
        "changed_by_api_key": "",
        "action": entry.action,
        "table_name": entry.table_name,
        "object_id": entry.object_id,
        "updated_values": json.dumps(dict(updated_envelope)),
    }
    if entry.before_value is None:
        return base_data
    return {
        **base_data,
        "before_value": json.dumps(dict(entry.before_value)),
    }


_RAW_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[object, object]]] = TypeAdapter(Mapping[object, object])
_RAW_TUPLE_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


def _parse_json_mapping(raw: object) -> Mapping[str, object] | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        typed_map: Final = _RAW_MAPPING_ADAPTER.validate_python(raw)
        return {str(k): v for k, v in typed_map.items()}
    if isinstance(raw, str):
        try:
            loaded: Final[object] = json.loads(raw)  # pyright: ignore[reportAny]  # json.loads returns Any
        except ValueError:
            return None
        if isinstance(loaded, Mapping):
            typed_loaded: Final = _RAW_MAPPING_ADAPTER.validate_python(loaded)
            return {str(k): v for k, v in typed_loaded.items()}
    return None


def _filter_safe_snapshot(snapshot: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if snapshot is None:
        return None
    return {k: v for k, v in snapshot.items() if k in _SAFE_AUDIT_SERVER_FIELDS}


def _parse_transition(raw_transition: object) -> MCPAuditTransition | None:
    if not isinstance(raw_transition, Mapping):
        return None
    typed_transition: Final = _RAW_MAPPING_ADAPTER.validate_python(raw_transition)
    raw_from: Final = typed_transition.get("from_status")
    raw_to: Final = typed_transition.get("to_status")
    raw_notes: Final = typed_transition.get("review_notes")
    return MCPAuditTransition(
        from_status=str(raw_from) if raw_from is not None else None,
        to_status=str(raw_to) if raw_to is not None else None,
        review_notes=str(raw_notes) if raw_notes is not None else None,
    )


def _extract_v1_envelope(
    updated_map: Mapping[str, object] | None,
) -> tuple[tuple[str, ...], Mapping[str, object] | None, MCPAuditTransition | None, str]:
    if updated_map is None:
        return (), None, None, "success"
    if updated_map.get("schema_version") != "mcp_audit_v1":
        return (), _filter_safe_snapshot(updated_map), None, "success"

    raw_fields: Final = updated_map.get("changed_fields")
    changed_fields: Final = (
        tuple(str(f) for f in _RAW_TUPLE_ADAPTER.validate_python(raw_fields) if str(f) in _SAFE_AUDIT_SERVER_FIELDS)
        if isinstance(raw_fields, list)
        else ()
    )
    raw_after: Final = updated_map.get("after")
    after_snapshot: Final = (
        _filter_safe_snapshot({str(k): v for k, v in _RAW_MAPPING_ADAPTER.validate_python(raw_after).items()})
        if isinstance(raw_after, Mapping)
        else None
    )
    transition: Final = _parse_transition(updated_map.get("transition"))

    raw_outcome: Final = updated_map.get("outcome")
    outcome: Final = raw_outcome if isinstance(raw_outcome, str) and raw_outcome else "success"
    return changed_fields, after_snapshot, transition, outcome


def project_audit_row_to_v1(row: object) -> MCPAuditLogEntry | None:
    table_name: Final = getattr(row, "table_name", None)
    if not isinstance(table_name, str) or table_name not in MCP_AUDIT_TABLE_NAMES:
        return None

    row_id: Final = str(getattr(row, "id", ""))
    updated_at_raw: Final = getattr(row, "updated_at", None)
    updated_at: Final = updated_at_raw if isinstance(updated_at_raw, datetime) else datetime.now(timezone.utc)
    changed_by: Final = str(getattr(row, "changed_by", "") or "")
    action: Final = str(getattr(row, "action", "") or "")
    object_id: Final = str(getattr(row, "object_id", "") or "")

    before_map: Final = _parse_json_mapping(getattr(row, "before_value", None))
    updated_map: Final = _parse_json_mapping(getattr(row, "updated_values", None))
    changed_fields, after_snapshot, transition, outcome = _extract_v1_envelope(updated_map)

    return MCPAuditLogEntry(
        id=row_id,
        updated_at=updated_at,
        changed_by=changed_by,
        action=action,
        table_name=table_name,
        object_id=object_id,
        changed_fields=changed_fields,
        before_value=_filter_safe_snapshot(before_map),
        after_value=after_snapshot,
        transition=transition,
        outcome=outcome,
    )


async def query_mcp_audit_logs(
    prisma_client: PrismaClient,
    *,
    page: int = 1,
    page_size: int = 20,
    object_id: str | None = None,
    action: str | None = None,
    changed_by: str | None = None,
    table_name: str | None = None,
) -> MCPAuditListResponse:
    if table_name is not None and table_name not in MCP_AUDIT_TABLE_NAMES:
        return MCPAuditListResponse(
            audit_logs=(),
            total=0,
            page=page,
            page_size=page_size,
            total_pages=0,
        )

    where: Final[Mapping[str, object]] = {
        "table_name": table_name if table_name is not None else {"in": sorted(MCP_AUDIT_TABLE_NAMES)},
        **({"object_id": object_id} if object_id else {}),
        **({"action": action} if action else {}),
        **({"changed_by": changed_by} if changed_by else {}),
    }

    skip: Final = max(0, (page - 1) * page_size)
    raw_total: Final[object] = await prisma_client.db.litellm_auditlog.count(where=where)  # pyright: ignore[reportAny]  # prisma client table is untyped
    total: Final = int(raw_total) if isinstance(raw_total, int) else 0
    raw_rows: Final[Sequence[object]] = await prisma_client.db.litellm_auditlog.find_many(  # pyright: ignore[reportAny]  # prisma client table is untyped
        where=where,
        skip=skip,
        take=page_size,
        order={"updated_at": "desc"},
    )
    entries: Final = tuple(entry for row in raw_rows if (entry := project_audit_row_to_v1(row)) is not None)
    total_pages: Final = (total + page_size - 1) // page_size if total > 0 else 0
    return MCPAuditListResponse(
        audit_logs=entries,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


async def get_mcp_audit_log_by_id(
    prisma_client: PrismaClient,
    event_id: str,
) -> MCPAuditLogEntry | None:
    row: Final[object] = await prisma_client.db.litellm_auditlog.find_first(  # pyright: ignore[reportAny]  # prisma client table is untyped
        where={
            "id": event_id,
            "table_name": {"in": sorted(MCP_AUDIT_TABLE_NAMES)},
        }
    )
    if row is None:
        return None
    return project_audit_row_to_v1(row)
