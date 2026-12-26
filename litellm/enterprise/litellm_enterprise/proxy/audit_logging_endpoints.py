"""
AUDIT LOGGING

All /audit logging endpoints. Attempting to write these as CRUD endpoints.

GET - /audit/{id} - Get audit log by id
GET - /audit - Get all audit logs
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

#### AUDIT LOGGING ####
from fastapi import APIRouter, Depends, HTTPException, Query
from litellm_enterprise.types.proxy.audit_logging_endpoints import (
    AuditLogResponse,
    PaginatedAuditLogResponse,
)

from litellm.litellm_core_utils.untyped import is_mapping
from litellm.proxy._types import (
    CommonProxyErrors,
    LiteLLM_MCPServerTable,
    LitellmTableNames,
    LitellmUserRoles,
    UserAPIKeyAuth,
    masked_audit_log_value,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management.roles.authorize import may, role_route
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.mcp_server.role_view import CONFIG, HIDDEN, name_for_role
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import AuditLogRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models

router = APIRouter()

_AUDIT_READ_ROLES: Final = (
    LitellmUserRoles.PROXY_ADMIN,
    LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
)


_IMPERSONATION: Final = "_litellm_impersonation"
_MCP_TABLES: Final = (
    LitellmTableNames.MCP_SERVER_TABLE_NAME.value,
    LitellmTableNames.MCP_TOOLSET_TABLE_NAME.value,
)


def _hidden_from(user_api_key_dict: UserAPIKeyAuth) -> frozenset[str] | None:
    """None for an admin, who reads every row. For a role holder, the fields to leave out of the MCP rows."""
    if user_api_key_dict.user_role in _AUDIT_READ_ROLES:
        return None
    if not may(user_api_key_dict, Permission.MCP_AUDIT_READ):
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins can access audit logs."},
        )
    return frozenset() if may(user_api_key_dict, Permission.MCP_SERVER_CONFIG_READ) else CONFIG


def _host(text: object) -> str | None:
    """The host of an address, written with or without its scheme."""
    if not isinstance(text, str):
        return None
    try:
        return urlsplit(text if "://" in text else f"//{text}").hostname
    except ValueError:
        return None


def _without_address_names(fields: Mapping[object, object]) -> Mapping[object, object]:
    """An entry can hold the server's address as one of its names. Read it as a role without settings reads a server."""
    server: Final = LiteLLM_MCPServerTable.model_construct(url=fields.get("url"), spec_path=fields.get("spec_path"))

    # A stored entry keeps the host alone, or nothing, so a longer address is matched by how it starts.
    unknown: Final = HIDDEN in (fields.get("url"), fields.get("spec_path"))

    hosts: Final = frozenset(_host(address) for address in (fields.get("url"), fields.get("spec_path"))) - {None}

    def is_address(name: str) -> bool:
        return name_for_role(name, server) is None or _host(name) in hosts or (unknown and "/" in name)

    def named(values: Mapping[object, object], keys: tuple[str, ...]) -> Mapping[object, object]:
        dropped: Final = {key for key in keys if isinstance(name := values.get(key), str) and is_address(name)}
        return {key: value for key, value in values.items() if key not in dropped}

    shown: Final = named(fields, ("server_name", "alias"))
    info: Final = shown.get("mcp_info")
    return {**shown, "mcp_info": named(info, ("server_name",))} if is_mapping(info) else shown


def _shown_without(response: AuditLogResponse, hidden: frozenset[str] | None) -> AuditLogResponse:
    """A role never gets the key that made a change, which a key without a user also leaves as the author."""
    if hidden is None:
        return response
    key: Final = response.changed_by_api_key

    def without_key(fields: Mapping[object, object]) -> dict[object, object]:
        return {name: HIDDEN if key and item == key else item for name, item in fields.items() if name not in hidden}

    def shown(value: object) -> dict[object, object] | None:
        if not is_mapping(value):
            return None
        fields: Final = without_key(_without_address_names(value) if hidden else value)
        # A change made for someone else names the caller's key one level down.
        acted: Final = fields.get(_IMPERSONATION)
        return {**fields, _IMPERSONATION: without_key(acted)} if is_mapping(acted) else fields

    return response.model_copy(
        update={
            "changed_by_api_key": "",
            "changed_by": HIDDEN if key and response.changed_by == key else response.changed_by,
            "before_value": shown(response.before_value),
            "updated_values": shown(response.updated_values),
        }
    )


def _stored_value(value: object) -> object:
    if isinstance(value, str) and not value.lstrip().startswith(("{", "[")):
        return value
    return masked_audit_log_value(value)


def _audit_log_response(audit_log: "prisma_models.LiteLLM_AuditLog") -> AuditLogResponse:
    row: Final = audit_log.model_dump()
    return AuditLogResponse.model_validate(
        {
            **row,
            "before_value": _stored_value(row.get("before_value")),
            "updated_values": _stored_value(row.get("updated_values")),
        }
    )


def _build_json_field_or_condition(json_key: str, value: str) -> dict[str, object]:
    """
    Build an OR condition that matches a value inside a JSON column at the
    given key, checking both before_value and updated_values.

    Uses Prisma's JSON path filtering (PostgreSQL only).

    Example result (team_id="t1"):
      {"OR": [
          {"before_value":    {"path": ["team_id"], "string_contains": "t1"}},
          {"updated_values":  {"path": ["team_id"], "string_contains": "t1"}},
      ]}
    """
    return {
        "OR": [
            {"before_value": {"path": [json_key], "string_contains": value}},
            {"updated_values": {"path": [json_key], "string_contains": value}},
        ]
    }


def _build_search_condition(search: str, *, by_key: bool) -> dict[str, object]:
    """Match a row whose id, changed_by, object_id, or changed_by_api_key equals the search value."""
    return {
        "OR": (
            {"id": search},
            {"changed_by": search},
            {"object_id": search},
            *(({"changed_by_api_key": search},) if by_key else ()),
        )
    }


@router.get(
    "/audit",
    tags=["Audit Logging"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=PaginatedAuditLogResponse,
)
@role_route(Permission.MCP_AUDIT_READ)
async def get_audit_logs(
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    # Filter parameters
    changed_by: str | None = Query(
        None, description="Filter by user or system that performed the action"
    ),
    changed_by_api_key: str | None = Query(
        None, description="Filter by API key hash that performed the action"
    ),
    action: str | None = Query(
        None, description="Filter by action type (create, update, delete)"
    ),
    table_name: str | None = Query(
        None, description="Filter by table name that was modified"
    ),
    object_id: str | None = Query(
        None, description="Filter by ID of the object that was modified"
    ),
    start_date: str | None = Query(None, description="Filter logs after this date"),
    end_date: str | None = Query(None, description="Filter logs before this date"),
    object_team_id: str | None = Query(
        None,
        description="Filter by team_id present in before_value or updated_values JSON (PostgreSQL only)",
    ),
    object_key_hash: str | None = Query(
        None,
        description="Filter by token (key hash) present in before_value or updated_values JSON (PostgreSQL only)",
    ),
    search: str | None = Query(
        None,
        description="Match a row whose id, object_id, changed_by, or changed_by_api_key equals this value",
    ),
    # Sorting parameters
    sort_by: str | None = Query(
        None,
        description="Column to sort by (e.g. 'updated_at', 'action', 'table_name')",
    ),
    sort_order: str = Query("desc", description="Sort order ('asc' or 'desc')"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get all audit logs with filtering and pagination.

    Returns a paginated response of audit logs matching the specified filters.

    Note: object_team_id and object_key_hash use Prisma JSON path filtering,
    which requires PostgreSQL.
    """
    hidden: Final = _hidden_from(user_api_key_dict)
    if hidden is not None and (changed_by_api_key or sort_by == "changed_by_api_key"):
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins can filter or sort by API key."},
        )
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"message": CommonProxyErrors.db_not_connected_error.value},
        )

    date_filter: Final[dict[str, str]] = {
        **({"gte": start_date} if start_date else {}),
        **({"lte": end_date} if end_date else {}),
    }

    # JSON field filters (PostgreSQL only) — each filter is AND'd with the
    # others, but checks both before_value and updated_values internally (OR).
    json_field_conditions: Final[list[dict[str, object]]] = [
        *([_build_json_field_or_condition("team_id", object_team_id)] if object_team_id else []),
        *([_build_json_field_or_condition("token", object_key_hash)] if object_key_hash else []),
    ]

    and_conditions: Final[tuple[dict[str, object], ...]] = (
        *json_field_conditions,
        *((_build_search_condition(search, by_key=hidden is None),) if search else ()),
        # bounded-ok: two table names
        *(({"table_name": {"in": _MCP_TABLES}},) if hidden is not None else ()),
        # bounded-ok: two values. A key without a user is also the author, so asking for it as an author finds nothing.
        *({"NOT": {"changed_by_api_key": value}} for value in (search, changed_by) if value and hidden is not None),
    )

    # Build filter conditions
    where_conditions: Final[dict[str, object]] = {
        **({"changed_by": changed_by} if changed_by else {}),
        **({"changed_by_api_key": changed_by_api_key} if changed_by_api_key else {}),
        **({"action": action} if action else {}),
        **({"table_name": table_name} if table_name else {}),
        **({"object_id": object_id} if object_id else {}),
        **({"updated_at": date_filter} if start_date or end_date else {}),
        **({"AND": and_conditions} if and_conditions else {}),
    }

    sort_key: Final = sort_by if sort_by and isinstance(sort_by, str) else "updated_at"
    order_by: Final = ({sort_key: sort_order}, *(() if sort_key == "id" else ({"id": "asc"},)))

    audit_log_table: Final[TableActions[prisma_models.LiteLLM_AuditLog]] = AuditLogRepository(prisma_client).table

    # Get paginated results
    audit_logs: Final = await audit_log_table.find_many(
        where=where_conditions,
        order=order_by,
        skip=(page - 1) * page_size,
        take=page_size,
    )

    # Get total count for pagination
    total_count: Final = await audit_log_table.count(where=where_conditions)
    total_pages: Final = -(-total_count // page_size)  # Ceiling division

    # Return paginated response
    return PaginatedAuditLogResponse(
        audit_logs=[_shown_without(_audit_log_response(audit_log), hidden) for audit_log in audit_logs],
        total=total_count,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get(
    "/audit/{id}",
    tags=["Audit Logging"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=AuditLogResponse,
    responses={
        404: {"description": "Audit log not found"},
        500: {"description": "Database connection error"},
    },
)
@role_route(Permission.MCP_AUDIT_READ)
async def get_audit_log_by_id(
    id: str, user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth)
):
    """
    Get detailed information about a specific audit log entry by its ID.

    Args:
        id (str): The unique identifier of the audit log entry

    Returns:
        AuditLogResponse: Detailed information about the audit log entry

    Raises:
        HTTPException: If the audit log is not found or if there's a database connection error
    """
    hidden: Final = _hidden_from(user_api_key_dict)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"message": CommonProxyErrors.db_not_connected_error.value},
        )

    audit_log_table: Final[TableActions[prisma_models.LiteLLM_AuditLog]] = AuditLogRepository(prisma_client).table

    # Get the audit log by ID
    audit_log: Final = await audit_log_table.find_unique(where={"id": id})

    if audit_log is None or (hidden is not None and audit_log.table_name not in _MCP_TABLES):
        raise HTTPException(
            status_code=404, detail={"message": f"Audit log with ID {id} not found"}
        )

    # Convert to response model
    return _shown_without(_audit_log_response(audit_log), hidden)
