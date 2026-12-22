"""
AUDIT LOGGING

All /audit logging endpoints. Attempting to write these as CRUD endpoints.

GET - /audit/{id} - Get audit log by id
GET - /audit - Get all audit logs
"""

from typing import TYPE_CHECKING, Final

#### AUDIT LOGGING ####
from fastapi import APIRouter, Depends, HTTPException, Query
from litellm_enterprise.types.proxy.audit_logging_endpoints import (
    AuditLogResponse,
    PaginatedAuditLogResponse,
)

from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth, masked_audit_log_value
from litellm.proxy.auth.auth_checks import get_user_object
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import AuditLogRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models

router = APIRouter()

_AUDIT_READ_ROLES: Final = (
    LitellmUserRoles.PROXY_ADMIN,
    LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
)


async def _resolve_audit_log_role(user_api_key_dict: UserAPIKeyAuth) -> LitellmUserRoles | str | None:
    if user_api_key_dict.user_role is not None:
        return user_api_key_dict.user_role
    if user_api_key_dict.user_id is None:
        return None

    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if prisma_client is None:
        return None

    try:
        user: Final = await get_user_object(
            user_id=user_api_key_dict.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception:  # noqa: BLE001  # not-found and driver errors leave the role unresolved
        return None
    if user is None or user.user_id != user_api_key_dict.user_id:
        return None
    return user.user_role


async def _require_audit_log_admin(user_api_key_dict: UserAPIKeyAuth) -> None:
    role: Final = await _resolve_audit_log_role(user_api_key_dict)
    if role not in _AUDIT_READ_ROLES:
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins can access audit logs."},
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


def _build_search_condition(search: str) -> dict[str, object]:
    """Match a row whose id, changed_by, object_id, or changed_by_api_key equals the search value."""
    return {
        "OR": (
            {"id": search},
            {"changed_by": search},
            {"object_id": search},
            {"changed_by_api_key": search},
        )
    }


@router.get(
    "/audit",
    tags=["Audit Logging"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=PaginatedAuditLogResponse,
)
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
    await _require_audit_log_admin(user_api_key_dict)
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
        *((_build_search_condition(search),) if search else ()),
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

    order_by: Final[dict[str, str]] = (
        {sort_by: sort_order} if sort_by and isinstance(sort_by, str) else {"updated_at": sort_order}
    )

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
        audit_logs=[_audit_log_response(audit_log) for audit_log in audit_logs],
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
    await _require_audit_log_admin(user_api_key_dict)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"message": CommonProxyErrors.db_not_connected_error.value},
        )

    audit_log_table: Final[TableActions[prisma_models.LiteLLM_AuditLog]] = AuditLogRepository(prisma_client).table

    # Get the audit log by ID
    audit_log: Final = await audit_log_table.find_unique(where={"id": id})

    if audit_log is None:
        raise HTTPException(
            status_code=404, detail={"message": f"Audit log with ID {id} not found"}
        )

    # Convert to response model
    return _audit_log_response(audit_log)
