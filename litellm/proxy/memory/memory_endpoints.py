"""
MEMORY MANAGEMENT

CRUD endpoints for user/team-scoped memory entries.

POST   /v1/memory               - Create a memory entry
GET    /v1/memory               - List memory entries visible to the caller
GET    /v1/memory/{key}         - Get a single memory entry by key
PUT    /v1/memory/{key}         - Upsert (create or update) a memory entry by key
DELETE /v1/memory/{key}         - Delete a memory entry by key

Scoping:
- Rows carry both `user_id` and `team_id` (each optional).
- Visibility: PROXY_ADMIN sees all rows. Non-admin callers see rows whose
  `user_id` matches their own OR whose `team_id` matches their own.
- On create, `user_id`/`team_id` default to the caller's identity unless
  the caller is a PROXY_ADMIN who explicitly supplies a different scope.
"""

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.proxy._types import (
    CommonProxyErrors,
    LitellmUserRoles,
    UserAPIKeyAuth,
    user_api_key_has_admin_view,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management.teams.authz import TEAM_OR_ORG_ADMIN
from litellm.proxy.management.teams.dependencies import get_team_access
from litellm.proxy.memory import scoped
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import MemoryRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.types.memory_management import (
    LiteLLM_MemoryRow,
    MemoryCreateRequest,
    MemoryDeleteResponse,
    MemoryListResponse,
    MemoryUpdateRequest,
)

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter()
settings_router: Final = APIRouter()


class MemorySettings(BaseModel, frozen=True):
    enabled: bool
    embedding_model: str | None
    s3_vector_index: str | None


@settings_router.get("/memory/settings", tags=["memory management"])
async def memory_settings(auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> MemorySettings:
    if not _is_admin(auth):
        raise HTTPException(403, "Memory settings require a gateway administrator.")
    return MemorySettings(
        enabled=litellm.beta_memory_features_enabled,
        embedding_model=litellm.memory_embedding_model,
        s3_vector_index=litellm.memory_s3_vector_index,
    )


def _require_legacy_access(request: Request) -> None:
    if scoped.MEMORY_PROOF_HEADER in request.headers or getattr(request.state, "scoped_memory_only", False):
        raise HTTPException(403, "This credential cannot access key-value entries.")


def _memory_table(prisma_client: "PrismaClient") -> TableActions["prisma_models.LiteLLM_MemoryTable"]:
    return MemoryRepository(prisma_client).table


def _serialize_metadata_for_prisma(metadata: object) -> str:
    """
    Encode a `metadata` payload for the `Json?` column.

    `metadata` is typed `Optional[Any]`, so callers may send dicts, lists,
    or JSON scalars (including plain Python strings like `"hello"`).
    prisma-client-python rejects raw Python values on `Json?` columns
    (`MissingRequiredValueError` / `DataError`), and Postgres `jsonb`
    rejects bare-word strings as invalid JSON — so always `json.dumps`,
    regardless of input type. Roundtrip on read deserializes back to the
    original Python value.
    """
    return json.dumps(metadata)


def _is_admin(user_api_key_dict: UserAPIKeyAuth) -> bool:
    return user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN


def _visibility_filter(user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, object] | None:
    """
    Prisma `where` fragment restricting rows to those the caller can see.
    Returns None for admins (no restriction).
    """
    if user_api_key_has_admin_view(user_api_key_dict):
        return None
    ors: Final = [
        {field: value}
        for field, value in (("user_id", user_api_key_dict.user_id), ("team_id", user_api_key_dict.team_id))
        if value
    ]
    if not ors:
        # Caller has neither user_id nor team_id — match nothing.
        return {"memory_id": "__no_match__"}
    return {"OR": ors}


class _StartsWith(TypedDict):
    startsWith: ReadOnly[str]


class _MemoryKeyWhere(TypedDict):
    key: ReadOnly[str | _StartsWith]


class _MemoryIdWhere(TypedDict):
    memory_id: ReadOnly[str]


class _MemorySearchWhere(TypedDict):
    OR: ReadOnly[tuple[_MemoryKeyWhere, _MemoryIdWhere]]


def _key_filter(search: str | None, key_prefix: str | None, key: str | None) -> Mapping[str, object] | None:
    """`search` matches a key prefix or an exact memory_id; otherwise `key_prefix` wins over `key`."""
    if search is not None:
        search_where: Final[_MemorySearchWhere] = {"OR": ({"key": {"startsWith": search}}, {"memory_id": search})}
        return search_where
    if key_prefix is not None:
        prefix_where: Final[_MemoryKeyWhere] = {"key": {"startsWith": key_prefix}}
        return prefix_where
    if key is not None:
        exact_where: Final[_MemoryKeyWhere] = {"key": key}
        return exact_where
    return None


def _row_to_model(row: "prisma_models.LiteLLM_MemoryTable") -> LiteLLM_MemoryRow:
    return LiteLLM_MemoryRow(
        memory_id=row.memory_id,
        key=row.key,
        value=row.value,
        metadata=getattr(row, "metadata", None),
        user_id=row.user_id,
        team_id=row.team_id,
        created_at=row.created_at,
        created_by=row.created_by,
        updated_at=row.updated_at,
        updated_by=row.updated_by,
    )


def _require_prisma() -> "PrismaClient":
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    return prisma_client


def _internal_error(log_message: str, exc: Exception, default_detail: str) -> HTTPException:
    """
    Build a 500 HTTPException with a generic, caller-safe `detail` while
    logging the actual exception server-side. Avoids leaking internal Prisma /
    DB details (table names, columns, connection metadata) to API callers.
    """
    verbose_proxy_logger.exception(log_message, exc)
    return HTTPException(status_code=500, detail=default_detail)


async def _assert_write_access(
    prisma_client: "PrismaClient", row: "prisma_models.LiteLLM_MemoryTable", user_api_key_dict: UserAPIKeyAuth
) -> None:
    """
    Enforce ownership for mutations (PUT/DELETE).

    The visibility filter uses an OR (`user_id == caller OR team_id == caller`)
    so team members can READ each other's team-scoped rows. That's intentional
    for list/get. For writes, broader visibility != broader authority — without
    this check, any team member could overwrite or delete a teammate's
    personal row whenever both `user_id` and `team_id` are stamped on it.

    Rules (mirroring how key/team management endpoints gate team-scoped writes):
    - PROXY_ADMIN: always allowed.
    - Personal ownership (`row.user_id == caller.user_id`): allowed.
    - Pure team row (`row.user_id is None`, `row.team_id` set):
      caller must be a team admin of `row.team_id` (members_with_roles entry
      with `role == "admin"`), or an org admin for that team's organization.
      Plain team members can only READ team rows, not modify them — same
      pattern as `_validate_team_member_add_permissions` etc.
    - Anything else: 403.
    """
    if _is_admin(user_api_key_dict):
        return
    row_user_id: Final = row.user_id
    row_team_id: Final = row.team_id

    # Personal ownership.
    if row_user_id and row_user_id == user_api_key_dict.user_id:
        return

    # Pure team row — only team admins (or org admins) may write.
    if row_user_id is None and row_team_id is not None:
        if await _is_team_admin_for(prisma_client, user_api_key_dict, row_team_id):
            return

    raise HTTPException(
        status_code=403,
        detail="You do not have permission to modify this memory entry.",
    )


async def _is_team_admin_for(prisma_client: "PrismaClient", user_api_key_dict: UserAPIKeyAuth, team_id: str) -> bool:
    """
    True if the caller is a team admin of `team_id`, or an org admin for the
    team's organization, asked through the same ``TeamAccess.allows`` the
    team-management endpoints use.
    """
    try:
        team_obj: Final = await TeamRepository(prisma_client).find_by_id(team_id, id_field="team_id")
    except Exception as e:
        verbose_proxy_logger.exception("Error loading team for write-auth check (team_id=%s): %s", team_id, e)
        return False
    if team_obj is None:
        return False

    try:
        return await get_team_access().allows(user_api_key_dict, team_obj, TEAM_OR_ORG_ADMIN)
    except Exception as e:
        verbose_proxy_logger.debug("Org-admin check skipped during write-auth (team_id=%s): %s", team_id, e)
        return False


def _is_unique_violation(exc: Exception) -> bool:
    """
    Detect a Prisma unique-constraint violation.

    Prefer the typed error code `P2002` from `PrismaClientKnownRequestError`;
    fall back to string matching so we stay robust across Prisma versions
    where the typed class may be unavailable or differently named.
    """
    code: Final = getattr(exc, "code", None)
    if code == "P2002":
        return True
    msg: Final = str(exc)
    return "P2002" in msg or "Unique" in msg or "unique" in msg or "UniqueViolation" in msg


def _resolve_scope(
    user_api_key_dict: UserAPIKeyAuth,
    requested_user_id: str | None,
    requested_team_id: str | None,
) -> tuple[str | None, str | None]:
    """
    Resolve the (user_id, team_id) to stamp on a new row.

    - PROXY_ADMIN: may override either dimension via the request body.
    - Everyone else: the requested values must match their own (or be omitted).

    Also rejects identity-less creation: a row with both user_id and team_id
    NULL is invisible to every non-admin caller (the visibility filter would
    never match it), so we refuse to create orphan rows unless the caller is
    a PROXY_ADMIN who is explicitly stamping a global/shared row.
    """
    if _is_admin(user_api_key_dict):
        user_id = requested_user_id if requested_user_id is not None else user_api_key_dict.user_id
        team_id = requested_team_id if requested_team_id is not None else user_api_key_dict.team_id
        return user_id, team_id

    if requested_user_id is not None and requested_user_id != user_api_key_dict.user_id:
        raise HTTPException(
            status_code=403,
            detail="Only proxy admins may set user_id to a different user.",
        )
    if requested_team_id is not None and requested_team_id != user_api_key_dict.team_id:
        raise HTTPException(
            status_code=403,
            detail="Only proxy admins may set team_id to a different team.",
        )
    user_id = user_api_key_dict.user_id
    team_id = user_api_key_dict.team_id
    if not user_id and not team_id:
        # Orphan row: no user_id and no team_id means no non-admin can ever
        # see it again via the visibility filter. Reject up front.
        raise HTTPException(
            status_code=400,
            detail=(
                "Cannot create a memory entry without a user_id or team_id. "
                "Authenticate with a key that has a user_id or team_id, or call "
                "as a proxy admin."
            ),
        )
    return user_id, team_id


@router.post(
    "/v1/memory",
    tags=["memory management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=scoped.MemoryFact | LiteLLM_MemoryRow,
)
async def create_memory(
    request: Request,
    body: scoped.SaveMemory | MemoryCreateRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Create a new memory entry for the caller (or, for admins, any scope)."""
    if isinstance(body, scoped.SaveMemory):
        store: Final = await scoped.store_for(user_api_key_dict, request.headers, request.method, request.url.path)
        return await store.save(body, str(uuid.uuid4()))
    _require_legacy_access(request)
    prisma_client: Final = _require_prisma()
    user_id, team_id = _resolve_scope(user_api_key_dict, body.user_id, body.team_id)

    # `metadata` is a `Json?` column — prisma-client-python rejects raw
    # Python values, so JSON-encode any non-null payload and omit the field
    # entirely when None so the column defaults to SQL NULL.
    create_data: Final[dict[str, object]] = {
        "key": body.key,
        "value": body.value,
        "user_id": user_id,
        "team_id": team_id,
        "created_by": user_api_key_dict.user_id,
        "updated_by": user_api_key_dict.user_id,
    }
    if body.metadata is not None:
        create_data["metadata"] = _serialize_metadata_for_prisma(body.metadata)

    try:
        row: Final = await _memory_table(prisma_client).create(data=create_data)
    except Exception as e:
        # Key is globally unique. Any duplicate → 409.
        if _is_unique_violation(e):
            raise HTTPException(
                status_code=409,
                detail=f"Memory with key '{body.key}' already exists.",
            )
        raise _internal_error(
            "Error creating memory: %s",
            e,
            "Internal error creating memory entry.",
        )

    return _row_to_model(row)


@router.get(
    "/v1/memory",
    tags=["memory management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=scoped.MemorySearchResponse | MemoryListResponse,
)
async def list_memory(
    request: Request,
    key: str | None = Query(None, description="Filter by exact key match."),
    key_prefix: str | None = Query(
        None,
        description=(
            "Filter by key prefix (Redis-style namespace scan). "
            "Mutually exclusive with `key`; if both are provided, `key_prefix` wins."
        ),
    ),
    search: str | None = Query(
        None,
        description=(
            "Match entries whose key starts with this value or whose memory_id equals it. "
            "Takes precedence over `key_prefix` and `key` when provided."
        ),
    ),
    query: str | None = Query(
        None, max_length=300, description="Search memory content. An empty query lists recent memories."
    ),
    scope: scoped.Scope | None = None,
    scope_id: str | None = Query(None, min_length=1, max_length=256),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """List memory entries visible to the caller."""
    if query is not None or scope is not None or scope_id is not None:
        if search is not None or key is not None or key_prefix is not None:
            raise HTTPException(400, "Use query for content search or search for key lookup.")
        store: Final = await scoped.store_for(user_api_key_dict, request.headers, request.method, request.url.path)
        return await store.search(
            scoped.SearchMemory(query=query or "", scope=scope, scope_id=scope_id, page=page, page_size=page_size),
        )
    _require_legacy_access(request)
    prisma_client: Final = _require_prisma()

    # AND the key filter with the visibility filter via an explicit top-level
    # "AND": both sides can carry an "OR" key (`search`, non-admin visibility),
    # so merging them by key would let one clobber the other and leak rows.
    key_filter: Final = _key_filter(search=search, key_prefix=key_prefix, key=key)

    vis: Final = {"scope": None, **(_visibility_filter(user_api_key_dict) or {})}
    where: Final[Mapping[str, object]] = vis if key_filter is None else {"AND": [key_filter, vis]}

    try:
        total: Final = await _memory_table(prisma_client).count(where=where)
        rows: Final = await _memory_table(prisma_client).find_many(
            where=where,
            order={"updated_at": "desc"},
            skip=(page - 1) * page_size,
            take=page_size,
        )
    except Exception as e:
        raise _internal_error("Error listing memory: %s", e, "Internal error listing memory entries.")

    return MemoryListResponse(memories=[_row_to_model(r) for r in rows], total=total)


async def _find_memory_for_caller(
    prisma_client: "PrismaClient", key: str, user_api_key_dict: UserAPIKeyAuth
) -> "prisma_models.LiteLLM_MemoryTable":
    """Look up a memory row by key, scoped to the caller's visibility."""
    key_filter: Final[Mapping[str, object]] = {"key": key}
    vis: Final = {"scope": None, **(_visibility_filter(user_api_key_dict) or {})}
    where: Final[Mapping[str, object]] = {"AND": [key_filter, vis]}
    rows = await _memory_table(prisma_client).find_many(where=where, take=1, order={"updated_at": "desc"})
    if not rows:
        raise HTTPException(status_code=404, detail=f"Memory with key '{key}' not found")
    return rows[0]


async def _find_visible_memory_or_none(
    prisma_client: "PrismaClient", key: str, user_api_key_dict: UserAPIKeyAuth
) -> "prisma_models.LiteLLM_MemoryTable | None":
    """The caller-visible row for `key`, or None when nothing is visible to them."""
    try:
        return await _find_memory_for_caller(prisma_client, key, user_api_key_dict)
    except HTTPException as e:
        if e.status_code == 404:
            return None
        raise


@router.get(
    "/v1/memory/{key:path}",
    tags=["memory management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=scoped.MemoryFact | LiteLLM_MemoryRow,
)
async def get_memory(
    request: Request,
    key: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Get a single memory entry by key, scoped to the caller."""
    if key.startswith("fact/") and litellm.beta_memory_features_enabled and scoped.has_identity(user_api_key_dict):
        store: Final = await scoped.store_for(user_api_key_dict, request.headers, request.method, request.url.path)
        if fact := await store.get(key):
            return fact
    _require_legacy_access(request)
    prisma_client: Final = _require_prisma()
    row: Final = await _find_memory_for_caller(prisma_client, key, user_api_key_dict)
    return _row_to_model(row)


@router.put(
    "/v1/memory/{key:path}",
    tags=["memory management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=scoped.MemoryFact | LiteLLM_MemoryRow,
)
async def upsert_memory(
    request: Request,
    key: str,
    body: scoped.EditMemory | MemoryUpdateRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Upsert a memory entry by key within the caller's scope.

    If no row exists for (key, caller.user_id, caller.team_id), create one.
    If one exists, update the value/metadata fields that were provided.
    """
    if isinstance(body, scoped.EditMemory):
        if not key.startswith("fact/"):
            raise HTTPException(404, "Memory not found.")
        store: Final = await scoped.store_for(user_api_key_dict, request.headers, request.method, request.url.path)
        return await store.save(body, key.removeprefix("fact/"))
    _require_legacy_access(request)
    prisma_client: Final = _require_prisma()

    # `metadata` is a `Json?` column. prisma-client-python has no
    # `JsonNull`/`DbNull` sentinel for writing a true SQL NULL
    # (RobertCraigie/prisma-client-py#714), so an explicit `metadata: null`
    # is encoded as the JSON literal `null` instead — stored as Postgres
    # `jsonb 'null'`, which prisma deserializes back to Python `None` on
    # read. From a caller's perspective `PUT {"metadata": null}` clears
    # the field (subsequent reads return `metadata: null`), matching the
    # natural expectation. Callers wanting a strict SQL NULL must use
    # raw SQL — there is no typed-client path.
    #
    # When `metadata` is omitted from the request body entirely (not in
    # `model_fields_set`), the column is preserved as-is.
    fields_sent: Final = body.model_fields_set
    metadata_in_payload: Final = "metadata" in fields_sent

    data: Final[dict[str, object]] = {}
    if body.value is not None:
        data["value"] = body.value
    if metadata_in_payload:
        data["metadata"] = _serialize_metadata_for_prisma(body.metadata)
    if not data:
        raise HTTPException(
            status_code=400,
            detail="Request body must include at least one of: value, metadata.",
        )
    data["updated_by"] = user_api_key_dict.user_id

    try:
        existing: Final = await _find_visible_memory_or_none(prisma_client, key, user_api_key_dict)
        if existing is not None:
            # Visibility != write authority. Make sure the caller actually
            # owns this row (their user_id matches, or it's a pure team row in
            # their team) — otherwise a teammate could overwrite a personal
            # entry through the OR-based visibility filter.
            await _assert_write_access(prisma_client, existing, user_api_key_dict)
            row = await _memory_table(prisma_client).update(
                where={"memory_id": existing.memory_id},
                data=data,
            )
        else:
            if body.value is None:
                raise HTTPException(
                    status_code=400,
                    detail="Cannot create a new memory via PUT without a 'value'.",
                )
            # PUT-create must honor admin scope override, matching POST semantics.
            user_id, team_id = _resolve_scope(user_api_key_dict, body.user_id, body.team_id)
            # Omit `metadata` when None so the column defaults to SQL NULL;
            # otherwise JSON-encode for Prisma — same pattern as
            # `create_memory` above.
            create_data: Final[dict[str, object]] = {
                "key": key,
                "value": body.value,
                "user_id": user_id,
                "team_id": team_id,
                "created_by": user_api_key_dict.user_id,
                "updated_by": user_api_key_dict.user_id,
            }
            if body.metadata is not None:
                create_data["metadata"] = _serialize_metadata_for_prisma(body.metadata)
            try:
                row = await _memory_table(prisma_client).create(data=create_data)
            except Exception as e:
                # Race: a concurrent PUT/POST created the row after our check.
                # Re-read and fall back to an update so the PUT stays idempotent
                # instead of surfacing a 500 on a unique-violation.
                if not _is_unique_violation(e):
                    raise
                existing_after_race: Final = await _find_visible_memory_or_none(prisma_client, key, user_api_key_dict)
                if existing_after_race is None:
                    # Row exists globally but isn't visible to this caller
                    # (owned by someone else). Treat as conflict.
                    raise HTTPException(
                        status_code=409,
                        detail=f"Memory with key '{key}' already exists.",
                    )
                # Same write-authorization check as the non-race path.
                await _assert_write_access(prisma_client, existing_after_race, user_api_key_dict)
                row = await _memory_table(prisma_client).update(
                    where={"memory_id": existing_after_race.memory_id},
                    data=data,
                )
    except HTTPException:
        raise
    except Exception as e:
        raise _internal_error("Error upserting memory: %s", e, "Internal error updating memory entry.")

    if row is None:
        raise HTTPException(status_code=404, detail=f"Memory with key '{key}' not found")
    return _row_to_model(row)


@router.delete(
    "/v1/memory/{key:path}",
    tags=["memory management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=MemoryDeleteResponse,
)
async def delete_memory(
    request: Request,
    key: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Delete a memory entry by key, scoped to the caller."""
    if key.startswith("fact/") and litellm.beta_memory_features_enabled and scoped.has_identity(user_api_key_dict):
        store: Final = await scoped.store_for(user_api_key_dict, request.headers, request.method, request.url.path)
        if await store.get(key):
            return await store.delete(key)
    _require_legacy_access(request)
    prisma_client: Final = _require_prisma()
    row: Final = await _find_memory_for_caller(prisma_client, key, user_api_key_dict)
    # Visibility != write authority — see the upsert handler for the rationale.
    await _assert_write_access(prisma_client, row, user_api_key_dict)
    try:
        deleted: Final = await _memory_table(prisma_client).delete(where={"memory_id": row.memory_id})
    except Exception as e:
        raise _internal_error("Error deleting memory: %s", e, "Internal error deleting memory entry.")

    if deleted is None:
        raise HTTPException(status_code=404, detail=f"Memory with key '{key}' not found")
    return MemoryDeleteResponse(key=key, deleted=True)
