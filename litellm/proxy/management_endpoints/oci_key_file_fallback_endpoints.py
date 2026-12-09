"""
OCI KEY FILE FALLBACK AUTHORIZATION

Key and team router_settings fallbacks that set oci_key_file and were saved before admin authorization
digests existed do not serve until a proxy admin authorizes them. These endpoints let the admin find and
authorize those targets one by one, without re-saving each key or team.

GET  /router/settings/oci_key_file_fallbacks/unverified - page through keys or teams, listing unauthorized targets
POST /router/settings/oci_key_file_fallbacks/authorize  - authorize listed targets on one key or team
"""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import ConfigDict, Field, TypeAdapter

from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import delete_cache_key_object, delete_cache_team_object
from litellm.proxy.auth.auth_utils import (
    authorize_oci_key_file_fallbacks,
    unverified_oci_key_file_fallback_targets,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.types.llms.base import LiteLLMBaseModel

router: Final = APIRouter()

Scope: TypeAlias = Literal["key", "team"]

_ROWS: Final = TypeAdapter(list[dict[str, object]])
_TABLES: Final[Mapping[Scope, tuple[str, str, str]]] = {
    "key": ('"LiteLLM_VerificationToken"', "token", "key_alias"),
    "team": ('"LiteLLM_TeamTable"', "team_id", "team_alias"),
}


class OciKeyFileFallbackTarget(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    digest: str
    model: str | None
    oci_key_file: str


class UnverifiedOciKeyFileFallbackRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    scope: Scope
    id: str = Field(description="Hashed key token for a key, team_id for a team")
    alias: str | None
    targets: tuple[OciKeyFileFallbackTarget, ...]


class UnverifiedOciKeyFileFallbacksResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    rows: tuple[UnverifiedOciKeyFileFallbackRow, ...]
    next_after: str | None = Field(
        default=None, description="Pass as `after` to scan the next page; null once every row has been scanned"
    )


class AuthorizeOciKeyFileFallbacksRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    scope: Scope
    id: str = Field(min_length=1, description="Hashed key token for a key, team_id for a team")
    digests: tuple[str, ...] = Field(min_length=1, description="Target digests from the unverified listing")


def _require_proxy_admin(user_api_key_dict: UserAPIKeyAuth) -> None:
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Only proxy admins can review or authorize oci_key_file fallback targets."},
        )


def _unverified_row(scope: Scope, row: Mapping[str, object]) -> UnverifiedOciKeyFileFallbackRow | None:
    targets: Final = unverified_oci_key_file_fallback_targets(row.get("router_settings"))
    if not targets:
        return None
    alias: Final = row.get("alias")
    return UnverifiedOciKeyFileFallbackRow(
        scope=scope,
        id=str(row["row_id"]),
        alias=alias if isinstance(alias, str) else None,
        targets=tuple(
            OciKeyFileFallbackTarget(
                digest=digest,
                model=model if isinstance(model := target.get("model"), str) else None,
                oci_key_file=str(target["oci_key_file"]),
            )
            for digest, target in sorted(targets.items())
        ),
    )


def _prisma_client():  # noqa: ANN202  # the proxy's untyped prisma client
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail={"error": "No DB connected."})
    return prisma_client


@router.get(
    "/router/settings/oci_key_file_fallbacks/unverified",
    tags=["Router Settings"],
    response_model=UnverifiedOciKeyFileFallbacksResponse,
)
async def list_unverified_oci_key_file_fallbacks(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    scope: Scope = "key",
    after: Annotated[str | None, Query(description="`next_after` from the previous page")] = None,
    limit: Annotated[int, Query(ge=1, le=1000, description="Rows scanned per page")] = 500,
) -> UnverifiedOciKeyFileFallbacksResponse:
    """One page of keys or teams, in primary-key order, whose stored fallbacks set oci_key_file without proxy
    admin authorization. Each page reads at most ``limit`` rows through the primary-key index."""
    _require_proxy_admin(user_api_key_dict)
    table, id_column, alias_column = _TABLES[scope]
    select: Final = f"SELECT {id_column} AS row_id, {alias_column} AS alias, router_settings FROM {table}"
    db: Final = _prisma_client().db
    scanned: Final = _ROWS.validate_python(
        (
            await db.query_raw(  # pyright: ignore[reportUnknownMemberType]  # untyped prisma client
                f"{select} ORDER BY {id_column} LIMIT $1", limit
            )
            if after is None
            else await db.query_raw(  # pyright: ignore[reportUnknownMemberType]  # untyped prisma client
                f"{select} WHERE {id_column} > $1 ORDER BY {id_column} LIMIT $2", after, limit
            )
        )
        or []
    )
    return UnverifiedOciKeyFileFallbacksResponse(
        rows=tuple(row for stored in scanned if (row := _unverified_row(scope, stored)) is not None),
        next_after=str(scanned[-1]["row_id"]) if len(scanned) == limit else None,
    )


@router.post(
    "/router/settings/oci_key_file_fallbacks/authorize",
    tags=["Router Settings"],
    response_model=UnverifiedOciKeyFileFallbacksResponse,
)
async def authorize_unverified_oci_key_file_fallbacks(
    data: AuthorizeOciKeyFileFallbacksRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> UnverifiedOciKeyFileFallbacksResponse:
    """Authorize the named oci_key_file fallback targets on one key or team. Returns what is still unverified."""
    _require_proxy_admin(user_api_key_dict)
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    table, id_column, alias_column = _TABLES[data.scope]
    async with _prisma_client().db.tx() as tx:
        locked: Final = _ROWS.validate_python(
            await tx.query_raw(  # pyright: ignore[reportUnknownMemberType]  # untyped prisma client
                f"SELECT {id_column} AS row_id, {alias_column} AS alias, router_settings FROM {table} "
                f"WHERE {id_column} = $1 FOR UPDATE",
                data.id,
            )
            or []
        )
        if not locked:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail={"error": f"No {data.scope} {data.id}."})
        try:
            authorized: Final = authorize_oci_key_file_fallbacks(locked[0].get("router_settings"), data.digests)
        except ValueError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": str(e)}) from e
        await tx.execute_raw(  # pyright: ignore[reportUnknownMemberType]  # untyped prisma client
            f"UPDATE {table} SET router_settings = $1::jsonb WHERE {id_column} = $2", safe_dumps(authorized), data.id
        )
    alias: Final = locked[0].get("alias")
    if data.scope == "key":
        await delete_cache_key_object(
            hashed_token=data.id, user_api_key_cache=user_api_key_cache, proxy_logging_obj=proxy_logging_obj
        )
    else:
        await delete_cache_team_object(
            team_id=data.id,
            team_alias=alias if isinstance(alias, str) else None,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    remaining: Final = _unverified_row(data.scope, {**locked[0], "router_settings": authorized})
    return UnverifiedOciKeyFileFallbacksResponse(rows=(remaining,) if remaining is not None else ())
