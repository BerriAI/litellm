from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Annotated, Final, TypeAlias

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from litellm._uuid import uuid
from litellm.litellm_core_utils.duration_parser import duration_in_seconds
from litellm.proxy._types import GenerateKeyRequest, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.auth.v2.authentication import OwnerLookup
from litellm.proxy.auth.v2.bridge import evict, stored_owner
from litellm.proxy.auth.v2.grants import Grant, GrantAction, UserTarget, parse_grants, store_grants
from litellm.proxy.auth.v2.token import key_alias, mint
from litellm.proxy.deps.database import DatabaseDep
from litellm.proxy.list_api.common import PROBLEM_TYPE_BASE, ManagementProblem
from litellm.proxy.management_endpoints.key_management_endpoints import (
    enforce_custom_key_policy_on_personal_key,
    enforce_personal_key_request_policy,
    personal_key_settings,
)
from litellm.proxy.management_endpoints.management_v1.common import MANAGEMENT_V1_PREFIX
from litellm.repositories.personal_access_token_repository import (
    PersonalAccessTokenRepository,
    PersonalAccessTokenRow,
)
from litellm.types.proxy.auth.user_api_key_auth import hash_token
from litellm.types.proxy.management_endpoints.management_v1 import ProblemDetail

router: Final = APIRouter(prefix=f"{MANAGEMENT_V1_PREFIX}/personal_access_tokens", tags=["personal access tokens"])
_SETTINGS_A_TOKEN_CARRIES: Final = frozenset(("user_id", "key_alias", "duration"))


class PersonalAccessTokenCreate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=255, description="A label that tells this token apart from your others.")
    scopes: tuple[GrantAction, ...] = Field(
        min_length=1,
        description=(
            "What the token may do. `inference.invoke` calls models, `models.read` lists them, "
            "and `usage.read` reads your own usage."
        ),
    )
    duration: str | None = Field(
        default=None,
        description=(
            "How long the token lasts, such as `12h` or `30d`. Leave it out for a token that does not expire, "
            "unless the proxy caps how long keys may last."
        ),
    )

    @field_validator("scopes")
    @classmethod
    def _scopes_are_unique(cls, scopes: tuple[GrantAction, ...]) -> tuple[GrantAction, ...]:
        if len(frozenset(scopes)) != len(scopes):
            raise ValueError("each scope may be listed once")
        return scopes

    @field_validator("duration")
    @classmethod
    def _duration_is_a_positive_span(cls, duration: str | None) -> str | None:
        if duration is not None and duration_in_seconds(duration) <= 0:
            raise ValueError("duration must be longer than zero")
        return duration


class PersonalAccessToken(BaseModel):
    model_config = ConfigDict(frozen=True)

    token_id: str
    name: str
    grants: tuple[Grant, ...]
    expires_at: datetime | None
    created_at: datetime


class CreatedPersonalAccessToken(PersonalAccessToken):
    token: str = Field(description="The token itself. It is shown this once and never stored, so save it now.")


def _problem(status: int, slug: str, title: str, detail: str) -> ManagementProblem:
    return ManagementProblem(
        ProblemDetail(type=f"{PROBLEM_TYPE_BASE}{slug}", title=title, status=status, detail=detail)
    )


def _refusal_text(detail: object) -> str:
    match detail:
        case {"error": str() as message}:
            return message
        case _:
            return str(detail)


def _key_policy_problem(refusal: HTTPException) -> ManagementProblem:
    return _problem(
        refusal.status_code, "key-policy-refusal", "Refused by the key policy", _refusal_text(refusal.detail)
    )


async def get_personal_access_tokens(database: DatabaseDep) -> PersonalAccessTokenRepository:
    if database is None:
        raise _problem(503, "database-unavailable", "Database unavailable", "Personal access tokens need a database.")
    return PersonalAccessTokenRepository(database.prisma, use_writer=True)


def get_stored_owners() -> OwnerLookup:
    from litellm.proxy.proxy_server import (  # noqa: PLC0415  # proxy_server imports this module
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    return partial(
        stored_owner,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )


def get_now() -> datetime:
    return datetime.now(timezone.utc)


Caller: TypeAlias = Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
Tokens: TypeAlias = Annotated[PersonalAccessTokenRepository, Depends(get_personal_access_tokens)]
StoredOwners: TypeAlias = Annotated[OwnerLookup, Depends(get_stored_owners)]
Now: TypeAlias = Annotated[datetime, Depends(get_now)]


def _described(row: PersonalAccessTokenRow) -> PersonalAccessToken:
    return PersonalAccessToken(
        token_id=row.token_id,
        name=row.name,
        grants=parse_grants(row.grants),
        expires_at=row.expires_at,
        created_at=row.created_at,
    )


@router.post("", response_model=CreatedPersonalAccessToken, status_code=201)
async def create_personal_access_token(
    data: PersonalAccessTokenCreate, caller: Caller, tokens: Tokens, owners: StoredOwners, now: Now
) -> CreatedPersonalAccessToken:
    """Create a personal access token for yourself.

    A personal access token is a credential for a coding tool. It acts as you and can only do what its `scopes`
    name, which is to call the models you can call, list them, and read your own usage. It can never manage keys,
    users, or teams, and it never carries an admin role.

    A token is created only where you could create a personal virtual key, under the same key policy, and
    `upperbound_key_generate_params.duration` caps how long it lasts. It is also refused, with the 400 problem
    `key-limits-not-supported`, when that key would carry a limit a token cannot carry. Such a limit comes from
    the proxy's key defaults or caps, like a budget or a rate limit, or from your own key when it hands one to the
    keys it creates, like an IP allowlist.

    The response carries the token in `token`. It is shown this once and cannot be read back.
    """
    if caller.user_id is None:
        raise _problem(400, "caller-has-no-user", "Caller has no user", "This credential is not bound to a user.")
    token_id: Final = str(uuid.uuid4())
    key_request: Final = GenerateKeyRequest(
        user_id=caller.user_id, key_alias=key_alias(token_id), duration=data.duration
    )
    try:
        await enforce_personal_key_request_policy(caller, key_request)
        beyond_a_token: Final = personal_key_settings(key_request, caller) - _SETTINGS_A_TOKEN_CARRIES
        if not beyond_a_token:
            await enforce_custom_key_policy_on_personal_key(key_request, now)
    except HTTPException as refusal:
        raise _key_policy_problem(refusal) from refusal
    if beyond_a_token:
        raise _problem(
            400,
            "key-limits-not-supported",
            "Key limits not supported",
            "A key this credential creates would carry limits a personal access token cannot carry: "
            f"{', '.join(sorted(beyond_a_token))}.",
        )
    duration: Final = key_request.duration
    owner: Final = await owners(caller.user_id)
    if owner is None:
        raise _problem(
            400,
            "caller-user-not-found",
            "Caller's user not found",
            "This credential's user does not exist, and a personal access token needs an owner that exists.",
        )
    secret: Final = mint()
    row: Final = await tokens.create(
        token_id=token_id,
        token_hash=hash_token(secret),
        name=data.name,
        user_id=caller.user_id,
        owner_created_at=owner.created_at,
        grants=store_grants(Grant(action=scope, target=UserTarget(user_id=caller.user_id)) for scope in data.scopes),
        expires_at=None if duration is None else now + timedelta(seconds=duration_in_seconds(duration)),
    )
    return CreatedPersonalAccessToken(
        token_id=row.token_id,
        name=row.name,
        grants=parse_grants(row.grants),
        expires_at=row.expires_at,
        created_at=row.created_at,
        token=secret,
    )


@router.get("", response_model=tuple[PersonalAccessToken, ...])
async def list_personal_access_tokens(
    caller: Caller, tokens: Tokens, user_id: str | None = None
) -> tuple[PersonalAccessToken, ...]:
    """List your personal access tokens, newest first. A proxy admin may pass `user_id` to list another user's."""
    owner: Final = caller.user_id if user_id is None else user_id
    if owner is None:
        raise _problem(400, "caller-has-no-user", "Caller has no user", "This credential is not bound to a user.")
    if owner != caller.user_id and caller.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise _problem(403, "forbidden", "Forbidden", "Only a proxy admin may list another user's tokens.")
    return tuple(_described(row) for row in await tokens.list_for_user(owner))


@router.delete("/{token_id}", status_code=204)
async def revoke_personal_access_token(token_id: str, caller: Caller, tokens: Tokens) -> None:
    """Revoke a personal access token. A proxy admin may revoke any user's."""
    row: Final = await tokens.find_by_id(token_id)
    if row is None or (row.user_id != caller.user_id and caller.user_role != LitellmUserRoles.PROXY_ADMIN):
        raise _problem(404, "personal-access-token-not-found", "Personal access token not found", "No such token.")
    await tokens.delete(token_id)
    await evict(row.token_hash)
