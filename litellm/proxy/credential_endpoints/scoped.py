"""Credentials a signed-in user saves for a registered HTTPS operation, and the sandboxes that may use them."""

import uuid
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Annotated, Final, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LiteLLM_TeamTable, LiteLLM_UserTable, UserAPIKeyAuth
from litellm.proxy.auth.route_checks import SCOPED_CREDENTIAL_PATH
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.credential_endpoints.targets import Target, registered_targets, resolver_endpoint
from litellm.proxy.db.scheduled_job_runs import IntervalSchedule, JobResult, ScheduledJob
from litellm.proxy.management.teams.authz import TEAM_ADMIN_ONLY, TeamAccess
from litellm.proxy.management.teams.dependencies import get_team_access
from litellm.proxy.mcp_server.bridge_token_flow import load_active_user_by_id
from litellm.repositories.scoped_credentials_repository import EligibleCredential, ScopedCredentialsRepository
from litellm.repositories.team_repository import TeamRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter()
_ID: Final = r"^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$"


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Value(_Body):
    value: SecretStr = Field(min_length=1, max_length=16384)


class NewCredential(Value):
    name: str = Field(min_length=1, max_length=100)
    target: str
    team_id: str | None = Field(default=None, min_length=1, max_length=128)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class GrantRequest(_Body):
    id: str = Field(pattern=_ID)
    resource: str | None = None


class SandboxGrants(_Body):
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    credentials: tuple[GrantRequest, ...] = Field(max_length=50)


class CredentialId(_Body):
    id: str


class CredentialSummary(CredentialId):
    name: str
    target: str
    team_id: str | None
    expires: str | None
    manage: bool


class CredentialList(_Body):
    resolver: str | None
    teams: tuple[str, ...]
    targets: tuple[Target, ...]
    credentials: tuple[CredentialSummary, ...]


class Rule(CredentialId):
    host: str
    method: str
    path: str


class GrantResult(_Body):
    resolver: str | None
    rules: tuple[Rule, ...]


@dataclass(frozen=True, slots=True)
class Member:
    user: str
    team: str | None
    managed: str | None


_Auth: TypeAlias = Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]


async def user_record(auth: _Auth) -> LiteLLM_UserTable | str | None:
    return await load_active_user_by_id(auth.user_id, source="database") if auth.user_id else None


def database() -> "PrismaClient":
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # proxy_server imports this module

    if prisma_client is None:
        raise HTTPException(503, "Credential storage unavailable")
    return prisma_client


async def selected_team(auth: _Auth) -> LiteLLM_TeamTable | None:
    if not auth.team_id:
        return None
    return await TeamRepository(database(), use_writer=True).find_by_id(auth.team_id)


async def member(
    auth: _Auth,
    user: Annotated[LiteLLM_UserTable | str | None, Depends(user_record)],
    team: Annotated[LiteLLM_TeamTable | None, Depends(selected_team)],
    access: Annotated[TeamAccess, Depends(get_team_access)],
) -> Member:
    if isinstance(user, str) and user != "no_active_key":
        raise HTTPException(503, "Credential storage unavailable")
    if user is None or isinstance(user, str):
        raise HTTPException(403, "Sign in with a LiteLLM account to use credentials.")
    if not auth.team_id:
        return Member(user.user_id, None, None)
    if team is None or team.blocked or auth.team_id not in user.teams:
        raise HTTPException(403, "Team unavailable")
    manage: Final = await access.allows(auth, team, TEAM_ADMIN_ONLY)
    return Member(user.user_id, auth.team_id, auth.team_id if manage else None)


async def repository() -> ScopedCredentialsRepository:
    return ScopedCredentialsRepository(database().writer_db)


_Member: TypeAlias = Annotated[Member, Depends(member)]
_Store: TypeAlias = Annotated[ScopedCredentialsRepository, Depends(repository)]


def current_target(row: EligibleCredential) -> Target | None:
    target: Final = registered_targets().get(row.target)
    return target if target and target.revision == row.policy else None


def encrypt(value: SecretStr) -> str:
    secret: Final = value.get_secret_value()
    if not secret.strip() or any(c in secret for c in ("\x00", "\r", "\n")):
        raise HTTPException(400, "Invalid credential")
    return encrypt_value_helper(secret)


@router.get("/credentials/scoped", include_in_schema=False)
async def list_scoped_credentials(
    caller: _Member, store: _Store, session_id: Annotated[str | None, Query(min_length=1, max_length=128)] = None
) -> CredentialList:
    rows: Final = await store.eligible(caller.user, caller.team, session_id)
    return CredentialList(
        resolver=resolver_endpoint(),
        teams=(caller.managed,) if caller.managed else (),
        targets=tuple(registered_targets().values()),
        credentials=tuple(
            CredentialSummary(
                id=row.id,
                name=row.name,
                target=row.target,
                team_id=row.team_id,
                expires=row.expires,
                manage=row.user_id == caller.user or (row.team_id is not None and row.team_id == caller.managed),
            )
            for row in rows
            if current_target(row)
        ),
    )


@router.post("/credentials/scoped", include_in_schema=False)
async def create_scoped_credential(body: NewCredential, caller: _Member, store: _Store) -> CredentialId:
    target: Final = registered_targets().get(body.target)
    if target is None:
        raise HTTPException(400, "Unregistered credential target")
    if body.team_id and (body.session_id or body.team_id != caller.managed):
        raise HTTPException(403, "Only an admin on the team can save a credential for it.")
    created: Final = str(uuid.uuid4())
    await store.create(
        credential_id=created,
        name=body.name,
        target=target.id,
        policy=target.revision,
        encrypted=encrypt(body.value),
        user=caller.user,
        team=body.team_id,
        session=body.session_id,
    )
    verbose_proxy_logger.info("Scoped credential created id=%s target=%s by=%s", created, target.id, caller.user)
    return CredentialId(id=created)


@router.patch(SCOPED_CREDENTIAL_PATH, include_in_schema=False)
async def rotate_scoped_credential(
    credential_id: uuid.UUID, body: Value, caller: _Member, store: _Store
) -> CredentialId:
    if not await store.rotate(str(credential_id), caller.user, caller.managed, encrypt(body.value)):
        raise HTTPException(404, "Credential not found")
    verbose_proxy_logger.info("Scoped credential rotated id=%s by=%s", credential_id, caller.user)
    return CredentialId(id=str(credential_id))


@router.delete(SCOPED_CREDENTIAL_PATH, include_in_schema=False)
async def delete_scoped_credential(credential_id: uuid.UUID, caller: _Member, store: _Store) -> CredentialId:
    if not await store.delete(str(credential_id), caller.user, caller.managed):
        raise HTTPException(404, "Credential not found")
    verbose_proxy_logger.info("Scoped credential deleted id=%s by=%s", credential_id, caller.user)
    return CredentialId(id=str(credential_id))


@router.put("/credentials/scoped/sandboxes/{sandbox_id}", include_in_schema=False)
async def grant_sandbox(
    sandbox_id: Annotated[str, Path(pattern=r"^[a-z0-9-]{1,128}$")], body: SandboxGrants, caller: _Member, store: _Store
) -> GrantResult:
    rows: Final = await store.eligible(caller.user, caller.team, body.session_id)
    targets: Final = {row.id: current_target(row) for row in rows}
    wanted: Final = {item.id: item.resource for item in body.credentials}
    rules: Final = {
        credential: Rule(id=credential, host=target.host, method=target.method, path=target.route(resource))
        for credential, resource in wanted.items()
        if (target := targets.get(credential))
    }
    applied: Final = await store.grant(sandbox_id, caller.user, {key: wanted[key] for key in rules})
    verbose_proxy_logger.info(
        "Scoped credentials granted sandbox=%s by=%s count=%d", sandbox_id, caller.user, len(applied)
    )
    return GrantResult(resolver=resolver_endpoint(), rules=tuple(rule for key, rule in rules.items() if key in applied))


async def expire_scoped_credentials(db: "PrismaClient") -> JobResult:
    await ScopedCredentialsRepository(db.writer_db).expire()
    return "SUCCEEDED"


CREDENTIAL_EXPIRY_JOB: Final = ScheduledJob(
    name="expire_scoped_credentials",
    lock_group="expire_scoped_credentials",
    schedule=lambda: IntervalSchedule(seconds=3600),
    lease=lambda: timedelta(minutes=5),
    run=expire_scoped_credentials,
)
