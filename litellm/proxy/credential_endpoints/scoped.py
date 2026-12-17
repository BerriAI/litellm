"""Credentials a signed-in user saves for a registered HTTPS operation, and the sandboxes that may use them."""

import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.credential_endpoints.targets import Target, registered_targets, resolver_endpoint
from litellm.proxy.mcp_server.bridge_token_flow import load_active_user_by_id
from litellm.repositories.scoped_credentials_repository import ScopedCredentialsRepository

router: Final = APIRouter()
_ID: Final = r"^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$"
_CredentialId: TypeAlias = Annotated[str, Path(pattern=_ID)]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Value(_Body):
    value: SecretStr = Field(min_length=1, max_length=16384)


class NewCredential(Value):
    name: str = Field(min_length=1, max_length=100)
    target: str
    team_id: str | None = None
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class GrantedCredential(_Body):
    id: str = Field(pattern=_ID)
    resource: str | None = None


class SandboxGrants(_Body):
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    credentials: tuple[GrantedCredential, ...] = Field(max_length=50)


@dataclass(frozen=True, slots=True)
class Member:
    user: str
    teams: Sequence[str]
    managed: Sequence[str] = ()


MemberLoader: TypeAlias = Callable[[str | None, bool], Awaitable[Member]]


async def load_member(user_id: str | None, admin: bool) -> Member:
    user: Final = await load_active_user_by_id(user_id) if user_id else None
    if user is None or isinstance(user, str):
        raise HTTPException(403, "Sign in with a LiteLLM account to use credentials.")
    return Member(user.user_id, tuple(user.teams), tuple(user.teams) if admin else ())


def members() -> MemberLoader:
    return load_member


async def member(
    auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)], load: Annotated[MemberLoader, Depends(members)]
) -> Member:
    return await load(auth.user_id, auth.user_role == LitellmUserRoles.PROXY_ADMIN)


async def repository() -> ScopedCredentialsRepository:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # proxy_server imports this module

    if prisma_client is None:
        raise HTTPException(503, "Credential storage unavailable")
    return ScopedCredentialsRepository(prisma_client.writer_db)


_Member: TypeAlias = Annotated[Member, Depends(member)]
_Store: TypeAlias = Annotated[ScopedCredentialsRepository, Depends(repository)]


def usable(row: Mapping[str, object], holder: Member) -> Target | None:
    target: Final = registered_targets().get(str(row["target"]))
    owned: Final = row["user_id"] == holder.user or row["team_id"] in holder.teams
    return target if target and owned and target.revision == row["policy"] else None


def encrypt(value: SecretStr) -> str:
    secret: Final = value.get_secret_value()
    if not secret.strip() or any(c in secret for c in ("\x00", "\r", "\n")):
        raise HTTPException(400, "Invalid credential")
    return encrypt_value_helper(secret)


@router.get("/scoped-credentials", include_in_schema=False)
async def list_scoped_credentials(
    caller: _Member, store: _Store, session_id: Annotated[str | None, Query(min_length=1, max_length=128)] = None
) -> Mapping[str, object]:
    rows: Final = await store.eligible(caller.user, caller.teams, session_id)
    return {
        "resolver": resolver_endpoint(),
        "teams": caller.managed,
        "targets": [target.model_dump() for target in registered_targets().values()],
        "credentials": [
            {
                "id": row["id"],
                "name": row["name"],
                "target": row["target"],
                "team_id": row["team_id"],
                "expires": row["expires"],
                "manage": row["user_id"] == caller.user or row["team_id"] in caller.managed,
            }
            for row in rows
            if usable(row, caller)
        ],
    }


@router.post("/scoped-credentials", include_in_schema=False)
async def create_scoped_credential(body: NewCredential, caller: _Member, store: _Store) -> Mapping[str, str]:
    target: Final = registered_targets().get(body.target)
    if target is None:
        raise HTTPException(400, "Unregistered credential target")
    if body.team_id and (body.session_id or body.team_id not in caller.managed):
        raise HTTPException(403, "Only an admin on the team can save a credential for it.")
    created: Final = str(uuid.uuid4())
    await store.create(
        created, body.name, target.id, target.revision, encrypt(body.value), caller.user, body.team_id, body.session_id
    )
    verbose_proxy_logger.info("Scoped credential created id=%s target=%s by=%s", created, target.id, caller.user)
    return {"id": created}


@router.patch("/scoped-credentials/{credential_id}", include_in_schema=False)
async def rotate_scoped_credential(
    credential_id: _CredentialId, body: Value, caller: _Member, store: _Store
) -> Mapping[str, str]:
    if not await store.rotate(credential_id, caller.user, caller.managed, encrypt(body.value)):
        raise HTTPException(404, "Credential not found")
    verbose_proxy_logger.info("Scoped credential rotated id=%s by=%s", credential_id, caller.user)
    return {"id": credential_id}


@router.delete("/scoped-credentials/{credential_id}", include_in_schema=False)
async def delete_scoped_credential(credential_id: _CredentialId, caller: _Member, store: _Store) -> Mapping[str, str]:
    if not await store.delete(credential_id, caller.user, caller.managed):
        raise HTTPException(404, "Credential not found")
    verbose_proxy_logger.info("Scoped credential deleted id=%s by=%s", credential_id, caller.user)
    return {"id": credential_id}


@router.put("/scoped-credentials/sandboxes/{sandbox_id}", include_in_schema=False)
async def grant_sandbox(
    sandbox_id: Annotated[str, Path(min_length=1, max_length=256)], body: SandboxGrants, caller: _Member, store: _Store
) -> Mapping[str, object]:
    rows: Final = await store.eligible(caller.user, caller.teams, body.session_id)
    targets: Final = {row["id"]: usable(row, caller) for row in rows}
    wanted: Final = {item.id: item.resource for item in body.credentials}
    rules: Final = [
        {"id": credential, "host": target.host, "method": target.method, "path": target.route(resource)}
        for credential, resource in wanted.items()
        if (target := targets.get(credential))
    ]
    granted: Final = [rule["id"] for rule in rules]
    await store.grant(sandbox_id, caller.user, granted, [wanted[credential] or "" for credential in granted])
    verbose_proxy_logger.info(
        "Scoped credentials granted sandbox=%s by=%s count=%d", sandbox_id, caller.user, len(rules)
    )
    return {"resolver": resolver_endpoint(), "rules": rules}


async def expire_scoped_credentials() -> None:
    await (await repository()).expire()
