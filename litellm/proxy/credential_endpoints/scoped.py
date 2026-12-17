"""A trusted directory signs the current principal and exact operation for one installation."""

import base64
import hashlib
import hmac
import os
import time
import uuid
from collections.abc import Mapping
from typing import Final, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.proxy.credential_endpoints.pairing import connection
from litellm.proxy.credential_endpoints.targets import registered_targets, require_target
from litellm.repositories.scoped_credentials_repository import ScopedCredentialsRepository

router: Final = APIRouter()


class Principal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    installation: str = Field(min_length=1, max_length=128)
    user: str = Field(min_length=1, max_length=512)
    team: str | None = Field(default=None, min_length=1)
    organization: str | None = Field(default=None, min_length=1)
    admin: bool = False
    session: str | None = Field(default=None, min_length=1)
    run: str | None = Field(default=None, min_length=1)
    credential: str | None = Field(default=None, min_length=1)
    sandbox: str | None = Field(default=None, min_length=1)
    version: int | None = Field(default=None, ge=1)
    timestamp: int
    nonce: str = Field(pattern=r"^[a-f0-9]{32}$")


class Operation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    action: Literal[
        "list", "create", "remove", "end", "renew", "rotate", "pause", "resume", "delete", "targets", "check"
    ]
    name: str | None = Field(default=None, min_length=1, max_length=100)
    value: SecretStr | None = Field(default=None, min_length=1, max_length=16384)
    scope: Literal["user", "team", "organization"] = "user"
    temporary: bool = True
    use: Literal["tool", "shell"] | None = None
    env: str | None = Field(default=None, pattern=r"^[A-Z_][A-Z0-9_]{0,127}$")
    target: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")


def repository() -> ScopedCredentialsRepository:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(503, "Credential storage unavailable")
    return ScopedCredentialsRepository(prisma_client.writer_db)


def verify(header: str, body: bytes, purpose: str, key: str, installation: str, now: int) -> Principal:
    encoded, _, signature = header.partition(".")
    message: Final = f"{purpose}.{encoded}.{hashlib.sha256(body).hexdigest()}"
    expected: Final = hmac.digest(key.encode(), message.encode(), "sha256").hex()
    if len(key) < 32 or not signature.isascii() or not hmac.compare_digest(expected, signature):
        raise HTTPException(403, "Invalid credential assertion")
    try:
        actor: Final = Principal.model_validate_json(base64.urlsafe_b64decode(encoded + "==="))
    except ValueError:
        raise HTTPException(403, "Invalid credential assertion") from None
    if actor.installation != installation or abs(now - actor.timestamp) > 30:
        raise HTTPException(403, "Invalid credential assertion")
    return actor


@router.get("/credentials/public-key", include_in_schema=False)
async def public_key() -> JSONResponse:
    peer: Final = await connection()
    return JSONResponse(
        {"installation": peer.installation, "publicKey": peer.public_key}, headers={"Cache-Control": "no-store"}
    )


async def authenticate(header: str, body: bytes, purpose: str) -> Principal:
    if not header:
        raise HTTPException(403, "Missing credential assertion")
    peer: Final = await connection()
    actor: Final = verify(header, body, purpose, peer.signing_key, peer.installation, int(time.time()))
    if not await repository().consume(actor.nonce):
        raise HTTPException(403, "Credential assertion already used")
    return actor


def metadata(row: Mapping[str, object], actor: Principal) -> Mapping[str, object]:
    scope: Final = "user" if row["user_id"] else "team" if row["team_id"] else "organization"
    return {
        "id": row["id"],
        "name": row["name"],
        "scope": scope,
        "use": row["use"],
        "version": row["version"],
        "paused": row["paused"],
        "policy": row["policy"],
        "env": row["env"],
        "target": row["target"],
        "temporary": row["expires"] is not None,
        "expires": row["expires"],
        "manage": scope == "user" or actor.admin,
    }


def audit(actor: Principal, action: str, credential: str | None, scope: object = None) -> None:
    verbose_proxy_logger.info(
        "Scoped credential action=%s actor=%r installation=%r session=%r run=%r credential=%r scope=%r",
        action,
        actor.user,
        actor.installation,
        actor.session,
        actor.run,
        credential,
        scope,
    )


async def resolve(actor: Principal, use: str, target: str) -> str:
    if not actor.credential or not actor.session or not actor.run:
        raise HTTPException(403, "Missing active run")
    rows: Final = await repository().eligible(
        actor.installation,
        actor.user,
        actor.team,
        actor.organization,
        actor.session,
        actor.credential,
        use,
        target,
        True,
    )
    if not rows or rows[0]["version"] != actor.version or rows[0]["policy"] != require_target(use, target).revision:
        raise HTTPException(403, "Credential unavailable")
    if not isinstance(rows[0]["encrypted"], str):
        raise HTTPException(403, "Credential unavailable")
    value: Final = decrypt_value_helper(rows[0]["encrypted"], "scoped credential")
    if not value:
        raise HTTPException(403, "Credential unavailable")
    audit(actor, use, actor.credential, metadata(rows[0], actor)["scope"])
    return value


def encrypt(op: Operation) -> str:
    if not op.value:
        raise HTTPException(400, "Missing credential")
    value: Final = op.value.get_secret_value()
    if not value.strip() or any(c in value for c in ("\x00", "\r", "\n")):
        raise HTTPException(400, "Invalid credential")
    return encrypt_value_helper(value)


@router.post("/credentials/scoped", include_in_schema=False)
async def scoped_credentials(request: Request) -> JSONResponse:
    actor: Final = await authenticate(
        request.headers.get("x-scoped-assertion", ""), await request.body(), "credentials"
    )
    try:
        op: Final = Operation.model_validate_json(await request.body())
    except ValidationError:
        raise HTTPException(400, "Invalid credential operation") from None
    result: Final = await apply_operation(repository(), actor, op)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


def resolver_endpoint() -> str | None:
    # Only advertise Exchange to a paired caller. Use the same trusted audience
    # for discovery and verification, independent of request Host headers.
    if not os.getenv("LITELLM_CREDENTIAL_JWKS"):
        return None
    endpoint: Final = os.getenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT") or os.getenv("PROXY_BASE_URL", "")
    return endpoint.rstrip("/") if endpoint.startswith("https://") else None


async def _create_credential(db: ScopedCredentialsRepository, actor: Principal, op: Operation) -> Mapping[str, object]:
    if not actor.session:
        raise HTTPException(400, "Missing session")
    if not op.target or not op.use or not op.name:
        raise HTTPException(400, "Missing credential metadata")
    target: Final = require_target(op.use, op.target)
    if op.env and op.use != "shell":
        raise HTTPException(400, "Invalid environment alias")
    if op.scope != "user":
        membership: Final = actor.team if op.scope == "team" else actor.organization
        if not membership or op.temporary or not actor.admin:
            raise HTTPException(403, "Scope unavailable")
    created: Final = str(uuid.uuid4())
    await db.create(
        created,
        op.name,
        encrypt(op),
        actor.user,
        actor.installation,
        actor.user if op.scope == "user" else None,
        actor.team if op.scope == "team" else None,
        actor.organization if op.scope == "organization" else None,
        actor.session if op.temporary else None,
        op.use,
        op.target,
        target.revision,
        op.env,
    )
    audit(actor, op.action, created, op.scope)
    return {"id": created, "policy": target.revision, "version": 1}


async def apply_operation(db: ScopedCredentialsRepository, actor: Principal, op: Operation) -> Mapping[str, object]:
    if op.action == "targets":
        return {
            "resolver": resolver_endpoint(),
            "targets": [
                dict(t.model_dump(), host=t.authority, policy=t.revision) for t in registered_targets().values()
            ],
        }
    if op.action == "create":
        return await _create_credential(db, actor, op)
    if op.action in ("remove", "end", "renew"):
        if not actor.session or (op.action == "remove" and not actor.credential):
            raise HTTPException(400, "Missing session or attachment")
        await db.session(
            actor.installation,
            actor.user,
            actor.session,
            actor.credential if op.action == "remove" else None,
            op.action == "renew",
        )
        audit(actor, op.action, actor.credential)
        return {}
    rows: Final = await db.eligible(
        actor.installation,
        actor.user,
        actor.team,
        actor.organization,
        actor.session,
        actor.credential,
        op.use,
        op.target,
        False,
    )
    if op.action == "list":
        entries: Final = (metadata(row, actor) for row in rows)
        return {"items": [entry for entry in entries if not entry["paused"] or (not actor.session and entry["manage"])]}
    if not actor.credential or not rows:
        raise HTTPException(403, "Credential unavailable")
    item: Final = metadata(rows[0], actor)
    if op.action == "check":
        if item["paused"] or require_target(str(item["use"]), str(item["target"])).revision != item["policy"]:
            raise HTTPException(403, "Credential policy changed")
        return {"item": item}
    if not item["manage"] or item["temporary"]:
        raise HTTPException(403, "Cannot manage credential")
    if op.action in ("pause", "resume"):
        await db.set_paused(actor.credential, actor.user, op.action == "pause")
    else:
        await db.manage(actor.credential, actor.user, encrypt(op) if op.action == "rotate" else None)
    audit(actor, op.action, actor.credential, item["scope"])
    return {}


async def expire_scoped_credentials() -> None:
    await repository().expire()
