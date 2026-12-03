import base64
import json
import secrets
from collections.abc import Sequence
from typing import Annotated, Final, Literal, TypeAlias
from urllib.parse import urlsplit
from uuid import UUID

from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from litellm.llms.base_llm.auth.jwt_signing import rfc7638_thumbprint
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.db.connected_apps import ConnectedAppRepository, PublicKey

router: Final = APIRouter(prefix="/connected_apps", tags=["connected apps"], include_in_schema=False)

Scope: TypeAlias = Literal[
    "identity:read",
    "models:read",
    "models:invoke",
    "mcp:read",
    "mcp:invoke",
    "skills:read",
    "agents:read",
    "agents:invoke",
]
B64Url32: TypeAlias = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{43}$")]
ClientId: TypeAlias = Annotated[str, Field(pattern=r"^llmca_client_[A-Za-z0-9_-]{43}$")]


def _b64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode().rstrip("=")


def _p256_coordinate(value: str) -> int:
    decoded: Final = base64.urlsafe_b64decode(value + "=")
    if _b64url(decoded) != value:
        raise ValueError("The JWK coordinates must be canonical base64url")
    return int.from_bytes(decoded, "big")


class PublicJwk(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    kty: Literal["EC"]
    crv: Literal["P-256"]
    x: B64Url32
    y: B64Url32

    def enrolled_key(self, jkt: str) -> PublicKey:
        key: Final = ec.EllipticCurvePublicNumbers(
            _p256_coordinate(self.x), _p256_coordinate(self.y), ec.SECP256R1()
        ).public_key()
        if rfc7638_thumbprint(key) != jkt:
            raise ValueError("The JWK thumbprint does not match its public key")
        return PublicKey(jkt, json.dumps(self.model_dump(), separators=(",", ":"), sort_keys=True))


class RegistrationBundle(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    protocol_version: Literal[1]
    installation_id: Annotated[UUID, Field(strict=False)]
    redirect_uri: str
    client_auth_jwk: PublicJwk
    client_auth_jkt: B64Url32
    dpop_jwk: PublicJwk
    dpop_jkt: B64Url32

    @field_validator("protocol_version", mode="before")
    @classmethod
    def _protocol_version(cls, version: object) -> object:
        if type(version) is not int:
            raise ValueError("The protocol version must be the integer 1")
        return version

    @field_validator("redirect_uri")
    @classmethod
    def _https_callback(cls, value: str) -> str:
        url: Final = urlsplit(value)
        error: Final = "Use an absolute HTTPS callback without credentials or a fragment"
        if not value.startswith("https://") or not url.hostname:
            raise ValueError(error)
        if url.username is not None or url.password is not None:
            raise ValueError(error)
        if "#" in value or "\\" in value or any(not 32 < ord(char) < 127 for char in value):
            raise ValueError(error)
        if url.port == 0:
            raise ValueError(error)
        return value

    @model_validator(mode="after")
    def _verify_keys(self) -> "RegistrationBundle":
        self.client_auth_jwk.enrolled_key(self.client_auth_jkt)
        self.dpop_jwk.enrolled_key(self.dpop_jkt)
        if self.client_auth_jkt == self.dpop_jkt:
            raise ValueError("Client authentication and DPoP must use different keys")
        return self


class ClientApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    registration: RegistrationBundle
    scopes: Annotated[Sequence[Scope], Field(min_length=1)]
    allowed_team_ids: Sequence[Annotated[str, Field(min_length=1)]] | None
    allow_personal_context: bool

    @model_validator(mode="after")
    def _reject_duplicates(self) -> "ClientApprovalRequest":
        if len(set(self.scopes)) != len(self.scopes):
            raise ValueError("Scopes must be distinct")
        if self.allowed_team_ids is not None and len(set(self.allowed_team_ids)) != len(self.allowed_team_ids):
            raise ValueError("Team IDs must be distinct")
        return self


class ClientApprovalResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    client_id: str
    installation_id: UUID


class ClientKeyUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    kind: Literal["client_auth", "dpop"]
    jwk: PublicJwk
    jkt: B64Url32

    @model_validator(mode="after")
    def _verify_key(self) -> "ClientKeyUpdateRequest":
        self.jwk.enrolled_key(self.jkt)
        return self


def _require_feature() -> None:
    from litellm.proxy.proxy_server import general_settings_view

    if general_settings_view().get("enable_connected_apps") is not True:
        raise HTTPException(404, "Connected apps are disabled")


def _require_admin(
    _enabled: Annotated[None, Depends(_require_feature)],
    auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> UserAPIKeyAuth:
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        raise HTTPException(403, "Only proxy admins can manage connected apps")
    return auth


def _repository() -> ConnectedAppRepository:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(503, "Connected-app storage is unavailable")
    return ConnectedAppRepository(prisma_client)


Admin: TypeAlias = Annotated[UserAPIKeyAuth, Depends(_require_admin)]
Repository: TypeAlias = Annotated[ConnectedAppRepository, Depends(_repository)]


@router.post("/clients", status_code=201)
async def register_client(body: ClientApprovalRequest, actor: Admin, repo: Repository) -> ClientApprovalResponse:
    bundle: Final = body.registration
    client_id: Final = "llmca_client_" + secrets.token_urlsafe(32)
    if not await repo.register(
        client_id=client_id,
        installation_id=str(bundle.installation_id),
        redirect_uri=bundle.redirect_uri,
        scopes=body.scopes,
        team_ids=body.allowed_team_ids,
        allow_personal=body.allow_personal_context,
        client_auth=bundle.client_auth_jwk.enrolled_key(bundle.client_auth_jkt),
        dpop=bundle.dpop_jwk.enrolled_key(bundle.dpop_jkt),
        actor_id=actor.user_id,
    ):
        raise HTTPException(409, "This installation is already registered")
    return ClientApprovalResponse(client_id=client_id, installation_id=bundle.installation_id)


@router.post("/clients/{client_id}/keys", status_code=204)
async def update_client_key(
    client_id: ClientId, body: ClientKeyUpdateRequest, actor: Admin, repo: Repository
) -> Response:
    result: Final = await repo.revise_key(client_id, body.kind, body.jwk.enrolled_key(body.jkt), actor.user_id)
    if result == "not_found":
        raise HTTPException(404, "No active connected client has that ID")
    if result == "conflict":
        raise HTTPException(409, "The key conflicts with an enrolled key or an active overlap")
    return Response(status_code=204)


@router.post("/clients/{client_id}/disable", status_code=204)
async def disable_client(client_id: ClientId, actor: Admin, repo: Repository) -> Response:
    await repo.disable(client_id, actor.user_id)
    return Response(status_code=204)
