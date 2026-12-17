"""OpenSandbox Exchange for the connected gateway and trusted sandbox issuer."""

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import time
from collections.abc import Mapping
from functools import lru_cache
from typing import Final, Protocol

import httpx2
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.proxy.credential_endpoints.pairing import connection
from litellm.proxy.credential_endpoints.scoped import Principal, resolve, resolver_endpoint, router
from litellm.proxy.credential_endpoints.targets import Target, require_target


class Destination(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    scheme: str
    authority: str
    sni: str


class Outbound(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    method: str
    host: str
    path: str
    headers: Mapping[str, str]


class Exchange(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    subject: str = Field(min_length=1, max_length=256)
    credential: str = Field(pattern=r"^run-[a-f0-9-]{36}$")
    binding: str = Field(pattern=r"^binding-[a-f0-9-]{36}$")
    destination: Destination
    request: Outbound


class Grant(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    user: str
    team: str | None
    organization: str | None
    session: str
    credential: str
    version: int
    target: str
    resource: str | None = None


class Verifier(Protocol):
    def verify_caller(self, credential: str, *, document_subject: str) -> str: ...


@lru_cache(maxsize=1)
def verifier(endpoint: str, jwks: str) -> Verifier:
    from opensandbox.resolver_auth import CredentialVaultCallerAuth, canonical_resolver_audience

    return CredentialVaultCallerAuth(
        jwks_base=jwks,
        expected_audience=canonical_resolver_audience(endpoint),
        allowed_pools=(),
        fetch_timeout=0.8,
        ca_cert=os.getenv("LITELLM_CREDENTIAL_JWKS_CA"),
    )


def check_destination(target: Target, resource: str | None, exchange: Exchange) -> None:
    dest, request = exchange.destination, exchange.request
    host: Final = target.host
    if target.use != "shell":
        raise HTTPException(403, "Invalid shell target")
    if dest.scheme != "https" or dest.sni != host:
        raise HTTPException(403, "Invalid destination")
    authorities: Final = {host, f"{host}:443"}
    if dest.authority not in authorities or request.host not in authorities:
        raise HTTPException(403, "Invalid authority")
    if request.method != target.method or request.path != target.route(resource):
        raise HTTPException(403, "Invalid operation")
    expected: Final = "Bearer moyai-placeholder" if target.header == "Authorization" else "moyai-placeholder"
    normalized: Final = {name.lower(): value for name, value in request.headers.items()}
    if len(normalized) != len(request.headers):
        raise HTTPException(403, "Ambiguous headers")
    for header, value in normalized.items():
        if header in (
            "x-http-method-override",
            "x-method-override",
            "x-http-method",
            "x-original-url",
            "x-rewrite-url",
            "cookie",
        ):
            raise HTTPException(403, "Unsupported request header")
        if header in ("authorization", "x-api-key") and (header != target.header.lower() or value != expected):
            raise HTTPException(403, "Unexpected identity")


async def active_grant(subject: str, run: str, binding: str) -> tuple[Principal, Grant]:
    peer: Final = await connection()
    installation: Final = peer.installation
    now: Final = int(time.time())
    nonce: Final = secrets.token_hex(16)
    body: Final = json.dumps(
        {
            "subject": subject,
            "run": run,
            "binding": binding,
            "installation": installation,
            "timestamp": now,
            "nonce": nonce,
        },
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest: Final = hashlib.sha256(body.encode()).hexdigest()
    signature: Final = hmac.digest(peer.signing_key.encode(), f"active.{digest}".encode(), "sha256").hex()
    async with httpx2.AsyncClient(timeout=1.0, trust_env=False) as client:
        response: Final = await client.post(
            f"{peer.url}/api/internal/credentials/active",
            content=body,
            headers={"content-type": "application/json", "x-scoped-signature": signature},
        )
    if response.status_code != 200:
        raise HTTPException(403 if response.status_code == 403 else 503, "Inactive credential")
    grant: Final = Grant.model_validate_json(response.content)
    actor: Final = Principal(
        user=grant.user,
        team=grant.team,
        organization=grant.organization,
        session=grant.session,
        installation=installation,
        run=run,
        timestamp=now,
        nonce=nonce,
        credential=grant.credential,
        version=grant.version,
    )
    return actor, grant


@router.post("/resolve", include_in_schema=False)
async def exchange_headers(request: Request) -> JSONResponse:
    endpoint: Final = resolver_endpoint()
    jwks: Final = os.getenv("LITELLM_CREDENTIAL_JWKS", "")
    if not endpoint or not jwks:
        raise HTTPException(404, "Unavailable")
    try:
        exchange: Final = Exchange.model_validate_json(await request.body())
    except ValidationError:
        raise HTTPException(400, "Invalid resolver request") from None
    try:
        from opensandbox.resolver_auth import VerifyError
    except ImportError:
        raise HTTPException(503, "Resolver authentication unavailable") from None
    try:
        caller: Final = verifier(endpoint, jwks)
        subject: Final = await asyncio.to_thread(
            caller.verify_caller,
            request.headers.get("OpenSandbox-Egress-Credential", ""),
            document_subject=exchange.subject,
        )
    except (ValueError, OSError):
        raise HTTPException(503, "Resolver configuration unavailable") from None
    except VerifyError as exc:
        verbose_proxy_logger.warning("Credential caller rejected: %s", exc.code)
        if exc.code == "unknown_kid" and exc.__cause__ is not None:
            raise HTTPException(503, "Egress caller verification unavailable") from None
        raise HTTPException(403, "Invalid egress caller") from None
    if subject != exchange.subject:
        raise HTTPException(403, "Wrong sandbox")
    try:
        actor, grant = await active_grant(exchange.subject, exchange.credential, exchange.binding)
        target: Final = require_target("shell", grant.target)
        check_destination(target, grant.resource, exchange)
        value: Final = await resolve(actor, "shell", target.id)
    except (KeyError, ValidationError, httpx2.HTTPError):
        raise HTTPException(503, "Credential resolver unavailable") from None
    return JSONResponse(
        {"headers": {target.header: f"Bearer {value}" if target.header == "Authorization" else value}},
        headers={"Cache-Control": "no-store"},
    )
