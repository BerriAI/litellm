"""OpenSandbox Exchange: return the approved header for one outbound request from a granted sandbox."""

import asyncio
import os
from collections.abc import Mapping
from functools import lru_cache
from typing import Annotated, Final, Protocol

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper
from litellm.proxy.credential_endpoints.scoped import MemberLoader, members, repository, router, usable
from litellm.proxy.credential_endpoints.targets import PLACEHOLDER, Target, resolver_endpoint
from litellm.repositories.scoped_credentials_repository import ScopedCredentialsRepository

_FORBIDDEN_HEADERS: Final = frozenset(
    ("x-http-method-override", "x-method-override", "x-http-method", "x-original-url", "x-rewrite-url", "cookie")
)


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
    credential: str = Field(pattern=r"^cred-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$")
    binding: str = Field(min_length=1, max_length=256)
    destination: Destination
    request: Outbound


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
    if dest.scheme != "https" or dest.sni != target.host:
        raise HTTPException(403, "Invalid destination")
    authorities: Final = {target.host, f"{target.host}:443"}
    if dest.authority not in authorities or request.host not in authorities:
        raise HTTPException(403, "Invalid authority")
    if request.method != target.method or request.path != target.route(resource):
        raise HTTPException(403, "Invalid operation")
    headers: Final = {name.lower(): value for name, value in request.headers.items()}
    if len(headers) != len(request.headers) or _FORBIDDEN_HEADERS & headers.keys():
        raise HTTPException(403, "Unsupported request header")
    for name in ("authorization", "x-api-key"):
        if name in headers and (name != target.header.lower() or headers[name] != target.header_value(PLACEHOLDER)):
            raise HTTPException(403, "Unexpected identity")


def caller(endpoint: str, jwks: str, credential: str, subject: str) -> str:
    try:
        from opensandbox.resolver_auth import VerifyError
    except ImportError:
        raise HTTPException(503, "Resolver authentication unavailable") from None
    try:
        return verifier(endpoint, jwks).verify_caller(credential, document_subject=subject)
    except (ValueError, OSError):
        raise HTTPException(503, "Resolver configuration unavailable") from None
    except VerifyError as exc:
        verbose_proxy_logger.warning("Credential caller rejected: %s", exc.code)
        if exc.code == "unknown_kid" and exc.__cause__ is not None:
            raise HTTPException(503, "Egress caller verification unavailable") from None
        raise HTTPException(403, "Invalid egress caller") from None


async def verified(request: Request) -> Exchange:
    endpoint: Final = resolver_endpoint()
    jwks: Final = os.getenv("LITELLM_CREDENTIAL_JWKS", "")
    if not endpoint or not jwks:
        raise HTTPException(404, "Unavailable")
    try:
        exchange: Final = Exchange.model_validate_json(await request.body())
    except ValidationError:
        raise HTTPException(400, "Invalid resolver request") from None
    token: Final = request.headers.get("OpenSandbox-Egress-Credential", "")
    if await asyncio.to_thread(caller, endpoint, jwks, token, exchange.subject) != exchange.subject:
        raise HTTPException(403, "Wrong sandbox")
    return exchange


@router.post("/resolve", include_in_schema=False)
async def exchange_headers(
    exchange: Annotated[Exchange, Depends(verified)],
    store: Annotated[ScopedCredentialsRepository, Depends(repository)],
    load: Annotated[MemberLoader, Depends(members)],
) -> JSONResponse:
    row: Final = await store.granted(exchange.subject, exchange.credential.removeprefix("cred-"))
    if row is None:
        raise HTTPException(403, "Credential unavailable")
    grantee: Final = await load(str(row["grantee"]), False)
    target: Final = usable(row, grantee)
    resource: Final = row["resource"]
    if target is None or not isinstance(row["encrypted"], str) or not (resource is None or isinstance(resource, str)):
        raise HTTPException(403, "Credential unavailable")
    check_destination(target, resource, exchange)
    value: Final = decrypt_value_helper(row["encrypted"], "scoped credential")
    if not value:
        raise HTTPException(403, "Credential unavailable")
    verbose_proxy_logger.info(
        "Scoped credential used id=%s sandbox=%s by=%s", row["id"], exchange.subject, grantee.user
    )
    return JSONResponse({"headers": {target.header: target.header_value(value)}}, headers={"Cache-Control": "no-store"})
