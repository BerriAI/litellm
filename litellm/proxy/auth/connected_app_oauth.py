import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from starlette.datastructures import FormData

from litellm.proxy.auth.connected_app_proofs import InvalidProof
from litellm.proxy.db.connected_app_tokens import (
    InvalidClient,
    InvalidGrant,
    authenticate_client,
    exchange_code,
    refresh_grant,
    revoke_grant,
)
from litellm.proxy.db.connected_apps import ConnectedAppPolicyUnavailable, ConnectedAppRepository
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

router = APIRouter(prefix="/connected_apps", include_in_schema=False)
CLIENT_PREFIX = "llmca_client_"
_RESERVED_PREFIXES = (CLIENT_PREFIX, "llmca_at_", "llmca_code_", "llmca_rt_")
_NO_STORE = {"Cache-Control": "no-store"}
_ASSERTION_TYPE = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
_MARKER = {"x-litellm-connected-app-admission": "denied"}
_CONTRACT = json.loads(Path(__file__).with_name("connected_app_v1.schema.json").read_text(encoding="utf-8"))
_CAPABILITY_PROPERTIES = _CONTRACT["$defs"]["Capability"]["properties"]
RELEASE_GATES_PASSED = False
_QUALIFICATION_MODE = "LITELLM_CONNECTED_APPS_QUALIFICATION_MODE"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_logger = logging.getLogger(__name__)
_qualification_issuer: str | None = None


class InvalidRequest(ValueError):
    pass


def reserved_value(value: object) -> bool:
    return isinstance(value, str) and value.startswith(_RESERVED_PREFIXES)


def has_protocol_proof(request: Request) -> bool:
    return any(name == b"dpop" for name, _ in getattr(request, "scope", {}).get("headers", ()))


def feature_enabled() -> bool:
    from litellm.proxy.proxy_server import general_settings

    return general_settings.get("enable_connected_apps") is True


def connected_execution_enabled() -> bool:
    return feature_enabled() and (
        RELEASE_GATES_PASSED or (_qualification_issuer is not None and configured_issuer() == _qualification_issuer)
    )


def configured_issuer() -> str:
    from litellm.proxy.mcp_server.oauth_utils import configured_proxy_base_url

    issuer = configured_proxy_base_url()
    if issuer is None:
        raise ConnectedAppPolicyUnavailable("Set PROXY_BASE_URL to the Gateway's public HTTPS URL")
    try:
        url = urlsplit(issuer)
        if url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None:
            raise ValueError
    except ValueError as exc:
        raise ConnectedAppPolicyUnavailable("The Gateway public URL must use HTTPS") from exc
    return issuer


def repository() -> ConnectedAppRepository:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise ConnectedAppPolicyUnavailable("Connected application storage is unavailable")
    return ConnectedAppRepository(prisma_client)


def _is_loopback_issuer(issuer: str) -> bool:
    url = urlsplit(issuer)
    return url.scheme == "https" and url.hostname in _LOOPBACK_HOSTS and url.username is None and url.password is None


async def initialize_local_qualification(startup_digest: str | None) -> None:
    global _qualification_issuer
    _qualification_issuer = None
    if os.environ.get(_QUALIFICATION_MODE) != "local" or not feature_enabled():
        return
    issuer = configured_issuer()
    if not _is_loopback_issuer(issuer):
        raise RuntimeError(f"{_QUALIFICATION_MODE}=local requires an HTTPS loopback PROXY_BASE_URL")
    if not startup_digest:
        raise RuntimeError("Local qualification requires a fingerprinted startup configuration")
    _logger.warning("CONNECTED APPS LOCAL QUALIFICATION MODE: release gates have not passed. Do not expose this proxy.")
    async with repository().transaction() as tx:
        updated = await tx.execute_raw(
            """INSERT INTO "LiteLLM_ConnectedAppGateway" AS gateway
                   (instance_id, issuer, resource, approved_config_digest)
               VALUES ($1::text::uuid, $2, $2, $3)
               ON CONFLICT (singleton) DO UPDATE SET issuer = EXCLUDED.issuer, resource = EXCLUDED.resource,
                   approved_config_digest = EXCLUDED.approved_config_digest
               WHERE ((gateway.issuer IS NULL AND gateway.resource IS NULL)
                       OR (gateway.issuer = $2 AND gateway.resource = $2))
                 AND (gateway.approved_config_digest IS NULL OR gateway.approved_config_digest = $3)""",
            str(uuid4()),
            issuer,
            startup_digest,
        )
        if updated != 1:
            raise RuntimeError("Local qualification requires a disposable database with a matching issuer and config")
    _qualification_issuer = issuer


def capability(issuer: str, instance_id: str) -> dict[str, object]:
    return {
        **{key: value["const"] for key, value in _CAPABILITY_PROPERTIES.items() if "const" in value},
        **({"qualification": True} if issuer == _qualification_issuer else {}),
        "issuer": issuer,
        "resource": issuer,
        "gateway_instance_id": instance_id,
        "authorization_endpoint": f"{issuer}/authorize",
        "token_endpoint": f"{issuer}/token",
        "revocation_endpoint": f"{issuer}/revoke",
        "pairing_verification_endpoint": f"{issuer}/connected_apps/pairing/verify",
        "identity_endpoint": f"{issuer}/connected_apps/me",
    }


async def advertised_capability() -> dict[str, object] | None:
    if not feature_enabled() or (not RELEASE_GATES_PASSED and _qualification_issuer is None):
        return None
    try:
        issuer = configured_issuer()
        qualification = issuer == _qualification_issuer
        if not RELEASE_GATES_PASSED and not qualification:
            return None
        async with repository().transaction() as tx:
            row = await tx.query_first(
                """SELECT instance_id::text FROM "LiteLLM_ConnectedAppGateway"
                   WHERE singleton AND issuer = $1 AND resource = $1
                     AND ($2::boolean OR approved_config_digest IS NOT NULL)""",
                issuer,
                qualification,
            )
    except ConnectedAppPolicyUnavailable:
        return None
    return capability(issuer, str(row["instance_id"])) if row is not None else None


def _oauth_error(code: str, status: int) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status, headers=_NO_STORE)


def _single_proof(request: Request) -> str:
    proofs = request.headers.getlist("dpop")
    if len(proofs) != 1 or not proofs[0]:
        raise InvalidProof("One DPoP header is required")
    return proofs[0]


def _form_values(form: FormData) -> dict[str, str]:
    fields: dict[str, str] = {}
    for name, value in form.multi_items():
        if name in fields or not isinstance(value, str) or not value:
            raise InvalidRequest("Unexpected form value")
        fields[name] = value
    return fields


def _form_spec(form: FormData, operation: Literal["verify", "token", "revoke"]) -> dict[str, str]:
    fields = _form_values(form)
    required = {"client_id", "client_assertion_type", "client_assertion"}
    optional: set[str] = set()
    if operation == "verify":
        required |= {"installation_id", "protocol_version"}
        if fields.get("protocol_version") != "1":
            raise InvalidRequest("Unsupported protocol version")
    elif operation == "revoke":
        required.add("token")
        optional.add("token_type_hint")
        if fields.get("token_type_hint", "refresh_token") != "refresh_token":
            raise InvalidRequest("Unsupported token type")
    else:
        required |= {"grant_type", "resource"}
        if fields.get("grant_type") == "authorization_code":
            required |= {"code", "redirect_uri", "code_verifier"}
            if not re.fullmatch(r"[A-Za-z0-9._~-]{43,128}", fields.get("code_verifier", "")):
                raise InvalidRequest("Invalid PKCE verifier")
        elif fields.get("grant_type") == "refresh_token":
            required.add("refresh_token")
        else:
            raise InvalidRequest("Unsupported grant type")
    if not required <= fields.keys() or fields.keys() - required - optional:
        raise InvalidRequest("Unexpected form fields")
    if fields["client_assertion_type"] != _ASSERTION_TYPE or not re.fullmatch(
        r"llmca_client_[A-Za-z0-9_-]{43}", fields["client_id"]
    ):
        raise InvalidClient("Invalid connected client")
    return fields


async def authenticated_protocol(
    request: Request,
    form: FormData,
    operation: Literal["verify", "token", "revoke"],
) -> Response:
    if not feature_enabled():
        return _oauth_error("invalid_request", 404)
    try:
        if request.headers.get("content-type", "").split(";", 1)[0].lower() != "application/x-www-form-urlencoded":
            raise InvalidRequest("Expected a URL-encoded form")
        if request.headers.getlist("authorization"):
            raise InvalidRequest("Unexpected authorization header")
        fields = _form_spec(form, operation)
        proof = _single_proof(request)
        issuer = configured_issuer()
        suffix = "/connected_apps/pairing/verify" if operation == "verify" else f"/{operation}"

        async def run(tx: "PrismaTransaction") -> Response:
            client = await authenticate_client(
                tx,
                client_id=fields["client_id"],
                assertion=fields["client_assertion"],
                dpop=proof,
                issuer=issuer,
                endpoint=issuer + suffix,
            )
            if operation == "verify":
                if fields["installation_id"] != client["installation_id"]:
                    raise InvalidClient("Installation ID does not match")
                approved = await tx.execute_raw(
                    """UPDATE "LiteLLM_ConnectedAppGateway" SET issuer = $1, resource = $1
                       WHERE instance_id = $2::text::uuid
                         AND ((issuer IS NULL AND resource IS NULL) OR (issuer = $1 AND resource = $1))""",
                    issuer,
                    client["gateway_id"],
                )
                if approved != 1:
                    raise ConnectedAppPolicyUnavailable("Public URL does not match the Gateway identity")
                content = {
                    "client_id": fields["client_id"],
                    "installation_id": fields["installation_id"],
                    "connected_apps": capability(issuer, str(client["gateway_id"])),
                }
            elif operation == "revoke":
                await revoke_grant(tx, fields["client_id"], fields["token"])
                return Response(status_code=200, headers=_NO_STORE)
            elif fields["resource"] != issuer:
                return _oauth_error("invalid_target", 400)
            elif fields["grant_type"] == "authorization_code":
                content = await exchange_code(
                    tx,
                    client=client,
                    code=fields["code"],
                    redirect_uri=fields["redirect_uri"],
                    resource=fields["resource"],
                    verifier=fields["code_verifier"],
                    issuer=issuer,
                )
            else:
                content = await refresh_grant(
                    tx,
                    client=client,
                    refresh_token=fields["refresh_token"],
                    resource=fields["resource"],
                    issuer=issuer,
                )
            return JSONResponse(content, headers=_NO_STORE)

        repo = repository()
        if operation == "token":
            return await repo.issue(run)
        async with repo.transaction() as tx:
            return await run(tx)
    except InvalidClient:
        return _oauth_error("invalid_client", 401)
    except InvalidRequest:
        return _oauth_error("invalid_request", 400)
    except InvalidProof:
        return _oauth_error("invalid_dpop_proof", 400)
    except InvalidGrant:
        return _oauth_error("invalid_grant", 400)
    except ConnectedAppPolicyUnavailable:
        return _oauth_error("temporarily_unavailable", 503)
    except Exception as exc:
        if PrismaDBExceptionHandler.is_database_outage_in_chain(exc):
            return _oauth_error("temporarily_unavailable", 503)
        raise


@router.post("/pairing/verify")
async def verify_pairing(request: Request) -> Response:
    return await authenticated_protocol(request, await request.form(), "verify")


def resource_error(request: Request, code: str, status: int, challenge: str | None = None) -> JSONResponse:
    admission_headers = {**_MARKER, **({"WWW-Authenticate": challenge} if challenge is not None else {})}
    request.state.connected_app_admission_headers = tuple(
        (name.lower().encode("ascii"), value.encode("ascii")) for name, value in admission_headers.items()
    )
    error = {"code": code, "message": code.replace("_", " "), "retryable": status == 503}
    return JSONResponse({"error": error}, status_code=status, headers={**_NO_STORE, **admission_headers})


@router.get("/me")
async def connected_me(request: Request) -> Response:
    from litellm.proxy.auth.connected_app_admission import (
        ConnectedRoute,
        ConnectedScopeDenied,
        admit_connected_request,
    )
    from litellm.proxy.proxy_server import general_settings

    if not feature_enabled():
        return resource_error(request, "gateway_capability_unsupported", 404)
    try:
        if request.query_params:
            return resource_error(request, "invalid_request", 400)
        custom_header = general_settings.get("litellm_key_header_name")
        decision = await admit_connected_request(
            request, ConnectedRoute.IDENTITY, custom_header if isinstance(custom_header, str) else None
        )
        record = decision.record
        deadline = record["expires_at"]
        if not isinstance(deadline, str):
            raise ConnectedAppPolicyUnavailable("No authoritative grant deadline")
        identity = {
            "issuer": record["issuer"],
            "gateway_instance_id": record["gateway_id"],
            "grant_id": record["grant_id"],
            "sub": record["subject_id"],
            "team_id": record["team_id"],
            "team_incarnation_id": record["team_incarnation_id"],
            "context_kind": "personal" if record["team_id"] is None else "team",
            "grant_expires_at": datetime.fromisoformat(deadline).isoformat(),
        }
        if record["display_name"]:
            identity["display_name"] = record["display_name"]
        await decision.verify_current()
        return JSONResponse(identity, headers=_NO_STORE)
    except ConnectedScopeDenied as exc:
        return resource_error(
            request, "gateway_permission_denied", 403, f'DPoP error="insufficient_scope", scope="{exc.required_scope}"'
        )
    except InvalidGrant:
        return resource_error(request, "reauthorization_required", 401, 'DPoP error="invalid_token", algs="ES256"')
    except InvalidProof:
        return resource_error(request, "invalid_dpop_proof", 401, 'DPoP error="invalid_dpop_proof", algs="ES256"')
    except ConnectedAppPolicyUnavailable:
        return resource_error(request, "gateway_policy_unavailable", 503)
    except Exception as exc:
        if PrismaDBExceptionHandler.is_database_outage_in_chain(exc):
            return resource_error(request, "gateway_policy_unavailable", 503)
        raise
