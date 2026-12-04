from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from re import fullmatch
from time import monotonic
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from litellm import BudgetExceededError
from litellm.litellm_core_utils.llm_cost_calc.guardrail_cost import is_str_keyed_dict
from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import get_request_route, is_unauthorized_error, pre_db_read_auth_checks
from litellm.proxy.auth.connected_app_oauth import (
    configured_issuer,
    connected_execution_enabled,
    repository,
    reserved_value,
    resource_error,
)
from litellm.proxy.auth.connected_app_proofs import InvalidProof
from litellm.proxy.db.connected_app_model_policy import read_registry_generation
from litellm.proxy.db.connected_app_model_policy import registry_generation as combine_registry_generation
from litellm.proxy.db.connected_app_tokens import (
    InvalidGrant,
    approved_scopes,
    check_access_revision,
    read_access_identity,
)
from litellm.proxy.db.connected_apps import ConnectedAppPolicyUnavailable
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.types.proxy.auth.special_headers import SpecialHeaders


class ConnectedRoute(Enum):
    IDENTITY = ("GET", "/connected_apps/me", "identity:read")
    MODELS = ("GET", "/v1/models", "models:read")
    CHAT = ("POST", "/v1/chat/completions", "models:invoke")
    RESPONSES = ("POST", "/v1/responses", "models:invoke")
    COMPACT = ("POST", "/v1/responses/compact", "models:invoke")
    MCP_LIST = ("GET", "/mcp-rest/tools/list", "mcp:read")
    MCP_CALL = ("POST", "/mcp-rest/tools/call", "mcp:invoke")
    SKILLS = ("GET", "/skill-hub/skills", "skills:read")
    SKILL = ("GET", "/skill-hub/skills/{name}", "skills:read")
    SKILL_ARCHIVE = ("GET", "/skill-hub/skills/{name}/archive", "skills:read")
    AGENTS = ("GET", "/v1/agents", "agents:read")
    AGENT_CARD = ("GET", "/a2a/{agent_id}/.well-known/agent-card.json", "agents:read")
    AGENT_LEGACY_CARD = ("GET", "/a2a/{agent_id}/.well-known/agent.json", "agents:read")
    AGENT_SEND = ("POST", "/a2a/{agent_id}", "agents:invoke")
    AGENT_MESSAGE_SEND = ("POST", "/a2a/{agent_id}/message/send", "agents:invoke")
    AGENT_V1_MESSAGE_SEND = ("POST", "/v1/a2a/{agent_id}/message/send", "agents:invoke")

    @property
    def required_scope(self) -> str:
        return self.value[2]


_ROUTES: Final = {(route.value[0], route.value[1]): route for route in ConnectedRoute}
CONNECTED_MODEL_ROUTES: Final = frozenset(
    {ConnectedRoute.MODELS, ConnectedRoute.CHAT, ConnectedRoute.RESPONSES, ConnectedRoute.COMPACT}
)
CONNECTED_SKILL_ROUTES: Final = frozenset({ConnectedRoute.SKILLS, ConnectedRoute.SKILL, ConnectedRoute.SKILL_ARCHIVE})
CONNECTED_MCP_ROUTES: Final = frozenset({ConnectedRoute.MCP_LIST, ConnectedRoute.MCP_CALL})
CONNECTED_AGENT_ROUTES: Final = frozenset(
    {
        ConnectedRoute.AGENTS,
        ConnectedRoute.AGENT_CARD,
        ConnectedRoute.AGENT_LEGACY_CARD,
        ConnectedRoute.AGENT_SEND,
        ConnectedRoute.AGENT_MESSAGE_SEND,
        ConnectedRoute.AGENT_V1_MESSAGE_SEND,
    }
)
_ALTERNATE_HEADERS: Final = SpecialHeaders.litellm_credential_header_names() - {"authorization"}
_PROTOCOL_PATHS: Final = frozenset({"/connected_apps/pairing/verify", "/token", "/revoke"})
_RESERVED_RESPONSE_HEADERS: Final = frozenset({b"x-litellm-connected-app-admission", b"dpop-nonce"})
_MAX_DECISION_SECONDS: Final = 25


class ConnectedScopeDenied(ValueError):
    def __init__(self, required_scope: str) -> None:
        super().__init__("Connected grant does not cover the requested route")
        self.required_scope = required_scope


class ConnectedAdmissionError(ProxyException):
    def __init__(self, error: str, status: int, challenge: str | None = None) -> None:
        super().__init__(message=error, type=error, param=None, code=status)
        self.error = error
        self.status = status
        self.challenge = challenge


def connected_admission_error(exc: Exception) -> ConnectedAdmissionError | None:
    from litellm.proxy.auth.auth_checks import OrganizationNotFoundError, RequiredPolicyRowMissing

    if isinstance(exc, ConnectedAdmissionError):
        return None
    if isinstance(exc, ConnectedScopeDenied):
        return ConnectedAdmissionError(
            "gateway_permission_denied", 403, f'DPoP error="insufficient_scope", scope="{exc.required_scope}"'
        )
    if isinstance(exc, InvalidGrant) or is_unauthorized_error(exc):
        return ConnectedAdmissionError("reauthorization_required", 401, 'DPoP error="invalid_token", algs="ES256"')
    if isinstance(exc, InvalidProof):
        return ConnectedAdmissionError("invalid_dpop_proof", 401, 'DPoP error="invalid_dpop_proof", algs="ES256"')
    if isinstance(
        exc, (ConnectedAppPolicyUnavailable, OrganizationNotFoundError, RequiredPolicyRowMissing)
    ) or PrismaDBExceptionHandler.is_database_outage_in_chain(exc):
        return ConnectedAdmissionError("gateway_policy_unavailable", 503)
    status_code: Final = (
        exc.status_code if isinstance(exc, HTTPException) else exc.code if isinstance(exc, ProxyException) else None
    )
    if str(status_code) == "403":
        return ConnectedAdmissionError("gateway_permission_denied", 403)
    if str(status_code) == "429" or isinstance(exc, BudgetExceededError):
        return ConnectedAdmissionError("rate_limit_exceeded", 429)
    if str(status_code) == "503":
        return ConnectedAdmissionError("gateway_policy_unavailable", 503)
    return None


@dataclass(frozen=True, slots=True)
class ConnectedDecision:
    record: Mapping[str, object]
    gateway_id: str
    authorization_revision: int
    validated_at: str
    admission_expires_at: str
    local_deadline: float
    database_generation: str | None = None

    @property
    def registry_generation(self) -> str:
        digest: Final = self.record.get("approved_config_digest")
        generation: Final = self.database_generation
        if generation is None or not isinstance(digest, str) or not digest:
            raise ConnectedAppPolicyUnavailable("No approved connected registry generation")
        return combine_registry_generation(generation, digest)

    def require_unexpired(self, now: float) -> None:
        if now >= self.local_deadline:
            raise ConnectedAppPolicyUnavailable("Connected application authorization decision is stale")

    async def verify_current(self) -> None:
        self.require_unexpired(monotonic())
        async with repository().transaction() as tx:
            await check_access_revision(
                tx,
                gateway_id=self.gateway_id,
                authorization_revision=self.authorization_revision,
                validated_at=self.validated_at,
                admission_expires_at=self.admission_expires_at,
            )
            if self.database_generation is not None and await read_registry_generation(tx) != self.database_generation:
                raise ConnectedAppPolicyUnavailable("Connected model registry is stale")
        self.require_unexpired(monotonic())


def connected_route(request: Request) -> ConnectedRoute | None:
    path: Final = get_request_route(request)
    if request.method == "GET":
        if fullmatch(r"/a2a/[^/]+/\.well-known/agent-card\.json", path):
            return ConnectedRoute.AGENT_CARD
        if fullmatch(r"/a2a/[^/]+/\.well-known/agent\.json", path):
            return ConnectedRoute.AGENT_LEGACY_CARD
        if fullmatch(r"/skill-hub/skills/[^/]+/archive", path):
            return ConnectedRoute.SKILL_ARCHIVE
        if fullmatch(r"/skill-hub/skills/[^/]+", path):
            return ConnectedRoute.SKILL
    elif request.method == "POST":
        if fullmatch(r"/a2a/[^/]+", path):
            return ConnectedRoute.AGENT_SEND
        if fullmatch(r"/a2a/[^/]+/message/send", path):
            return ConnectedRoute.AGENT_MESSAGE_SEND
        if fullmatch(r"/v1/a2a/[^/]+/message/send", path):
            return ConnectedRoute.AGENT_V1_MESSAGE_SEND
    return _ROUTES.get((request.method, path))


async def _connected_mcp_budget_body(request: Request) -> Mapping[str, object]:
    try:
        parsed: Final[object] = await request.json()
    except ValueError:
        return {}
    if not is_str_keyed_dict(parsed):
        return {}
    return {key: parsed[key] for key in ("name", "server_id") if isinstance(parsed.get(key), str)}


async def authenticate_connected_resource(
    request: Request, route: ConnectedRoute, custom_header: str | None
) -> UserAPIKeyAuth:
    from litellm.proxy.auth.connected_app_models import connected_model_processing_request
    from litellm.proxy.auth.user_api_key_auth import run_centralized_common_checks

    try:
        if not connected_execution_enabled():
            raise ConnectedAdmissionError("gateway_capability_unsupported", 404)
        decision: Final = await admit_connected_request(request, route, custom_header)
        auth: Final = UserAPIKeyAuth(
            user_id=str(decision.record["user_id"]),
            team_id=str(team_id) if (team_id := decision.record["team_id"]) is not None else None,
            org_id=org_id if isinstance(org_id := decision.record.get("organization_id"), str) else None,
            user_role=LitellmUserRoles.INTERNAL_USER,
            request_route=route.value[1],
        )
        auth.requires_fresh_policy = True
        auth.is_delegated = True
        auth.mcp_explicit_grants_only = route in CONNECTED_MCP_ROUTES
        if route in CONNECTED_AGENT_ROUTES or (route in CONNECTED_MCP_ROUTES and auth.team_id is None):
            permission_id: Final = decision.record.get("user_object_permission_id")
            auth.object_permission_id = permission_id if isinstance(permission_id, str) else None
        policy_request: Final = connected_model_processing_request(request)
        if route is ConnectedRoute.MCP_CALL:
            from litellm.proxy.mcp_server.catalog import global_manager

            body: Final = await _connected_mcp_budget_body(request)
            async with global_manager().catalog.operation() as snapshot:
                await run_centralized_common_checks(auth, policy_request, dict(body), route.value[1])
                request.state.connected_mcp_admission_catalog = (  # rebind-ok: shared with the dispatch guard
                    snapshot.revision,
                    snapshot.identity,
                )
        else:
            await run_centralized_common_checks(auth, policy_request, {}, route.value[1])
    except Exception as exc:
        error: Final = connected_admission_error(exc)
        if error is not None:
            raise error from exc
        raise
    else:
        return auth


async def verify_connected_resource(decision: ConnectedDecision) -> None:
    try:
        await decision.verify_current()
    except Exception as exc:
        error: Final = connected_admission_error(exc)
        if error is not None:
            raise error from exc
        raise


def connected_resource_decision(request: Request) -> ConnectedDecision | None:
    decision: Final = getattr(request.state, "connected_app_decision", None)
    return decision if isinstance(decision, ConnectedDecision) else None


def _carrier_names(custom_header: str | None) -> frozenset[str]:
    if not custom_header or custom_header.lower() == "authorization":
        return _ALTERNATE_HEADERS
    return _ALTERNATE_HEADERS | {custom_header.lower()}


def is_connected_attempt(request: Request, custom_header: str | None = None) -> bool:
    for name in _carrier_names(custom_header) | {"authorization"}:
        for raw in request.headers.getlist(name):
            parts = raw.replace(",", " ").split()
            if (name == "authorization" and any(part.lower() == "dpop" for part in parts)) or any(
                map(reserved_value, parts)
            ):
                return True
    return bool(request.headers.getlist("dpop"))


def _disallowed_response_header(name: bytes, value: bytes) -> bool:
    return name.lower() in _RESERVED_RESPONSE_HEADERS or (
        name.lower() == b"www-authenticate"
        and any(challenge.lstrip().lower().split()[:1] == [b"dpop"] for challenge in value.split(b","))
    )


class ConnectedAppBoundary:
    def __init__(self, app: ASGIApp, get_custom_header: Callable[[], str | None]) -> None:
        self.app = app
        self.get_custom_header = get_custom_header

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request: Final = Request(scope)
        custom_header: Final = self.get_custom_header()
        if not is_connected_attempt(request, custom_header):
            await self.app(scope, receive, send)
            return

        carriers: Final = _carrier_names(custom_header) | {"authorization"}
        protocol: Final = request.method == "POST" and get_request_route(request) in _PROTOCOL_PATHS
        if protocol and not any(request.headers.getlist(name) for name in carriers):
            await self.app(scope, receive, send)
            return
        if connected_route(request) is None:
            await resource_error(request, "gateway_capability_unsupported", 404)(scope, receive, send)
            return

        async def send_connected(message: Message) -> None:
            if message["type"] != "http.response.start":
                await send(message)
                return
            trusted: Final = getattr(request.state, "connected_app_admission_headers", ())
            await send(
                {
                    **message,
                    "headers": [
                        (name, value)
                        for name, value in message.get("headers", [])
                        if not _disallowed_response_header(name, value)
                    ]
                    + list(trusted),
                }
            )

        await self.app(scope, receive, send_connected)


async def admit_connected_request(
    request: Request, route: ConnectedRoute, custom_header: str | None
) -> ConnectedDecision:
    local_deadline: Final = monotonic() + _MAX_DECISION_SECONDS
    if connected_route(request) is not route:
        raise InvalidGrant("Connected credential is not accepted on this route")
    authorization: Final = request.headers.getlist("authorization")
    if len(authorization) != 1 or any(request.headers.getlist(name) for name in _carrier_names(custom_header)):
        raise InvalidGrant("Exactly one Authorization credential is required")
    scheme, _, token = authorization[0].partition(" ")
    if scheme.lower() != "dpop" or not token.startswith("llmca_at_"):
        raise InvalidGrant("DPoP authorization is required")
    proofs: Final = request.headers.getlist("dpop")
    if len(proofs) != 1 or not proofs[0]:
        raise InvalidProof("Exactly one DPoP proof is required")
    issuer: Final = configured_issuer()
    mount: Final = str(request.scope.get("app_root_path", request.scope.get("root_path", ""))).rstrip("/")
    if mount != urlsplit(issuer).path:
        raise InvalidGrant("Request mount does not match the connected Gateway issuer")
    from litellm.proxy.auth.user_api_key_auth import read_request_body_deferring_parse_failure

    request_data, _ = (
        await read_request_body_deferring_parse_failure(request) if request.method == "POST" else ({}, None)
    )
    try:
        await pre_db_read_auth_checks(request=request, request_data=request_data, route=get_request_route(request))
    except ValueError as exc:
        raise ConnectedAdmissionError("invalid_request", 400) from exc
    except ProxyException as exc:
        if exc.code == "400":
            raise ConnectedAdmissionError("invalid_request", 400) from exc
        raise
    async with repository().transaction(issuance=True) as tx:
        record: Final = await read_access_identity(
            tx, access_token=token, dpop=proofs[0], method=request.method, uri=issuer + get_request_route(request)
        )
        if record["issuer"] != issuer or record["resource"] != issuer:
            raise InvalidGrant("Issuer or resource does not match")
        scopes: Final = approved_scopes(record["scopes"])
        database_generation: Final = (
            await read_registry_generation(tx)
            if route in CONNECTED_MODEL_ROUTES and route.required_scope in scopes
            else None
        )
    if route.required_scope not in scopes:
        raise ConnectedScopeDenied(route.required_scope)
    gateway_id: Final = record["gateway_id"]
    revision: Final = record["authorization_revision"]
    validated_at: Final = record["validated_at"]
    deadline: Final = record["admission_expires_at"]
    if not isinstance(gateway_id, str) or not isinstance(revision, int):
        raise ConnectedAppPolicyUnavailable("No authoritative authorization decision timestamp or revision")
    if not isinstance(validated_at, str) or not isinstance(deadline, str):
        raise ConnectedAppPolicyUnavailable("No authoritative authorization decision timestamp or revision")
    decision: Final = ConnectedDecision(
        MappingProxyType({**record, "scopes": tuple(scopes)}),
        gateway_id,
        revision,
        validated_at,
        deadline,
        local_deadline,
        database_generation,
    )
    decision.require_unexpired(monotonic())
    state: Final = request.state
    state.connected_app_decision = decision
    return decision
