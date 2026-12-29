"""Personal Claude Code grants. Only the official client owns and refreshes the provider login."""

import hmac
import re
from collections.abc import Mapping
from typing import Final

from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.llms.claude_subscription import MESSAGES_URL
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.common_utils.credential_hydration import stored_credential_provider
from litellm.proxy.management.roles.administrator import built_in_admin_ids
from litellm.proxy.utils import hash_token
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_BETA_HEADER, ANTHROPIC_OAUTH_TOKEN_PREFIX

from .user_provider_credentials import get_claude_connection

_MARKER: Final = "claude_subscription_per_user"
_OWNER_ROLES: Final = frozenset(
    {LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.ORG_ADMIN}
)
_INFO: Final = TypeAdapter(dict[str, object])
_NAMES: Final = TypeAdapter(tuple[str, ...])
_NAME: Final = re.compile(r"[a-zA-Z0-9_-]{1,128}")
_GRANT: Final = "x-litellm-claude-connection-token"
_ALLOWED: Final = frozenset(
    {
        "authorization",
        "anthropic-version",
        "anthropic-beta",
        "content-type",
        "user-agent",
        "accept",
        "x-app",
        "x-client-request-id",
        "x-claude-code-session-id",
    }
)


def is_claude_marker(values: Mapping[str, object]) -> bool:
    return values.get("anthropic_auth_type") == _MARKER


def validate_claude_marker(name: str, values: Mapping[str, object], info: Mapping[str, object]) -> None:
    if not is_claude_marker(values):
        return
    if not _NAME.fullmatch(name) or stored_credential_provider(info.get("custom_llm_provider")) != "anthropic":
        raise HTTPException(
            400, "Choose Anthropic and a name containing only letters, digits, underscores, or hyphens."
        )
    if set(values) != {"anthropic_auth_type"}:
        raise HTTPException(400, "A personal Claude Code route cannot have deployment credentials or overrides.")


def require_claude_marker(name: str) -> None:
    item: Final = CredentialAccessor.find_credential(name)
    if item is None or not is_claude_marker(item.written_values):
        raise HTTPException(404, "Credential not found")
    validate_claude_marker(name, item.written_values, _INFO.validate_python(item.model_dump()["credential_info"]))


def claude_owner(auth: UserAPIKeyAuth) -> str:
    """The caller's own user ID. The built-in admin IDs are shared by the master key and the UI password login."""
    personal: Final = auth.user_id and auth.user_id not in built_in_admin_ids() and auth.api_key
    if not personal or auth.user_role not in _OWNER_ROLES:
        raise HTTPException(
            403, "Sign in with your own LiteLLM user account. The master key and view-only accounts cannot connect."
        )
    return str(auth.user_id)


async def _verify_owner(request: Request, auth: UserAPIKeyAuth, name: str) -> None:
    from litellm.proxy.proxy_server import prisma_client

    user_id: Final = claude_owner(auth)
    require_claude_marker(name)
    keys: Final = request.headers.getlist("x-litellm-api-key")
    grants: Final = request.headers.getlist(_GRANT)
    if len(keys) != 1 or not hmac.compare_digest(hash_token(keys[0].removeprefix("Bearer ")), auth.api_key or ""):
        raise HTTPException(401, "Supply your own LiteLLM virtual key separately from Claude Code authentication.")
    if prisma_client is None:
        raise HTTPException(503, "Connection storage is unavailable.")
    grant: Final = await get_claude_connection(prisma_client, user_id, name)
    if grant is None or len(grants) != 1 or not hmac.compare_digest(grant.grant_hash, hash_token(grants[0])):
        raise HTTPException(403, "Connect your own Claude Code client in User connections.")


def _configured_guardrails(
    request: Request,
) -> dict[str, object] | None:  # mutable-ok: pass_through_request takes its guardrails as a dict
    """The guardrails of the configured pass-through endpoint this request falls under, which the relay must still run."""
    from litellm.proxy.auth.auth_utils import get_request_route
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import InitPassThroughEndpointHelpers

    configured: Final = InitPassThroughEndpointHelpers.get_registered_pass_through_route(
        route=get_request_route(request), method=request.method
    )
    guardrails: Final = configured["passthrough_params"].get("guardrails") if configured else None
    if isinstance(guardrails, list):
        return _INFO.validate_python(dict.fromkeys(_NAMES.validate_python(guardrails)))
    return _INFO.validate_python(guardrails) if isinstance(guardrails, dict) else None


def _guardrail_block(produced: object) -> str | None:
    """The message of a guardrail block, which the passthrough answers as a 200 JSON body Claude Code cannot read."""
    from litellm.litellm_core_utils.safe_json_loads import safe_json_loads_value

    if not isinstance(produced, Response) or produced.status_code >= 400:
        return None
    parsed: Final = safe_json_loads_value(bytes(produced.body).decode("utf-8", "replace"))
    error: Final = _INFO.validate_python(parsed).get("error") if isinstance(parsed, dict) else None
    blocked: Final = _INFO.validate_python(error) if isinstance(error, dict) else {}
    if blocked.get("type") != "content_filter":
        return None
    return str(blocked.get("message") or "Response blocked by guardrail")


def _late_body_frames(produced: object) -> tuple[bytes, ...]:
    """Frame a body that arrives after keepalive pings: Claude Code only reads an error from an `event: error` frame."""
    from litellm.anthropic_interface.exceptions import anthropic_error_sse_frame

    if isinstance(produced, Response) and produced.status_code >= 400:
        body: Final = bytes(produced.body).decode("utf-8", "replace")
        return (anthropic_error_sse_frame(status_code=produced.status_code, raw_message=body).encode(),)
    blocked: Final = _guardrail_block(produced)
    if blocked is not None:
        return (anthropic_error_sse_frame(status_code=400, raw_message=blocked).encode(),)
    unstreamed: Final = anthropic_error_sse_frame(
        status_code=502, raw_message="Anthropic answered a streamed request without an event stream."
    )
    return (unstreamed.encode(),)


async def relay_claude_code(endpoint: str, request: Request, auth: UserAPIKeyAuth) -> Response:
    from litellm.anthropic_interface.exceptions import anthropic_error_sse_frame
    from litellm.proxy.common_request_processing import (
        ANTHROPIC_LATE_SSE_FRAMING,
        LateSseFraming,
        open_sse_before_first_byte,
    )
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        caller_headers_without_litellm_secrets,
        is_streaming_request_fn,
    )
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        ANTHROPIC_CLIENT_OAUTH_STATE_KEY,
        pass_through_request,  # pyright: ignore[reportUnknownVariableType]  # legacy optional query parameters
    )

    _, name, path = endpoint.split("/", 2) if endpoint.count("/") >= 2 else ("", "", "")
    if request.method != "POST" or path not in ("v1/messages", "v1/messages/count_tokens"):
        raise HTTPException(404, "Only Claude Code Messages and token counting are supported.")
    if any(key != "beta" or value not in ("true", "false") for key, value in request.query_params.multi_items()):
        raise HTTPException(400, "Only the Anthropic beta query parameter is supported.")
    await _verify_owner(request, auth, name)
    headers: Final = await caller_headers_without_litellm_secrets(request, auth, frozenset())
    authorization: Final = headers.get("authorization", "")
    prefix: Final = f"Bearer {ANTHROPIC_OAUTH_TOKEN_PREFIX}"
    invalid_bearer: Final = (
        len(request.headers.getlist("authorization")) != 1
        or not authorization.startswith(prefix)
        or not re.fullmatch(r"[A-Za-z0-9._~-]+", authorization[len(prefix) :])
    )
    invalid_beta: Final = len(request.headers.getlist("anthropic-beta")) != 1 or ANTHROPIC_OAUTH_BETA_HEADER not in (
        part.strip() for part in headers.get("anthropic-beta", "").split(",")
    )
    if invalid_bearer or invalid_beta or "x-api-key" in request.headers:
        raise HTTPException(401, "Sign in with your subscription in Claude Code and remove API key overrides.")
    upstream: Final = {key: value for key, value in headers.items() if key in _ALLOWED}
    setattr(request.state, ANTHROPIC_CLIENT_OAUTH_STATE_KEY, True)
    stream: Final = await is_streaming_request_fn(request)
    relayed: Final = await open_sse_before_first_byte(
        pass_through_request(
            request=request,
            target=MESSAGES_URL if path == "v1/messages" else MESSAGES_URL + "/count_tokens",
            custom_headers={},
            upstream_headers_filter=lambda _: upstream,
            user_api_key_dict=auth,
            stream=stream,
            custom_llm_provider="anthropic",
            guardrails_config=_configured_guardrails(request),
            follow_redirects=False,
        ),
        ping_interval_seconds=litellm.sse_keepalive_ping_interval_seconds if stream else None,
        late_framing=LateSseFraming(
            failure=ANTHROPIC_LATE_SSE_FRAMING.failure, body=_late_body_frames, frames_error_status_streams=True
        ),
    )
    blocked: Final = None if isinstance(relayed, StreamingResponse) else _guardrail_block(relayed)
    if blocked is None:
        return relayed
    refusal: Final = anthropic_error_sse_frame(status_code=400, raw_message=blocked)
    call_id: Final = relayed.headers.get("x-litellm-call-id")
    return JSONResponse(
        refusal.json_body(call_id), status_code=400, headers={"x-litellm-call-id": call_id} if call_id else None
    )
