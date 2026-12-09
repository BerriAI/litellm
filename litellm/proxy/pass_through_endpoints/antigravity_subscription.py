from typing import Annotated, Final
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.antigravity import CODE_ASSIST_UPSTREAM_HEADER, CodeAssistHost
from litellm.proxy.auth.user_api_key_auth import is_no_auth_dev_mode, user_api_key_auth
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import caller_headers_without_litellm_secrets
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    pass_through_request,  # pyright: ignore[reportUnknownVariableType]  # Legacy optional query and guardrail parameters are not used here.
)

CODE_ASSIST_PREFIX: Final = "/antigravity/code-assist"
_FORWARDED_HEADERS: Final = frozenset(("accept", "authorization", "content-type", "user-agent", "x-goog-api-client"))
router: Final = APIRouter(prefix=CODE_ASSIST_PREFIX)


async def _authenticate(request: Request) -> UserAPIKeyAuth:
    from litellm.proxy.proxy_server import general_settings_view, master_key

    keys: Final = request.headers.getlist("x-litellm-api-key")
    if len(keys) != 1 or not keys[0].strip():
        raise HTTPException(401, "A LiteLLM key is required in x-litellm-api-key.")
    override: Final = general_settings_view().get("litellm_key_header_name")
    if isinstance(override, str) and override.lower() != "x-litellm-api-key" and override in request.headers:
        raise HTTPException(400, "Conflicting LiteLLM authentication headers.")
    auth: Final = await user_api_key_auth(request, keys[0], None, None, None, None, keys[0])
    has_cli_session: Final = auth.is_session_token and auth.token
    if auth.api_key is None and not has_cli_session:
        raise HTTPException(401, "An authenticated LiteLLM key is required.")
    if is_no_auth_dev_mode(master_key, general_settings_view()) and not auth.authenticated_by_custom_auth:
        raise HTTPException(401, "An authenticated LiteLLM key is required.")
    return auth


_AUTH: Final = Depends(_authenticate)


@router.get("/status", status_code=204)
async def status() -> Response:
    return Response(status_code=204)


async def _relay(request: Request, auth: UserAPIKeyAuth, path: str) -> Response:
    incoming: Final = caller_headers_without_litellm_secrets(
        request, auth, frozenset(), presented_credential=request.headers["x-litellm-api-key"]
    )
    authorization: Final = incoming.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if len(request.headers.getlist("authorization")) != 1 or scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(401, "A Google access token is required.")
    upstreams: Final = request.headers.getlist(CODE_ASSIST_UPSTREAM_HEADER)
    if len(upstreams) > 1:
        raise HTTPException(400, "Invalid Google Code Assist upstream.")
    try:
        host: Final = CodeAssistHost(upstreams[0]) if upstreams else CodeAssistHost.STANDARD
    except ValueError:
        raise HTTPException(400, "Invalid Google Code Assist upstream.") from None
    upstream_headers: Final = {name: value for name, value in incoming.items() if name in _FORWARDED_HEADERS}
    return await pass_through_request(
        request=request,
        target=f"https://{host.value}{path}",
        custom_headers=dict(upstream_headers),
        upstream_headers_filter=lambda _: upstream_headers,
        request_headers_for_logging=incoming,
        user_api_key_dict=auth,
        stream=path == "/v1internal:streamGenerateContent" and request.query_params.get("alt") == "sse",
        custom_llm_provider="gemini",
        follow_redirects=False,
    )


@router.post(
    "/v1internal:{method}",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object", "additionalProperties": True}}},
        }
    },
    response_model=dict[str, object],
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def code_assist_method(method: str, request: Request, auth: Annotated[UserAPIKeyAuth, _AUTH]) -> Response:
    """Forward a Google Code Assist method using the caller's Google subscription."""
    return await _relay(request, auth, f"/v1internal:{quote(method, safe='')}")


@router.get("/v1internal/operations/{operation}", response_model=None)
async def code_assist_operation(operation: str, request: Request, auth: Annotated[UserAPIKeyAuth, _AUTH]) -> Response:
    if operation in (".", ".."):
        raise HTTPException(404, "Unknown Code Assist operation.")
    return await _relay(request, auth, f"/v1internal/operations/{quote(operation, safe='')}")
