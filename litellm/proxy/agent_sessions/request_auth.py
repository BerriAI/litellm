"""What the proxy's request auth asks of agent sessions, on the way in and when it turns a session token down."""

from collections.abc import Mapping
from typing import Final

from fastapi import Request
from starlette.requests import HTTPConnection

from litellm.proxy._types import ModelAccessDeniedProxyException, ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.agent_sessions.errors import SessionRefusal, session_exception, unless_refused
from litellm.proxy.agent_sessions.gate import AdmittedSession
from litellm.proxy.agent_sessions.lifecycle import SESSION_OVER
from litellm.proxy.agent_sessions.permissions import is_session
from litellm.proxy.agent_sessions.request_rules import CALLER_SUPPLIED_PROVIDER
from litellm.proxy.agent_sessions.runtime import SESSION_GATE
from litellm.proxy.agent_sessions.settings import key_header_name, require_agent_sessions
from litellm.proxy.auth.auth_utils import mark_authentication_failure
from litellm.proxy.auth.model_access_denied import ModelAccessDeniedHTTPException
from litellm.proxy.auth.resolvers.exceptions import KeyNotFoundError
from litellm.proxy.common_utils.http_parsing_utils import safe_get_request_headers
from litellm.types.proxy.agent_sessions import AGENT_SESSION_TOKEN_PREFIX


async def admit_session_request(auth: UserAPIKeyAuth, request: Request, body: Mapping[str, object], route: str) -> None:
    require_agent_sessions()
    admitted: Final = await SESSION_GATE.admit(
        auth,
        method=request.method,
        route=route,
        headers=safe_get_request_headers(request),
        body=body,
        key_header_name=key_header_name(),
    )
    request.state.agent_session = unless_refused(admitted)  # rebind-ok: where auth leaves what a route needs


def admitted_session(request: HTTPConnection, auth: UserAPIKeyAuth) -> AdmittedSession | None:
    """The session auth let in on this request, or ``None`` when ``auth`` is another kind of key."""
    admitted: Final[object] = getattr(request.state, "agent_session", None) if is_session(auth) else None
    return admitted if isinstance(admitted, AdmittedSession) else None


def session_denial(error: Exception, api_key: str | None) -> Exception:
    """What LiteLLM's shared checks refused a session token for, in the codes a platform acts on."""
    if not (api_key or "").removeprefix("Bearer ").startswith(AGENT_SESSION_TOKEN_PREFIX):
        return error
    if isinstance(error, KeyNotFoundError) or (
        isinstance(error, ProxyException) and error.type == ProxyErrorTypes.expired_key
    ):
        ended: Final = session_exception(SESSION_OVER)
        mark_authentication_failure(ended)
        return ended
    if isinstance(error, (ModelAccessDeniedProxyException, ModelAccessDeniedHTTPException)):
        return session_exception(SessionRefusal("model_not_allowed", "This agent session can't use this model"))
    if isinstance(error, ValueError) and str(error).startswith("Rejected Request"):
        return session_exception(CALLER_SUPPLIED_PROVIDER)
    return error
