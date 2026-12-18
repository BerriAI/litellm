from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from typing import Final, TypeAlias

from typing_extensions import assert_never

from litellm.proxy._types import LiteLLMRoutes
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.v2.authentication import Authenticated
from litellm.proxy.auth.v2.grants import Grant, GrantAction, UserTarget

_OPENAI_PREFIXES: Final = ("", "/v1", "/engines/{model}", "/openai/deployments/{model}")
_OPENAI_SUFFIXES: Final = ("/chat/completions", "/completions", "/embeddings", "/responses")
_INFERENCE_ROUTES: Final = (
    frozenset(prefix + suffix for prefix, suffix in product(_OPENAI_PREFIXES, _OPENAI_SUFFIXES))
    & frozenset(LiteLLMRoutes.openai_routes.value)
) | {"/v1/messages", "/v1/messages/count_tokens"}
_MODELS_ROUTES: Final = frozenset(("/models", "/v1/models", "/models/{model_id}", "/v1/models/{model_id}"))
_USAGE_ROUTES: Final = frozenset(("/user/daily/activity",))


@dataclass(frozen=True, slots=True)
class Inference:
    """`gateway_mcp_tools` is set when the request asks the gateway itself to run MCP tools as the caller."""

    gateway_mcp_tools: bool


@dataclass(frozen=True, slots=True)
class ModelsRead:
    pass


@dataclass(frozen=True, slots=True)
class UsageRead:
    user_id: str | None


@dataclass(frozen=True, slots=True)
class Unsupported:
    method: str
    route: str


@dataclass(frozen=True, slots=True)
class Allowed:
    pass


@dataclass(frozen=True, slots=True)
class Denied:
    reason: str


Operation: TypeAlias = Inference | ModelsRead | UsageRead | Unsupported


def operation_for(method: str, route: str, query: Mapping[str, str], *, gateway_mcp_tools: bool) -> Operation:
    if method == "POST" and RouteChecks.check_route_access(route, _INFERENCE_ROUTES):
        return Inference(gateway_mcp_tools=gateway_mcp_tools)
    if method == "GET" and RouteChecks.check_route_access(route, _MODELS_ROUTES):
        return ModelsRead()
    if method == "GET" and RouteChecks.check_route_access(route, _USAGE_ROUTES):
        return UsageRead(user_id=query.get("user_id"))
    return Unsupported(method=method, route=route)


def _granted(authenticated: Authenticated, action: GrantAction, user_id: str) -> Allowed | Denied:
    if Grant(action=action, target=UserTarget(user_id=user_id)) in authenticated.grants:
        return Allowed()
    subject: Final = "" if user_id == authenticated.user_id else f" for user {user_id}"
    return Denied(reason=f"This personal access token is not granted {action.value}{subject}")


def authorize(authenticated: Authenticated, operation: Operation) -> Allowed | Denied:
    match operation:
        case Inference(gateway_mcp_tools=gateway_mcp_tools):
            granted: Final = _granted(authenticated, GrantAction.INFERENCE_INVOKE, authenticated.user_id)
            if isinstance(granted, Allowed) and gateway_mcp_tools:
                return Denied(reason="Personal access tokens cannot have the gateway run MCP tools")
            return granted
        case ModelsRead():
            return _granted(authenticated, GrantAction.MODELS_READ, authenticated.user_id)
        case UsageRead(user_id=user_id):
            return _granted(
                authenticated, GrantAction.USAGE_READ, authenticated.user_id if user_id is None else user_id
            )
        case Unsupported(method=method, route=route):
            return Denied(reason=f"Personal access tokens cannot call {method} {route}")
        case _:
            assert_never(operation)
