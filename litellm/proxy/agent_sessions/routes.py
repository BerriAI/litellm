"""What kind of call a session token is making. A call that names no model, MCP server, or service is refused.

LiteLLM's own rule for managed agents says which routes run a model. A video is matched to the model that made it.
"""

import re
from typing import Final, Literal, TypeAlias

from litellm.rust_bridge._rust import auth_managed_route
from litellm.types.proxy.services import SERVICE_PATH_PREFIX, SERVICES_ROUTE

SessionRoute: TypeAlias = Literal["model", "video", "list_models", "mcp", "service", "list_services"]

_RESPONSES_HELPER_ROUTE: Final = re.compile(r"(?:/v1)?/responses/(?:compact|input_tokens)")
_CREATE_VIDEO_ROUTES: Final = frozenset(("/videos", "/v1/videos"))
_STORED_VIDEO_ROUTE: Final = re.compile(r"(?:/v1)?/videos/([^/]+)(?:/(content|remix))?")
_CHANGE_VIDEO_ROUTE: Final = re.compile(r"(?:/v1)?/videos/(?:edits|extensions)")
_LIST_MODELS_ROUTES: Final = frozenset(("/models", "/v1/models"))
_MCP_ROUTE: Final = re.compile(
    r"/mcp/?|/mcp/(?:tools|tools/list|tools/call)|/[^/]+/mcp/?|/mcp-rest/tools/(?:list|call)"
)
_MCP_METHODS: Final = frozenset(("GET", "POST", "DELETE"))

SESSION_KEY_ROUTES: Final = (
    "openai_routes",
    "anthropic_routes",
    "google_routes",
    "mcp_inference_routes",
    f"{SERVICE_PATH_PREFIX}/*",
    SERVICES_ROUTE,
)


def session_route(method: str, route: str) -> SessionRoute | None:
    if route.startswith(f"{SERVICE_PATH_PREFIX}/"):
        return "service"
    if method == "GET" and route == SERVICES_ROUTE:
        return "list_services"
    if method == "POST" and _names_its_model(route):
        return "model"
    if _is_video_call(method, route):
        return "video"
    if method == "GET" and route in _LIST_MODELS_ROUTES:
        return "list_models"
    if method in _MCP_METHODS and _MCP_ROUTE.fullmatch(route) is not None:
        return "mcp"
    return None


def stored_video_id(route: str) -> str | None:
    """The video a route names in its URL, or ``None`` when the request body names it."""
    stored: Final = None if _CHANGE_VIDEO_ROUTE.fullmatch(route) else _STORED_VIDEO_ROUTE.fullmatch(route)
    return stored.group(1) if stored is not None else None


def _names_its_model(route: str) -> bool:
    return (
        auth_managed_route(route) == "model"
        or route in _CREATE_VIDEO_ROUTES
        or _RESPONSES_HELPER_ROUTE.fullmatch(route) is not None
    )


def _is_video_call(method: str, route: str) -> bool:
    if _CHANGE_VIDEO_ROUTE.fullmatch(route) is not None:
        return method == "POST"
    stored: Final = _STORED_VIDEO_ROUTE.fullmatch(route)
    return stored is not None and method == ("POST" if stored.group(2) == "remix" else "GET")
