"""Which dataplane routes the passthrough may carry. Management only, never auth bootstrap or inference."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final
from urllib.parse import unquote

from litellm.proxy.control_plane.dataplanes.client import Method

MANAGEMENT_PREFIXES: Final = (
    "/key/",
    "/v2/key/",
    "/user/",
    "/v2/user/",
    "/team/",
    "/v2/team/",
    "/organization/",
    "/v2/organization/",
    "/customer/",
    "/end_user/",
    "/budget/",
    "/tag/",
    "/model/",
    "/v1/model/info",
    "/v2/model/",
    "/model_group/",
    "/model_access_group/",
    "/access_group/",
    "/v1/access_group/",
    "/credentials",
    "/credential",
    "/guardrails/",
    "/v2/guardrails/",
    "/v1/mcp/server",
    "/vector_store/",
    "/spend/",
    "/global/spend",
    "/user/daily/activity",
    "/team/daily/activity",
    "/tag/daily/activity",
    "/audit",
    "/management/v1/",
    "/active/callbacks",
    "/callbacks",
    "/alerting/",
    "/router/settings",
    "/settings",
)

HEALTH_READ_ROUTES: Final = frozenset({"/health/readiness", "/health/liveliness", "/health/liveness", "/health/latest"})
MODEL_CATALOG_READ_ROUTES: Final = frozenset(
    {
        "/public/providers/fields",
        "/public/litellm_model_cost_map",
        "/public/autorouter_presets",
        "/public/complexity_router/scorer_defaults",
        "/public/agents/fields",
    }
)
_DASHBOARD_METHODS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "/auto_router/availability": frozenset({"POST"}),
        "/auto_router/validate_complexity_router_config": frozenset({"POST"}),
        "/get/default_team_settings": frozenset({"GET", "HEAD"}),
        "/project/list": frozenset({"GET", "HEAD"}),
        "/project/info": frozenset({"GET", "HEAD"}),
        "/project/new": frozenset({"POST"}),
        "/project/update": frozenset({"POST"}),
        "/v1/agents": frozenset({"GET", "HEAD", "POST"}),
        "/v1/agents/make_public": frozenset(),
        "/v1/agents/identity/providers": frozenset({"GET", "HEAD"}),
        "/v1/agents/identity/providers/okta": frozenset({"GET", "HEAD"}),
        "/v1/mcp/access_groups": frozenset({"GET", "HEAD"}),
        "/v1/mcp/toolset": frozenset({"GET", "HEAD"}),
        "/v1/access_group": frozenset({"GET", "HEAD", "POST"}),
    }
)
_DASHBOARD_RESOURCE_METHODS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "/v1/agents": frozenset({"GET", "HEAD", "PATCH", "DELETE"}),
        "/v1/access_group": frozenset({"GET", "HEAD", "PUT", "DELETE"}),
    }
)

DENIED_PREFIXES: Final = (
    "/health/drain",
    "/login",
    "/logout",
    "/sso/",
    "/token",
    "/jwt/",
    "/oauth/",
    "/invitation/",
    "/onboarding/",
    "/session/",
    "/key/service-account/generate",
    "/guardrails/apply_guardrail",
    "/config/",
    "/debug/",
    "/utils/",
)


@dataclass(frozen=True, slots=True)
class Allowed:
    path: str


@dataclass(frozen=True, slots=True)
class Denied:
    path: str
    reason: str


def _matches(path: str, prefix: str) -> bool:
    """Route boundary aware: ``/audit`` matches ``/audit`` and ``/audit/x`` but never ``/auditor``."""
    base: Final = prefix.rstrip("/")
    return path == base or path.startswith(base + "/")


def _normalize(raw_path: str) -> str | None:
    """Decode once and refuse anything still encoded, so the path we check is the path httpx sends."""
    decoded: Final = unquote(raw_path)
    if any(reserved in decoded for reserved in ("%", "?", "#", "\\")):
        return None
    path: Final = "/" + decoded.lstrip("/")
    return path[:-1] if path != "/" and path.endswith("/") and not path.endswith("//") else path


def _dashboard_route_allows(path: str, method: Method) -> bool:
    if path in _DASHBOARD_METHODS:
        return method in _DASHBOARD_METHODS[path]
    parent, _, name = path.rpartition("/")
    if parent in _DASHBOARD_RESOURCE_METHODS and name:
        return method in _DASHBOARD_RESOURCE_METHODS[parent]
    collection, _, agent_id = parent.rpartition("/")
    return (
        collection == "/v1/agents"
        and bool(agent_id)
        and ((name == "kill_switch" and method == "POST") or (name == "identity" and method in {"GET", "HEAD"}))
    )


def decide(raw_path: str, *, is_read: bool = False, method: Method | None = None) -> Allowed | Denied:
    path: Final = _normalize(raw_path)
    if path is None:
        return Denied("/" + raw_path.lstrip("/"), "encoded or reserved path characters are not allowed")
    segments: Final = path.split("/")[1:]
    if any(segment in {".", ".."} for segment in segments) or "" in segments[:-1]:
        return Denied(path, "path traversal is not allowed")
    unversioned: Final = (
        "/" + "/".join(segments[1:]) if segments[0].startswith("v") and segments[0][1:].isdecimal() else path
    )
    if any(_matches(unversioned, prefix) for prefix in DENIED_PREFIXES):
        return Denied(
            path, "auth bootstrap, debug, lifecycle and guardrail apply routes never go through the control plane"
        )
    if _matches(unversioned, "/mcp/server") and any(segment.lower().startswith("oauth") for segment in segments):
        return Denied(path, "OAuth routes never go through the control plane")
    if path in HEALTH_READ_ROUTES:
        return Allowed(path)
    if is_read and path in MODEL_CATALOG_READ_ROUTES:
        return Allowed(path)
    if method is not None and _dashboard_route_allows(path, method):
        return Allowed(path)
    if not any(_matches(path, prefix) for prefix in MANAGEMENT_PREFIXES):
        return Denied(path, "only management routes are proxied, inference goes straight to the dataplane")
    return Allowed(path)
