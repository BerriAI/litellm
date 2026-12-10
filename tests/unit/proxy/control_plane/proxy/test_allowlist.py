import importlib
import re
from typing import Final

import pytest
from fastapi import FastAPI, params
from fastapi.routing import APIRoute
from starlette.routing import BaseRoute

from litellm.proxy.control_plane.proxy.allowlist import UNCLASSIFIED, Allowed, Denied, decide


@pytest.fixture(scope="module")
def dataplane_routes() -> tuple[BaseRoute, ...]:
    from litellm.proxy._lazy_features import LAZY_FEATURES
    from litellm.proxy.proxy_server import app

    lazy: Final = FastAPI()
    for feature in LAZY_FEATURES:
        feature.register_fn(lazy, importlib.import_module(feature.module_path))
    return (*app.routes, *lazy.routes)


def _concrete(route: BaseRoute) -> str:
    template: Final[str] = getattr(route, "path")
    return re.sub(r"\{[^}]+\}", "sample", template)


def _takes_multipart(route: BaseRoute) -> bool:
    return isinstance(route, APIRoute) and any(
        isinstance(field.field_info, (params.Form, params.File)) for field in route.dependant.body_params
    )


def test_every_mounted_dataplane_route_is_allowed_or_denied_with_a_reason(
    dataplane_routes: tuple[BaseRoute, ...],
) -> None:
    unclassified: Final = sorted(
        {path for path in map(_concrete, dataplane_routes) if decide(path) == Denied(path, UNCLASSIFIED)}
    )
    assert unclassified == [], f"classify these routes in the control plane allowlist: {unclassified}"


def test_no_allowed_dataplane_route_needs_a_multipart_body(dataplane_routes: tuple[BaseRoute, ...]) -> None:
    multipart: Final = sorted(
        {
            path
            for route in dataplane_routes
            if _takes_multipart(route) and isinstance(decide(path := _concrete(route)), Allowed)
        }
    )
    assert multipart == [], f"the passthrough only forwards JSON bodies, deny these routes: {multipart}"


def _has_oauth_segment(route: BaseRoute) -> bool:
    template: Final[str] = getattr(route, "path")
    return any(segment.lower().startswith("oauth") for segment in template.split("/"))


def test_no_allowed_dataplane_route_is_an_oauth_route(dataplane_routes: tuple[BaseRoute, ...]) -> None:
    oauth: Final = sorted(
        {
            path
            for route in dataplane_routes
            if _has_oauth_segment(route) and isinstance(decide(path := _concrete(route)), Allowed)
        }
    )
    assert oauth == [], f"OAuth routes never go through the control plane, deny these routes: {oauth}"


@pytest.mark.parametrize(
    "path",
    [
        "/credentials/by_name/oauth-provider",
        "/v1/access_group",
        "/v1/access_group/group-1",
        "/v1/unified_access_group/group-1",
        "/v1/model/deprecations",
        "/v1/vector_store/list",
        "/v1/agents/agent-1/kill_switch",
        "/v1/tool/list",
        "/v1/mcp/toolset/toolset-1",
        "/v1/mcp/access_groups",
        "/jwt/key/mapping/list",
        "/policies/list",
        "/policy/templates",
        "/prompts/list",
        "/search_tools/list",
        "/project/new",
        "/global/activity",
        "/router/fields",
        "/cache/settings",
        "/update/default_team_settings",
        "/get/default_team_settings",
        "/alerts/monitoring",
        "/skill-hub/skills",
        "/guardrails/register",
    ],
)
def test_management_families_the_dataplane_serves_are_allowed(path: str) -> None:
    assert decide(path) == Allowed(path)


@pytest.mark.parametrize(
    ("path", "fragment"),
    [
        ("/github/mcp", "inference"),
        ("/openai/v1/files", "inference"),
        ("/github/authorize", "OAuth"),
        ("/github/token", "OAuth"),
        ("/v1/mcp/user-credentials", "per-user MCP credentials"),
        ("/cache/settings/test", "connection tests"),
        ("/config_overrides/hashicorp_vault/test_connection", "connection tests"),
        ("/upload/logo", "multipart"),
        ("/skill-hub/skills/my-skill/upload", "multipart"),
        ("/prompts/test", "guardrail apply"),
        ("/policy/templates/enrich", "AI helper"),
        ("/policy/templates/enrich/stream", "AI helper"),
        ("/policy/templates/suggest", "AI helper"),
        ("/auto_router/test_routing", "AI helper"),
        ("/guardrails/test_custom_code", "AI helper"),
        ("/v1/mcp/oauth/token", "OAuth"),
        ("/ui", "UI assets"),
        ("/_next", "UI assets"),
        ("/litellm-asset-prefix/_next", "UI assets"),
        ("/scim/v2/Users", "SCIM"),
        ("/lens/login", "Lens"),
        ("/openapi.json", "UI assets"),
    ],
)
def test_route_families_that_stay_on_the_dataplane_are_denied_with_their_reason(path: str, fragment: str) -> None:
    decision: Final = decide(path)
    assert isinstance(decision, Denied), f"{path} was allowed"
    assert fragment in decision.reason


def test_a_route_no_family_covers_is_denied_as_unclassified() -> None:
    assert decide("/brand_new_admin/list") == Denied("/brand_new_admin/list", UNCLASSIFIED)


@pytest.mark.parametrize(
    "path",
    [
        "/key/generate",
        "key/list",
        "/team/new",
        "/user/info",
        "/model/info",
        "/v1/model/info",
        "/model_group/info",
        "/management/v1/keys",
        "/audit",
        "/spend/logs",
        "/router/settings",
    ],
)
def test_management_routes_are_allowed_with_a_normalised_leading_slash(path: str) -> None:
    assert decide(path) == Allowed("/" + path.lstrip("/"))


@pytest.mark.parametrize(
    ("path", "fragment"),
    [
        ("/v1/chat/completions", "inference"),
        ("/chat/completions", "inference"),
        ("/v1/embeddings", "inference"),
        ("/v1/messages", "inference"),
        ("/v1/mcp/server/oauth/client/register", "OAuth"),
        ("/v1/mcp/server/oauth/client/callback", "OAuth"),
        ("/guardrails/apply_guardrail", "guardrail apply"),
        ("/guardrails/apply_guardrail/123", "guardrail apply"),
        ("/mcp/tools/call", "inference"),
        ("/login", "auth bootstrap"),
        ("/sso/key/generate", "auth bootstrap"),
        ("/key/service-account/generate", "auth bootstrap"),
        ("/key%2Fservice-account%2Fgenerate", "auth bootstrap"),
        ("/key/service-account/generate/", "auth bootstrap"),
        ("/key/service-account/generate%2F", "auth bootstrap"),
        ("/config/yaml", "config"),
        ("/key/../config/yaml", "traversal"),
        ("/key//info", "traversal"),
        ("/health/drain", "lifecycle"),
        ("/health/drain/", "lifecycle"),
    ],
)
def test_inference_auth_and_traversal_are_denied(path: str, fragment: str) -> None:
    decision: Final = decide(path)
    assert isinstance(decision, Denied), f"{path} was allowed"
    assert fragment in decision.reason


@pytest.mark.parametrize(
    "path",
    [
        "/key%2F..%2Flogin",
        "/key/%2e%2e/login",
        "/key/%252e%252e/login",
        "/key/./info",
        "/key//info",
        "/key/list/.",
        "/key/list/..",
        "/key/\\../login",
        "/credentialsx",
        "/auditor/logs",
        "/router_settings",
        "/healthz",
        "/settings_export",
    ],
)
def test_encoded_dotted_or_boundary_breaking_paths_are_denied(path: str) -> None:
    assert isinstance(decide(path), Denied), path


@pytest.mark.parametrize("path", ["/credentials", "/credentials/by_name/x", "/audit", "/audit/1", "/settings"])
def test_bare_management_routes_match_only_on_a_route_boundary(path: str) -> None:
    assert decide(path) == Allowed(path)


@pytest.mark.parametrize("path", ["/health/readiness", "/health/liveliness", "/health/liveness", "/health/latest"])
def test_safe_health_routes_are_allowed(path: str) -> None:
    assert decide(path) == Allowed(path)


@pytest.mark.parametrize("version", ["", "/v1", "/v2", "/v12"])
@pytest.mark.parametrize(
    ("route", "fragment"),
    [("/key/service-account/generate", "auth bootstrap"), ("/guardrails/apply_guardrail", "guardrail apply")],
)
@pytest.mark.parametrize("suffix", ["", "/", "/child"])
def test_versioned_bootstrap_and_guardrail_routes_are_always_denied(
    version: str, route: str, fragment: str, suffix: str
) -> None:
    decision: Final = decide(version + route + suffix)
    assert isinstance(decision, Denied)
    assert fragment in decision.reason


@pytest.mark.parametrize(
    "route",
    [
        "oauth/session",
        "oauth/server-id/authorize",
        "oauth/server-id/token",
        "oauth/server-id/register",
        "server-id/oauth-user-credential",
        "server-id/oauth-user-credential/status",
        "oauth2/client/register",
        "server-id/OAUTH-user-credential",
        "OaUtH2/client/token",
    ],
)
def test_mcp_oauth_prefixed_segments_cannot_forward_credentials(route: str) -> None:
    decision: Final = decide("/v1/mcp/server/" + route)
    assert isinstance(decision, Denied)
    assert "OAuth" in decision.reason


@pytest.mark.parametrize("route", ["list", "new", "server-id", "server-id/health"])
def test_mcp_management_without_oauth_segments_remains_allowed(route: str) -> None:
    path: Final = "/v1/mcp/server/" + route
    assert decide(path) == Allowed(path)


@pytest.mark.parametrize(
    "path",
    [
        "/health",
        "/health/services",
        "/health/test_connection",
        "/health/readiness/details",
        "/health/liveness/details",
    ],
)
def test_health_routes_that_probe_or_expose_details_are_denied(path: str) -> None:
    assert isinstance(decide(path), Denied)


def test_decided_path_is_the_decoded_path_the_dataplane_will_receive() -> None:
    assert decide("key/info%3Fx") == Denied("/key/info%3Fx", "encoded or reserved path characters are not allowed")
    assert decide("/team/my%20team/info") == Allowed("/team/my team/info")


def test_single_trailing_slash_is_removed_without_allowing_empty_segments() -> None:
    root: Final = decide("/")
    assert isinstance(root, Denied) and "UI assets" in root.reason
    assert decide("key/list/") == Allowed("/key/list")
    assert isinstance(decide("//x"), Denied)
    assert isinstance(decide("/a//b"), Denied)
    assert isinstance(decide("/key/list//"), Denied)
