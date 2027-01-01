import re
from typing import Final

import pytest
from fastapi import APIRouter, FastAPI, params
from fastapi.routing import APIRoute
from starlette.routing import BaseRoute

from litellm.proxy.auth.route_checks import _SELF_SCOPED_CREDENTIAL_ROUTES
from litellm.proxy.control_plane.proxy.allowlist import (
    NOT_SERVED,
    Allowed,
    Denied,
    UnmarkedRoute,
    compile_route_table,
    decide,
    load_route_table,
    mounted_dataplane_routes,
    route_table,
    unmarked_routes,
)
from litellm.proxy.route_metadata import RouteCategory, include_router, route_category


@pytest.fixture(scope="module")
def dataplane_routes() -> tuple[BaseRoute, ...]:
    return mounted_dataplane_routes()


def _api_routes(routes: tuple[BaseRoute, ...]) -> tuple[APIRoute, ...]:
    return tuple(route for route in routes if isinstance(route, APIRoute))


def _concrete(route: APIRoute) -> str:
    return re.sub(r"\{[^}]+\}", "sample", route.path)


def _allowed(route: APIRoute) -> bool:
    return any(isinstance(decide(method, _concrete(route)), Allowed) for method in route.methods)


def _takes_multipart(route: APIRoute) -> bool:
    return any(isinstance(field.field_info, (params.Form, params.File)) for field in route.dependant.body_params)


def _has_oauth_segment(route: APIRoute) -> bool:
    return any(segment.lower().startswith("oauth") for segment in route.path.split("/"))


def _dataplane(*routers: tuple[APIRouter, RouteCategory]) -> FastAPI:
    app: Final = FastAPI()
    for router, category in routers:
        include_router(app, router, category)
    return app


def test_every_mounted_dataplane_route_declares_its_route_category(
    dataplane_routes: tuple[BaseRoute, ...],
) -> None:
    assert unmarked_routes(dataplane_routes) == (), "declare a route category on these routes"


def test_committed_route_table_matches_the_routes_the_dataplane_mounts(dataplane_routes: tuple[BaseRoute, ...]) -> None:
    assert load_route_table() == route_table(dataplane_routes), (
        "regenerate it with python -m litellm.proxy.control_plane.proxy.allowlist"
    )


def test_no_allowed_dataplane_route_needs_a_multipart_body(dataplane_routes: tuple[BaseRoute, ...]) -> None:
    multipart: Final = sorted(
        {route.path for route in _api_routes(dataplane_routes) if _takes_multipart(route) and _allowed(route)}
    )
    assert multipart == [], f"the passthrough only forwards JSON bodies, mark these routes file_upload: {multipart}"


def test_no_allowed_dataplane_route_is_an_oauth_route(dataplane_routes: tuple[BaseRoute, ...]) -> None:
    oauth: Final = sorted(
        {route.path for route in _api_routes(dataplane_routes) if _has_oauth_segment(route) and _allowed(route)}
    )
    assert oauth == [], f"OAuth routes never go through the control plane, mark these routes auth: {oauth}"


@pytest.mark.parametrize(("method", "template"), _SELF_SCOPED_CREDENTIAL_ROUTES)
def test_routes_that_only_write_the_callers_own_credentials_stay_on_the_dataplane(method: str, template: str) -> None:
    path: Final = re.sub(r"\{[^}]+\}", "sample", template)
    assert isinstance(decide(method, path), Denied), f"{method} {template} writes the caller's own credential row"


def test_a_new_route_is_reported_until_it_declares_a_category_and_then_follows_it() -> None:
    widgets: Final = APIRouter()

    @widgets.get("/widgets/{widget_id}")
    def read_widget(widget_id: str) -> str:
        return widget_id

    unmarked: Final = FastAPI()
    unmarked.include_router(widgets)
    assert unmarked_routes(unmarked.routes) == (
        UnmarkedRoute("/widgets/{widget_id}", f"{__name__}.{read_widget.__qualname__}"),
    )

    table: Final = compile_route_table(route_table(_dataplane((widgets, RouteCategory.MANAGEMENT)).routes))
    assert decide("GET", "/widgets/w-1", table) == Allowed("/widgets/w-1")
    assert decide("DELETE", "/widgets/w-1", table) == Denied("/widgets/w-1", NOT_SERVED)


def test_a_route_that_declares_its_own_category_overrides_its_router() -> None:
    widgets: Final = APIRouter()

    @widgets.get("/widgets")
    def list_widgets() -> list[str]:
        return []

    @widgets.post("/widgets/run", openapi_extra=route_category(RouteCategory.RUNS_CALLER_INPUT))
    def run_widget() -> str:
        return "ran"

    table: Final = compile_route_table(route_table(_dataplane((widgets, RouteCategory.MANAGEMENT)).routes))
    assert decide("GET", "/widgets", table) == Allowed("/widgets")
    decision: Final = decide("POST", "/widgets/run", table)
    assert isinstance(decision, Denied) and "run models, guardrails or code" in decision.reason


def test_a_literal_route_shadows_a_path_parameter_of_another_category() -> None:
    management: Final = APIRouter()
    oauth: Final = APIRouter()

    @management.post("/guardrails/register")
    def register_guardrail() -> str:
        return "registered"

    @oauth.post("/{server_name}/register")
    def register_oauth_client(server_name: str) -> str:
        return server_name

    table: Final = compile_route_table(
        route_table(_dataplane((oauth, RouteCategory.AUTH), (management, RouteCategory.MANAGEMENT)).routes)
    )
    assert decide("POST", "/guardrails/register", table) == Allowed("/guardrails/register")
    decision: Final = decide("POST", "/github/register", table)
    assert isinstance(decision, Denied) and "OAuth" in decision.reason


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/credentials/by_name/oauth-provider"),
        ("GET", "/access_group/team/prod/info"),
        ("PUT", "/access_group/team/prod/budget"),
        ("GET", "/v1/access_group"),
        ("POST", "/policy/test"),
        ("GET", "/v1/access_group/group-1"),
        ("GET", "/v1/unified_access_group/group-1"),
        ("GET", "/v1/model/deprecations"),
        ("GET", "/v1/vector_store/list"),
        ("POST", "/v1/agents/agent-1/kill_switch"),
        ("GET", "/v1/tool/list"),
        ("GET", "/v1/mcp/toolset/toolset-1"),
        ("GET", "/v1/mcp/access_groups"),
        ("GET", "/jwt/key/mapping/list"),
        ("GET", "/policies/list"),
        ("GET", "/policy/templates"),
        ("GET", "/prompts/list"),
        ("GET", "/search_tools/list"),
        ("POST", "/project/new"),
        ("GET", "/global/activity"),
        ("GET", "/router/fields"),
        ("GET", "/cache/settings"),
        ("PATCH", "/update/default_team_settings"),
        ("GET", "/get/default_team_settings"),
        ("GET", "/alerts/monitoring"),
        ("GET", "/skill-hub/skills"),
        ("POST", "/guardrails/register"),
        ("POST", "/key/generate"),
        ("GET", "key/list"),
        ("POST", "/team/new"),
        ("GET", "/user/info"),
        ("GET", "/model/info"),
        ("GET", "/v1/model/info"),
        ("GET", "/model_group/info"),
        ("GET", "/audit"),
        ("GET", "/spend/logs"),
        ("GET", "/router/settings"),
        ("GET", "/fallback/provider/model"),
        ("DELETE", "/fallback/provider/model"),
        ("GET", "/v1/mcp/server"),
        ("GET", "/v1/mcp/server/server-id"),
        ("GET", "/health/readiness"),
        ("GET", "/health/liveliness"),
        ("GET", "/health/liveness"),
        ("GET", "/health/latest"),
    ],
)
def test_management_routes_the_dataplane_serves_are_allowed(method: str, path: str) -> None:
    assert decide(method, path) == Allowed("/" + path.lstrip("/"))


@pytest.mark.parametrize(
    "path",
    [
        "/public/providers/fields",
        "/public/litellm_model_cost_map",
        "/public/autorouter_presets",
        "/public/complexity_router/scorer_defaults",
        "/public/agents/fields",
    ],
)
def test_model_catalog_routes_the_dashboard_reads_are_read_only(path: str) -> None:
    assert decide("GET", path) == Allowed(path)
    assert isinstance(decide("POST", path), Denied)


@pytest.mark.parametrize("path", ["/public/providers", "/public/providers/fields/extra", "/public/model_hub/info"])
def test_other_public_routes_are_not_proxied(path: str) -> None:
    assert isinstance(decide("GET", path), Denied)


@pytest.mark.parametrize("path", ["/auto_router/availability", "/auto_router/validate_complexity_router_config"])
def test_auto_router_preflight_allows_only_exact_posts(path: str) -> None:
    assert decide("POST", path) == Allowed(path)
    assert isinstance(decide("GET", path), Denied)
    assert isinstance(decide("PATCH", path), Denied)
    assert isinstance(decide("POST", f"{path}/extra"), Denied)


@pytest.mark.parametrize(
    ("method", "path", "fragment"),
    [
        ("POST", "/v1/chat/completions", "inference"),
        ("POST", "/chat/completions", "inference"),
        ("POST", "/v1/embeddings", "inference"),
        ("POST", "/v1/messages", "inference"),
        ("POST", "/github/mcp", "inference"),
        ("GET", "/openai/v1/files", "inference"),
        ("GET", "/github/authorize", "OAuth"),
        ("POST", "/github/token", "OAuth"),
        ("POST", "/login", "auth bootstrap"),
        ("GET", "/sso/key/generate", "auth bootstrap"),
        ("POST", "/key/service-account/generate", "auth bootstrap"),
        ("POST", "/key%2Fservice-account%2Fgenerate", "auth bootstrap"),
        ("POST", "/key/service-account/generate/", "auth bootstrap"),
        ("POST", "/v1/mcp/server/oauth/session", "OAuth"),
        ("POST", "/v1/mcp/server/server-id/oauth-user-credential", "OAuth"),
        ("GET", "/v1/mcp/server/server-id/oauth-user-credential/status", "OAuth"),
        ("GET", "/v1/mcp/user-credentials", "per-user credentials"),
        ("GET", "/auto_router/session", "caller's own virtual key"),
        ("GET", "/config/yaml", "config"),
        ("GET", "/health/drain", "lifecycle"),
        ("GET", "/health/drain/", "lifecycle"),
        ("GET", "/health", "health checks"),
        ("GET", "/health/services", "health checks"),
        ("GET", "/health/readiness/details", "health checks"),
        ("POST", "/health/test_connection", "connection tests"),
        ("POST", "/cache/settings/test", "connection tests"),
        ("POST", "/config_overrides/hashicorp_vault/test_connection", "connection tests"),
        ("POST", "/upload/logo", "multipart"),
        ("POST", "/upload/ui_theme_asset", "multipart"),
        ("PUT", "/skill-hub/skills/my-skill/upload", "multipart"),
        ("POST", "/prompts/test", "run models, guardrails or code"),
        ("POST", "/policy/templates/enrich", "run models, guardrails or code"),
        ("POST", "/policy/templates/enrich/stream", "run models, guardrails or code"),
        ("POST", "/policy/templates/suggest", "run models, guardrails or code"),
        ("POST", "/auto_router/test_routing", "run models, guardrails or code"),
        ("POST", "/guardrails/test_custom_code", "run models, guardrails or code"),
        ("POST", "/cost/predict-cache", "run models, guardrails or code"),
        ("POST", "/skill-hub/submissions/sample/scan", "run models, guardrails or code"),
        ("POST", "/guardrails/apply_guardrail", "run models, guardrails or code"),
        ("POST", "/v1/mcp/server/sample/user-credential", "per-user credentials"),
        ("DELETE", "/v1/mcp/server/sample/user-credential", "per-user credentials"),
        ("POST", "/credentials/sample/user_connection/start", "per-user credentials"),
        ("GET", "/credentials/user_connections", "per-user credentials"),
        ("GET", "/v1/mcp/server/sample/user-env-vars", "per-user credentials"),
        ("POST", "/v1/mcp/server/sample/user-env-vars", "per-user credentials"),
        ("DELETE", "/v1/mcp/server/sample/user-env-vars", "per-user credentials"),
        ("POST", "/user/password/change", "per-user credentials"),
        ("GET", "/scim/v2/Users", "SCIM"),
        ("GET", "/lens/login", "Lens"),
        ("GET", "/fallback/login", "auth bootstrap"),
        ("PATCH", "/router/settings", "dataplane config"),
        ("GET", "/", "UI assets"),
    ],
)
def test_routes_that_stay_on_the_dataplane_are_denied_with_their_reason(method: str, path: str, fragment: str) -> None:
    decision: Final = decide(method, path)
    assert isinstance(decision, Denied), f"{method} {path} was allowed"
    assert fragment in decision.reason


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/brand_new_admin/list"),
        ("GET", "/ui"),
        ("GET", "/_next/static/app.js"),
        ("GET", "/openapi.json"),
        ("DELETE", "/key/list"),
        ("GET", "/credentialsx"),
        ("GET", "/auditor/logs"),
        ("GET", "/router_settings"),
        ("GET", "/healthz"),
        ("GET", "/v1/mcp/oauth/token"),
        # Behind the discovery switch, and it names no dataplane setting, so a control plane never carries it.
        ("GET", "/v1/agents/discovery/inventory"),
        ("GET", "/v1/agents/discovery/sources"),
        ("POST", "/v1/agents/discovery/sources"),
        ("PATCH", "/v1/agents/discovery/sources/source-id"),
        ("POST", "/v1/agents/discovery/sources/source-id/sync"),
        ("POST", "/v1/agents/discovery/stop"),
        ("POST", "/v1/agents/discovery/resume"),
    ],
)
def test_a_method_and_path_the_dataplane_does_not_serve_is_denied(method: str, path: str) -> None:
    assert decide(method, path) == Denied(path, NOT_SERVED)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/v1/change_requests"),
        ("POST", "/v1/change_requests"),
        ("GET", "/v1/change_requests/agents"),
        ("GET", "/v1/change_requests/change-id"),
        ("POST", "/v1/change_requests/change-id/decide"),
        ("POST", "/v1/change_requests/change-id/withdraw"),
        ("POST", "/v1/agents/agent-id/rollback"),
    ],
)
def test_a_change_request_path_is_allowed_only_with_the_switch_the_dataplane_must_report_on(
    method: str, path: str
) -> None:
    # While the switch is off these paths belong to a customer's pass-through, so the caller must ask first.
    assert decide(method, path) == Allowed(path, frozenset({"change_requests_own_route_only"}))


def test_a_route_without_a_switch_is_allowed_without_asking_the_dataplane() -> None:
    assert decide("GET", "/key/list") == Allowed("/key/list")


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
        "/key/../config/yaml",
    ],
)
def test_encoded_or_dotted_paths_are_denied(path: str) -> None:
    decision: Final = decide("GET", path)
    assert isinstance(decision, Denied) and decision.reason != NOT_SERVED, path


@pytest.mark.parametrize("path", ["/key/list%0A", "/key/list\n", "/key/info%0D", "/key/%00list", "/key/list%7F"])
def test_control_characters_in_a_management_path_are_denied(path: str) -> None:
    decision: Final = decide("GET", path)
    assert isinstance(decision, Denied) and decision.reason != NOT_SERVED, repr(decision)


def test_decided_path_is_the_decoded_path_the_dataplane_will_receive() -> None:
    assert decide("GET", "key/info%3Fx") == Denied(
        "/key/info%3Fx", "encoded or reserved path characters are not allowed"
    )
    assert decide("POST", "/team/my%20team/info") == Denied("/team/my team/info", NOT_SERVED)
    assert decide("GET", "/v1/access_group/my%20group") == Allowed("/v1/access_group/my group")


def test_single_trailing_slash_is_removed_without_allowing_empty_segments() -> None:
    assert decide("GET", "key/list/") == Allowed("/key/list")
    assert isinstance(decide("GET", "//x"), Denied)
    assert isinstance(decide("GET", "/a//b"), Denied)
    assert isinstance(decide("GET", "/key/list//"), Denied)


@pytest.mark.parametrize("path", ["/v1/change_requests", "/v1/change_requests/agents", "/v1/change_requests/change-id"])
def test_head_is_denied_on_a_switched_route_since_a_pass_through_would_answer_it(path: str) -> None:
    assert decide("HEAD", path) == Denied(path, NOT_SERVED)
    assert decide("HEAD", "/key/list") == Allowed("/key/list")
