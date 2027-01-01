"""Coverage test for the gateway / backend component allowlists.

The componentization scaffold splits the proxy FastAPI app into two runtime
components by trimming the route table inside a wrapped lifespan context:

  gateway.main  -> only paths matched by gateway/routes/allowlist.py
  litellm.runtime.backend.main  -> only paths matched by litellm/runtime/backend/routes/allowlist.py

The tests use the real component lifespans. Importing a component wraps the
shared proxy lifespan and assembles its database configuration, so the imports
below temporarily clear the database environment and restore the lifespan.
"""

import os
import sys
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from functools import partial
from itertools import chain
from typing import Final, Literal, NoReturn

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import BaseRoute, Mount, Route
from starlette.testclient import TestClient
from starlette.types import Lifespan

from tests._master_key import MASTER_KEY

# Importing ``litellm.proxy.proxy_server`` runs its module-level setup, which
# reads ``DATABASE_URL`` (Prisma) and ``LITELLM_MASTER_KEY``. Tier-zero CI
# runners don't set these. We pin throwaway values before the import so the
# test never depends on a live database or master key, then restore the prior
# environment so the throwaway values don't leak into sibling tests sharing the
# xdist worker (a leaked non-postgres ``DATABASE_URL`` makes DB-backed tests
# treat a phantom database as available instead of skipping).
_THROWAWAY_ENV = {
    "DATABASE_URL": "sqlite:///:memory:",
    "LITELLM_MASTER_KEY": MASTER_KEY,
}
_PRE_EXISTING_ENV = {key: os.environ.get(key) for key in _THROWAWAY_ENV}
for _key, _value in _THROWAWAY_ENV.items():
    os.environ.setdefault(_key, _value)

from prometheus_client import CollectorRegistry, Counter, make_asgi_app

# gateway/ and backend/ live at the repo root, not inside litellm/.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gateway.routes.allowlist import GATEWAY_MOUNT_PATHS
from litellm.integrations.lens.proxy import tracing_endpoints
from litellm.integrations.prometheus_metrics_endpoint import make_metrics_asgi_app, mount_metrics_app
from litellm.proxy._lazy_features import (
    LazyFeature,
    _lazy_routes,
    attach_lazy_features,
    inject_lazy_stubs,
    lazy_path_filter,
    load_lazy_features,
    loaded_lazy_modules,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.proxy_server import app
from litellm.runtime.backend.routes.allowlist import BACKEND_MOUNT_PATHS

for _key, _previous in _PRE_EXISTING_ENV.items():
    if _previous is None:
        os.environ.pop(_key, None)
    else:
        os.environ[_key] = _previous

_DB_ENV_KEYS = (
    "DATABASE_URL",
    "DIRECT_URL",
    "DATABASE_URL_READ_REPLICA",
    "DATABASE_HOST",
    "DATABASE_HOST_READ_REPLICA",
    "DATABASE_PASSWORD",
    "IAM_TOKEN_DB_AUTH",
    "AZURE_POSTGRESQL_AUTH",
)
_PRE_DB_ENV = {_key: os.environ.pop(_key, None) for _key in _DB_ENV_KEYS}
_PRE_COMPONENT_LIFESPAN = app.router.lifespan_context
from gateway.main import _gateway_lifespan, _is_gateway_route

app.router.lifespan_context = _PRE_COMPONENT_LIFESPAN
from litellm.runtime.backend.main import _backend_lifespan, _is_backend_route

app.router.lifespan_context = _PRE_COMPONENT_LIFESPAN
for _key, _previous in _PRE_DB_ENV.items():
    if _previous is not None:
        os.environ[_key] = _previous


@pytest.mark.parametrize(
    "component_lifespan", (None, _gateway_lifespan, _backend_lifespan), ids=("proxy", "gateway", "backend")
)
@pytest.mark.parametrize("eager", (False, True), ids=("lazy", "eager"))
@pytest.mark.parametrize("state_kind", ("enabled", "disabled", "stateless"))
def test_composed_lifespan_preserves_request_state_and_teardown(
    monkeypatch: pytest.MonkeyPatch,
    component_lifespan: Lifespan[Starlette] | None,
    eager: bool,
    state_kind: Literal["enabled", "disabled", "stateless"],
) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", str(eager).lower())
    receiver: Final = object()
    resource: Final = object()
    state: Final[Mapping[str, object]] = {
        "tracing_receiver": receiver if state_kind == "enabled" else None,
        "other_resource": resource,
    }
    events: Final[list[str]] = []  # mutable-ok: observe startup, requests and teardown across the ASGI boundary

    async def trace_state(request: Request) -> JSONResponse:
        events.append("request")
        assert events[0] == "startup" and "shutdown" not in events
        assert getattr(request.state, "other_resource", None) is (resource if state_kind != "stateless" else None)
        assert getattr(request.state, "tracing_receiver", None) is (receiver if state_kind == "enabled" else None)
        return JSONResponse({"keys": sorted(request.scope["state"])})

    def register_trace_route(application: Starlette, module: object) -> None:
        application.router.routes.append(Route("/v1/traces", trace_state))

    @asynccontextmanager
    async def stateful_lifespan(application: Starlette) -> AsyncGenerator[Mapping[str, object], None]:
        events.append("startup")
        application.router.routes.append(Route("/not-a-component-route", trace_state))
        try:
            yield state
        finally:
            events.append("shutdown")

    @asynccontextmanager
    async def stateless_lifespan(application: Starlette) -> AsyncGenerator[None, None]:
        async with stateful_lifespan(application):
            yield

    application: Final = type(app)(lifespan=stateless_lifespan if state_kind == "stateless" else stateful_lifespan)
    feature: Final = LazyFeature("traces", __name__, ("/v1/traces",), register_fn=register_trace_route)
    attach_lazy_features(application, (feature,))
    if component_lifespan is not None:
        application.router.lifespan_context = partial(component_lifespan, lifespan=application.router.lifespan_context)

    with TestClient(application) as client:
        response: Final = client.get("/v1/traces")
        assert response.status_code == 200, response.text
        assert response.json() == {"keys": [] if state_kind == "stateless" else sorted(state)}
        filtered: Final = client.get("/not-a-component-route")
        assert filtered.status_code == (200 if component_lifespan is None else 404), filtered.text
        assert events == (["startup", "request", "request"] if component_lifespan is None else ["startup", "request"])
    assert events == (
        ["startup", "request", "request", "shutdown"] if component_lifespan is None else ["startup", "request", "shutdown"]
    )


def _lazy_application(component_lifespan: Lifespan[Starlette] | None) -> FastAPI:
    application: Final = FastAPI()
    attach_lazy_features(application)
    application.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role="proxy_admin")
    if component_lifespan is not None:
        application.router.lifespan_context = partial(component_lifespan, lifespan=application.router.lifespan_context)
    return application


_SERVES_LAZY_INFERENCE: Final = pytest.mark.parametrize(
    ("component_lifespan", "serves_inference"),
    ((None, True), (_gateway_lifespan, True), (_backend_lifespan, False)),
    ids=("proxy", "gateway", "backend"),
)


@_SERVES_LAZY_INFERENCE
def test_backend_leaves_lazy_inference_routes_to_the_gateway(
    monkeypatch: pytest.MonkeyPatch, component_lifespan: Lifespan[Starlette] | None, serves_inference: bool
) -> None:
    monkeypatch.delenv("LITELLM_DISABLE_LAZY_ROUTES", raising=False)
    with TestClient(_lazy_application(component_lifespan)) as client:
        served: Final = {
            path: client.options(path).status_code != 404
            for path in ("/v1/messages", "/v1/messages/count_tokens", "/anthropic/v1/messages", "/v1/evals")
        }
        assert served == dict.fromkeys(served, serves_inference)
        kept: Final = {
            path: client.options(path).status_code
            for path in ("/guardrails/list", "/search_tools/list", "/mcp-rest/tools/list")
        }
        assert kept == dict.fromkeys(kept, 405)


@pytest.mark.parametrize("eager", (False, True), ids=("lazy", "eager"))
def test_backend_serves_admin_features_that_loaded_during_startup(monkeypatch: pytest.MonkeyPatch, eager: bool) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", str(eager).lower())

    @asynccontextmanager
    async def preloading_lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
        await load_lazy_features(application, frozenset({"skill_hub", "guardrails", "anthropic_passthrough"}))
        yield

    application: Final = FastAPI(lifespan=preloading_lifespan)
    attach_lazy_features(application)
    application.router.lifespan_context = partial(_backend_lifespan, lifespan=application.router.lifespan_context)
    expected: Final = {"/skill-hub/skills": 405, "/guardrails/list": 405, "/v1/messages": 404}
    with TestClient(application) as client:
        assert {path: client.options(path).status_code for path in expected} == expected
        assert client.options("/search_tools/list").status_code == 405
        after_another_load: Final = {path: client.options(path).status_code for path in expected}
        assert after_another_load == expected


@_SERVES_LAZY_INFERENCE
def test_backend_documents_no_lazy_inference_routes(
    monkeypatch: pytest.MonkeyPatch, component_lifespan: Lifespan[Starlette] | None, serves_inference: bool
) -> None:
    monkeypatch.delenv("LITELLM_DISABLE_LAZY_ROUTES", raising=False)
    application: Final = _lazy_application(component_lifespan)
    gateway_paths: Final = frozenset({"/v1/messages", "/v1/evals", "/anthropic/{endpoint}"})
    backend_paths: Final = frozenset({"/guardrails/list", "/search_tools/list", "/mcp-rest/tools/list", "/mcp"})
    application.openapi_schema = {"paths": {"/v1/messages": {}}}
    with TestClient(application):
        assert ("/v1/messages" in application.openapi()["paths"]) is serves_inference, "schema cached during startup"
        schema: Final = inject_lazy_stubs({}, loaded_lazy_modules(application), serves=lazy_path_filter(application))
        documented: Final = frozenset(schema["paths"])
        assert documented & gateway_paths == (gateway_paths if serves_inference else frozenset())
        assert backend_paths <= documented


@pytest.mark.parametrize(
    "component_lifespan", (None, _gateway_lifespan, _backend_lifespan), ids=("proxy", "gateway", "backend")
)
@pytest.mark.parametrize("eager", (False, True), ids=("lazy", "eager"))
@pytest.mark.parametrize("phase", ("startup", "shutdown"))
def test_composed_lifespan_propagates_lifecycle_failures(
    monkeypatch: pytest.MonkeyPatch, component_lifespan: Lifespan[Starlette] | None, eager: bool, phase: str
) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", str(eager).lower())
    failure: Final = RuntimeError(f"{phase} failed")
    events: Final[list[str]] = []  # mutable-ok: observe lifecycle events across the ASGI boundary

    @asynccontextmanager
    async def inner_lifespan(application: Starlette) -> AsyncGenerator[Mapping[str, object], None]:
        events.append("startup")
        if phase == "startup":
            raise failure
        yield {}
        events.append("shutdown")
        raise failure

    application: Final = type(app)(lifespan=inner_lifespan)
    attach_lazy_features(application, ())
    if component_lifespan is not None:
        application.router.lifespan_context = partial(component_lifespan, lifespan=application.router.lifespan_context)

    with pytest.raises(RuntimeError) as caught:
        with TestClient(application):
            events.append("serving")
    assert caught.value is failure
    assert events == (["startup"] if phase == "startup" else ["startup", "serving", "shutdown"])


def test_backend_serves_the_signed_in_artifact_list_and_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.artifacts.endpoints import router
    from tests.unit.proxy.artifacts.fakes import fake_prisma

    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": True})
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma())
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    application: Final = FastAPI()
    application.include_router(router)
    application.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="owner")
    application.router.lifespan_context = partial(_backend_lifespan, lifespan=application.router.lifespan_context)

    with TestClient(application) as client:
        response: Final = client.get("/artifact/list", params={"scope": "library"})
        upload: Final = client.post("/public/artifact/upload", params={"upload_id": "0" * 32})

    assert response.status_code == 200, response.text
    assert response.json()["artifacts"] == []
    assert upload.status_code == 503 and "Redis" in upload.json()["detail"]


def test_public_artifact_upload_answers_404_before_redis_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from litellm.proxy import proxy_server
    from litellm.proxy.artifacts.endpoints import router
    from tests.unit.proxy.artifacts.fakes import fake_prisma

    redis: Final = Mock(spec_set=["async_register_script"])
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": False})
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma())
    application: Final = FastAPI()
    application.include_router(router)
    application.router.lifespan_context = partial(_backend_lifespan, lifespan=application.router.lifespan_context)

    for cache in (None, redis):
        monkeypatch.setattr(proxy_server, "redis_usage_cache", cache)
        with TestClient(application) as client:
            upload: Final = client.post("/public/artifact/upload", params={"upload_id": "0" * 32})
        assert upload.status_code == 404, upload.text
        assert upload.json() == {"detail": "Artifact not found"}

    redis.async_register_script.assert_not_called()


@pytest.mark.parametrize("component_lifespan", (_gateway_lifespan, _backend_lifespan), ids=("gateway", "backend"))
@pytest.mark.parametrize("path", ("/v1/traces", "/v1/logs"))
def test_otlp_upload_routes_authenticate_and_answer_on_each_component(
    component_lifespan: Lifespan[Starlette], path: str
) -> None:
    application: Final = FastAPI()
    application.include_router(tracing_endpoints.router)
    application.dependency_overrides[tracing_endpoints.provide_receiver] = lambda: None
    application.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(api_key="sk-team-a", team_id="team-a")
    application.router.lifespan_context = partial(component_lifespan, lifespan=application.router.lifespan_context)

    with TestClient(application) as client:
        response: Final = client.post(
            path, content=b'{"resourceLogs": []}', headers={"content-type": "application/json"}
        )

    assert response.status_code == 501, response.text
    assert response.json() == {"message": "Agent tracing is not enabled on this gateway."}


@pytest.mark.parametrize("component_lifespan", (_gateway_lifespan, _backend_lifespan), ids=("gateway", "backend"))
@pytest.mark.parametrize("path", ("/v1/traces", "/v1/logs"))
def test_otlp_upload_routes_refuse_a_rejected_key_on_each_component(
    component_lifespan: Lifespan[Starlette], path: str
) -> None:
    application: Final = FastAPI()
    application.include_router(tracing_endpoints.router)

    def reject_key() -> NoReturn:
        raise HTTPException(status_code=401, detail="Invalid key")

    application.dependency_overrides[tracing_endpoints.provide_receiver] = lambda: None
    application.dependency_overrides[user_api_key_auth] = reject_key
    application.router.lifespan_context = partial(component_lifespan, lifespan=application.router.lifespan_context)

    with TestClient(application) as client:
        response: Final = client.post(
            path, content=b'{"resourceLogs": []}', headers={"content-type": "application/json"}
        )

    assert response.status_code == 401, response.text
    assert response.json() == {"detail": "Invalid key"}


def test_backend_mount_paths_defined():
    """BACKEND_MOUNT_PATHS constant must exist and be a frozenset."""
    assert isinstance(BACKEND_MOUNT_PATHS, frozenset), \
        f"BACKEND_MOUNT_PATHS must be a frozenset, got {type(BACKEND_MOUNT_PATHS)}"
    assert len(BACKEND_MOUNT_PATHS) > 0, \
        "BACKEND_MOUNT_PATHS must contain at least one Mount path"


def test_swagger_mount_in_backend_allowlist():
    """The /swagger Mount must be in BACKEND_MOUNT_PATHS."""
    assert "/swagger" in BACKEND_MOUNT_PATHS, \
        "/swagger Mount path must be in BACKEND_MOUNT_PATHS"


def test_backend_keeps_swagger_mount():
    """Verify that Mounts in BACKEND_MOUNT_PATHS are kept on the backend."""
    backend_mounts = {
        getattr(r, "path")
        for r in app.router.routes
        if isinstance(r, Mount) and getattr(r, "path", None) in BACKEND_MOUNT_PATHS
    }
    assert "/swagger" in backend_mounts, \
        "/swagger Mount is expected on the proxy app and should be in BACKEND_MOUNT_PATHS"


def test_backend_drops_non_allowlisted_mounts():
    """Verify that Mounts NOT in BACKEND_MOUNT_PATHS would be dropped from backend."""
    for path in ("/ui", "/_next", "/litellm-asset-prefix/_next"):
        assert not _is_backend_route(Mount(path, app=make_asgi_app())), f"Mount {path} must not be served by the backend"


def test_gateway_mount_paths_defined():
    """GATEWAY_MOUNT_PATHS constant must exist and expose /metrics."""
    assert isinstance(GATEWAY_MOUNT_PATHS, frozenset), \
        f"GATEWAY_MOUNT_PATHS must be a frozenset, got {type(GATEWAY_MOUNT_PATHS)}"
    assert "/metrics" in GATEWAY_MOUNT_PATHS, \
        "/metrics Mount path must be in GATEWAY_MOUNT_PATHS"


def test_gateway_trim_keeps_metrics_mount():
    """The Prometheus /metrics Mount must survive the gateway route trim.

    Regression test for https://github.com/BerriAI/litellm/issues/30291:
    ``_is_gateway_route`` used to reject every Mount before the allowlist
    check, so the /metrics Mount registered by
    ``PrometheusLogger._mount_metrics_endpoint()`` was dropped at startup and
    the gateway returned 404 on /metrics.
    """
    metrics_mount = Mount("/metrics", app=make_asgi_app())
    routes = [*app.router.routes, metrics_mount]
    trimmed = [r for r in routes if _is_gateway_route(r)]
    assert metrics_mount in trimmed, \
        "/metrics Mount must survive the gateway route trim"


@pytest.mark.parametrize("enabled", (False, True))
def test_backend_serves_metrics_after_startup_when_enabled(enabled: bool) -> None:
    registry: Final = CollectorRegistry()
    failures: Final = Counter("litellm_postgres_failed_requests", "Failed database requests", registry=registry)
    failures.inc(2)

    @asynccontextmanager
    async def lifespan(application: Starlette) -> AsyncGenerator[None, None]:
        if enabled:
            mount_metrics_app(application, make_metrics_asgi_app(registry))
        yield

    application: Final = FastAPI(lifespan=partial(_backend_lifespan, lifespan=lifespan))
    with TestClient(application, follow_redirects=False) as client:
        response: Final = client.get("/metrics")
        assert response.status_code == (200 if enabled else 404), f"{response.status_code} {dict(response.headers)}"
        if enabled:
            assert "litellm_postgres_failed_requests_total 2.0\n" in response.text


def test_gateway_drops_admin_ui_mounts():
    for path in ("/ui", "/_next", "/litellm-asset-prefix/_next"):
        assert not _is_gateway_route(Mount(path, app=make_asgi_app())), \
            f"Mount {path} must not be served by the gateway"


@pytest.mark.parametrize(
    ("component_lifespan", "viewer_status"),
    ((None, 200), (_backend_lifespan, 200), (_gateway_lifespan, 404)),
    ids=("proxy", "backend", "gateway"),
)
@pytest.mark.parametrize(
    ("docs_path", "swagger_path", "schema_path"),
    (("/", "/swagger", "/openapi.json"), ("/v1/models/reference", "/v1/models/swagger", "/custom-schema.json")),
    ids=("defaults", "custom"),
)
def test_component_serves_expected_documentation(
    component_lifespan, viewer_status, docs_path, swagger_path, schema_path
):
    from litellm.proxy.scalar_reference import mount_api_references

    @asynccontextmanager
    async def lifespan(application: Starlette) -> AsyncGenerator[None, None]:
        yield

    application = FastAPI(
        docs_url=None,
        redoc_url=None,
        openapi_url=schema_path,
        lifespan=lifespan if component_lifespan is None else partial(component_lifespan, lifespan=lifespan),
    )
    mount_api_references(application, docs_path, swagger_path)

    @application.get("/")
    async def status():
        return "LiteLLM: RUNNING"

    with TestClient(application) as client:
        schema = client.get(schema_path)
        assert schema.status_code == 200
        assert "/" in schema.json()["paths"]
        assert client.get(swagger_path).status_code == viewer_status
        assert client.get("/docs/oauth2-redirect").status_code == viewer_status
        assert client.get("/scalar/scalar-1.81.0.js").status_code == viewer_status
        assert client.get("/swagger/swagger-ui-bundle.js").status_code == viewer_status

        reference = client.get(docs_path)
        if docs_path == "/" and viewer_status == 404:
            assert reference.status_code == 200
            assert reference.json() == "LiteLLM: RUNNING"
        else:
            assert reference.status_code == viewer_status
            if viewer_status == 200:
                assert "/scalar/reference.js" in reference.text


def test_gateway_keeps_memory_summary_and_trims_the_other_debug_routes():
    """The gateway serves /debug/memory/summary, since the RSS that matters is the
    serving worker's and the memory regression e2e test reads it on every gateway
    replica; the heavier and mutating /debug/memory routes stay on the backend."""
    debug_memory_routes = {
        getattr(r, "path"): r for r in app.router.routes if str(getattr(r, "path", "")).startswith("/debug/memory/")
    }
    assert {"/debug/memory/summary", "/debug/memory/details", "/debug/memory/gc/configure"} <= set(debug_memory_routes)
    assert _is_gateway_route(debug_memory_routes["/debug/memory/summary"]), \
        "/debug/memory/summary must survive the gateway route trim"
    for path in ("/debug/memory/details", "/debug/memory/gc/configure"):
        assert not _is_gateway_route(debug_memory_routes[path]), f"{path} must not be served by the gateway"


@pytest.mark.parametrize(
    ("path", "served"),
    [
        ("/eu_jev/v1/systemone", True),
        ("/eu_jev/v1/systemone2", False),
        ("/eu_jev/v1/systemone/{subpath:path}", False),
        ("/eu_jev/custom", False),
    ],
)
def test_gateway_serves_the_eu_jev_decision_route_and_no_other_eu_jev_path(path: str, served: bool) -> None:
    async def endpoint() -> None:
        return None

    assert _is_gateway_route(Route(path, endpoint, methods=["POST"])) is served


def _http_operations(routes: Sequence[BaseRoute]) -> Iterator[tuple[str, str]]:
    for route in routes:
        if isinstance(route, APIRoute):
            for method in route.methods:
                yield method, route.path


@pytest.mark.asyncio
async def test_registered_http_routes_survive_split_startup() -> None:
    on_demand: Final = frozenset(map(id, chain.from_iterable(_lazy_routes(app).values())))
    routes: Final = tuple(route for route in app.routes if isinstance(route, APIRoute) and id(route) not in on_demand)
    registered: Final = frozenset(_http_operations(routes))
    backend: Final = FastAPI(routes=list(routes))
    gateway: Final = FastAPI(routes=list(routes))
    async with (
        _backend_lifespan(backend, lifespan=backend.router.lifespan_context),
        _gateway_lifespan(gateway, lifespan=gateway.router.lifespan_context),
    ):
        unassigned: Final = registered.difference(_http_operations(backend.routes), _http_operations(gateway.routes))

    known_chat_gaps: Final = frozenset((
        ("GET", "/v1/litellm-chat/a2a-agents"),
        ("GET", "/v1/litellm-chat/mcp-servers"),
        ("GET", "/v1/litellm-chat/conversations"),
        ("POST", "/v1/litellm-chat/conversations"),
        ("GET", "/v1/litellm-chat/conversations/{chat_id}"),
        ("PATCH", "/v1/litellm-chat/conversations/{chat_id}"),
        ("DELETE", "/v1/litellm-chat/conversations/{chat_id}"),
        ("POST", "/v1/litellm-chat/vercel-ai/chat"),
    ))
    assert unassigned == registered & known_chat_gaps, (
        f"HTTP routes lost during split startup: {sorted(unassigned - known_chat_gaps)}. "
        f"Remove restored Chat routes from the exceptions: {sorted((registered & known_chat_gaps) - unassigned)}."
    )


def test_every_app_mount_is_assigned_to_a_component():
    """Every Mount on the proxy app must be consciously assigned to a component.

    A Mount must be kept by the gateway (GATEWAY_MOUNT_PATHS), kept by the
    backend (BACKEND_MOUNT_PATHS), or be a static mount served by the
    dedicated UI container. A Mount matching none of these is unreachable in
    a componentized deployment, which is exactly how the /metrics Mount was
    silently dropped.
    """
    ui_served_prefixes = ("/ui", "/_next", "/litellm-asset-prefix")
    mounts = [*app.router.routes, Mount("/metrics", app=make_asgi_app())]
    unassigned = {
        path
        for r in mounts
        if isinstance(r, Mount)
        and (path := getattr(r, "path", None)) is not None
        and path not in GATEWAY_MOUNT_PATHS
        and path not in BACKEND_MOUNT_PATHS
        and not path.startswith(ui_served_prefixes)
    }
    assert not unassigned, (
        f"{len(unassigned)} Mount(s) are not exposed on any component. "
        f"Add them to GATEWAY_MOUNT_PATHS, BACKEND_MOUNT_PATHS, or serve them "
        f"from the UI container:\n  " + "\n  ".join(sorted(unassigned))
    )


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Admin MCP requires Python 3.12+")
@pytest.mark.parametrize(
    "component_lifespan", (None, _gateway_lifespan, _backend_lifespan), ids=("proxy", "gateway", "backend")
)
@pytest.mark.parametrize("enabled", (False, True))
def test_admin_mcp_survives_only_management_component_lifespans(
    monkeypatch: pytest.MonkeyPatch, component_lifespan: Lifespan[Starlette] | None, enabled: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.admin_mcp import admin_mcp_lifespan

    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setenv("LITELLM_ENABLE_ADMIN_MCP", str(enabled).lower())
    for name in (
        "PROXY_BASE_URL", "LITELLM_MCP_PUBLIC_URL", "LITELLM_ADMIN_TOOLS", "LITELLM_ADMIN_READ_ONLY",
        "LITELLM_ADMIN_RESPONSE_VIEW", "LITELLM_ADMIN_SCHEMA_MODE",
    ):
        monkeypatch.delenv(name, raising=False)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[Mapping[str, object], None]:
        async with admin_mcp_lifespan(application):
            yield {"tracing_receiver": None}

    application: Final = FastAPI(lifespan=lifespan)

    @application.get("/user/info")
    async def user_info() -> dict[str, object]:
        return {
            "user_id": "admin", "user_info": {"user_id": "admin", "user_role": "proxy_admin"},
            "admin_mcp_permissions": {"tools": ["list_teams"], "action_allowed": True},
        }

    if component_lifespan is not None:
        application.router.lifespan_context = partial(component_lifespan, lifespan=application.router.lifespan_context)
    for _ in range(2):
        with TestClient(application, base_url="http://localhost:4000") as client:
            response: Final = client.post(
                "/admin/mcp",
                headers={"Authorization": "Bearer admin", "Accept": "application/json, text/event-stream"},
                json={
                    "jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26", "capabilities": {},
                        "clientInfo": {"name": "component-test", "version": "1"},
                    },
                },
            )
            expected_status: Final = 200 if enabled and component_lifespan is not _gateway_lifespan else 404
            assert response.status_code == expected_status, response.text
            if response.status_code == 200:
                assert response.json()["result"]["serverInfo"]["name"] == "litellm-admin-mcp"
