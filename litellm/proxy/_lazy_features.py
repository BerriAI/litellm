"""
Lazy registration for optional feature routers. Each LAZY_FEATURES entry
imports its module only on the first request matching its path prefix,
saving ~700 MB at idle for deployments that don't use these features.
First hit pays the import cost (1-3 s for heavy modules); /openapi.json
omits each feature's routes until the feature is warmed. Setting
LITELLM_DISABLE_LAZY_ROUTES registers every feature at worker startup
instead, so the route table is complete before the first request.
"""

import asyncio
import importlib
import os
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias

from starlette.routing import BaseRoute, Match
from starlette.types import ASGIApp, Lifespan, Receive, Scope, Send

from litellm._logging import verbose_proxy_logger
from litellm.integrations.otel.mount import name_server_span_after_route_load
from litellm.litellm_core_utils.core_helpers import has_attributes, require_attributes
from litellm.proxy.route_metadata import RouteCategory, include_router, mark_routes
from litellm.proxy.route_priority import (
    builtin_pass_through_routes_first,
    configured_pass_through_routes_first,
    hot_routes_first,
)

if TYPE_CHECKING:
    from fastapi import APIRouter, FastAPI


class _RouterModule(Protocol):
    @property
    def router(self) -> "APIRouter": ...


class _ClaudeCodeMarketplaceModule(Protocol):
    @property
    def claude_code_marketplace_router(self) -> "APIRouter": ...


class _ScimModule(Protocol):
    @property
    def scim_router(self) -> "APIRouter": ...


class _AsgiAppModule(Protocol):
    @property
    def app(self) -> ASGIApp: ...


def _module_router(module: object) -> "APIRouter":
    return require_attributes(module, _RouterModule, "router").router


def _claude_code_marketplace_router(module: object) -> "APIRouter":
    marketplace_module: Final = require_attributes(
        module, _ClaudeCodeMarketplaceModule, "claude_code_marketplace_router"
    )
    return marketplace_module.claude_code_marketplace_router


def _scim_router(module: object) -> "APIRouter":
    return require_attributes(module, _ScimModule, "scim_router").scim_router


def _module_app(module: object) -> ASGIApp:
    return require_attributes(module, _AsgiAppModule, "app").app


def _include_router(
    router_of: Callable[[object], "APIRouter"] = _module_router,
) -> Callable[["FastAPI", object], None]:
    def _register(app: "FastAPI", module: object) -> None:
        app.include_router(router_of(module))

    return _register


def _mount_app(prefix: str, app_of: Callable[[object], ASGIApp] = _module_app) -> Callable[["FastAPI", object], None]:
    def _register(app: "FastAPI", module: object) -> None:
        app.mount(path=prefix, app=app_of(module))

    return _register


def _include_skill_hub(app: "FastAPI", module: object) -> None:
    from litellm.proxy.discovery_endpoints.skill_hub_auto_refresh import router as refresh_schedule_router
    from litellm.proxy.discovery_endpoints.skill_hub_submissions import router
    from litellm.proxy.discovery_endpoints.skill_scanning import router as scan_router

    _include_router()(app, module)
    app.include_router(router)
    app.include_router(scan_router)
    app.include_router(refresh_schedule_router)


@dataclass(frozen=True)
class LazyFeature:
    name: str
    module_path: str
    path_prefixes: tuple[str, ...]
    route_category: RouteCategory | None = None
    register_fn: Callable[["FastAPI", object], None] = field(default_factory=lambda: _include_router(_module_router))
    # For routes whose path has a leading parameter (e.g. /{server}/authorize)
    # — startswith can't match those, so the matcher also checks endswith.
    path_suffixes: tuple[str, ...] = ()
    # Keep the stub injected even after load — for mounted ASGI sub-apps
    # whose routes don't appear in the parent app's openapi spec.
    persistent_swagger_stub: bool = False

    def matches(self, path: str) -> bool:
        return any(path.startswith(p) for p in self.path_prefixes) or any(path.endswith(s) for s in self.path_suffixes)


LazyPathFilter: TypeAlias = Callable[[LazyFeature, str], bool]

LAZY_FEATURES: Final[tuple[LazyFeature, ...]] = (
    LazyFeature(
        name="guardrails",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.guardrails.guardrail_endpoints",
        path_prefixes=(
            "/guardrails",
            "/v2/guardrails",
            "/apply_guardrail",
            "/policies/usage",
        ),
    ),
    LazyFeature(
        name="policies",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.management_endpoints.policy_endpoints",
        # Trailing slash to avoid matching /policies/... (policy_engine).
        path_prefixes=("/policy/", "/utils/test_policies_and_guardrails"),
    ),
    LazyFeature(
        name="policy_engine",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.policy_engine.policy_endpoints",
        path_prefixes=("/policies",),
    ),
    LazyFeature(
        name="policy_resolve",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.policy_engine.policy_resolve_endpoints",
        path_prefixes=("/policies/resolve", "/policies/attachments/estimate-impact"),
    ),
    LazyFeature(
        name="agent_discovery",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.agent_discovery.api",
        path_prefixes=("/v1/agents/discovery/",),
    ),
    LazyFeature(
        name="agents",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.agent_endpoints.endpoints",
        path_prefixes=("/v1/agents", "/agents", "/agent/"),
    ),
    LazyFeature(
        name="gemini_agents",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.google_endpoints.agents_endpoints",
        path_prefixes=("/v1beta/agents",),
    ),
    LazyFeature(
        name="a2a",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.agent_endpoints.a2a_endpoints",
        # ``/v1/a2a/{agent_id}/message/send`` and ``/message/stream`` are caught via suffixes so the
        # ``/v1/a2a`` prefix doesn't subsume the discover prefix below.
        path_prefixes=("/a2a",),
        path_suffixes=("/message/send", "/message/stream"),
    ),
    LazyFeature(
        name="a2a_registration",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.a2a.endpoints",
        path_prefixes=("/v1/a2a/discover",),
    ),
    LazyFeature(
        name="vector_stores",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.vector_store_endpoints.endpoints",
        path_prefixes=("/v1/vector_stores", "/vector_stores", "/v1/indexes"),
    ),
    LazyFeature(
        name="vector_store_management",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.vector_store_endpoints.management_endpoints",
        # Trailing slash to avoid matching /vector_stores/... (vector_stores).
        path_prefixes=("/vector_store/", "/v1/vector_store/"),
    ),
    LazyFeature(
        name="vector_store_files",
        route_category=RouteCategory.INFERENCE,
        # Routes appear under both /v1/vector_stores/{id}/files and the
        # un-versioned form, so both prefixes must trigger the load.
        module_path="litellm.proxy.vector_store_files_endpoints.endpoints",
        path_prefixes=("/v1/vector_stores", "/vector_stores"),
    ),
    LazyFeature(
        name="tools",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.management_endpoints.tool_management_endpoints",
        path_prefixes=("/v1/tool", "/tool"),
    ),
    LazyFeature(
        name="model_insights",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.management_endpoints.model_insights_endpoints",
        path_prefixes=("/model-insights",),
    ),
    LazyFeature(
        name="search_tools",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.search_endpoints.search_tool_management",
        path_prefixes=("/search_tools",),
    ),
    # mcp_management owns most /v1/mcp/* admin routes; mcp_app is the mounted
    # streaming sub-app at /mcp.
    LazyFeature(
        name="mcp_management",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.management_endpoints.mcp_management_endpoints",
        path_prefixes=("/v1/mcp/",),
    ),
    LazyFeature(
        # Serves OAuth dance endpoints (/authorize, /token, /callback,
        # /register) plus several /.well-known/ discovery URLs at the proxy
        # root — needed for MCP-over-OAuth flows even before /mcp is hit.
        # Registered before mcp_byok_oauth, which also claims the root
        # /.well-known/oauth-authorization-server: the root document is the
        # gateway's own authorization server metadata (token endpoint /token).
        name="mcp_discoverable",
        route_category=RouteCategory.AUTH,
        module_path="litellm.proxy.mcp_server.discoverable_endpoints",
        path_prefixes=(
            "/oauth/client-metadata.json",
            "/.well-known/oauth-",
            "/.well-known/openid-configuration",
            "/.well-known/jwks.json",
            "/.well-known/litellm-cli-auth",
            "/authorize",
            "/token",
            "/callback",
            "/register",
            "/revoke",
            "/introspect",
        ),
        # Catches the /{mcp_server_name}/authorize|token|register variants.
        path_suffixes=("/authorize", "/token", "/register"),
    ),
    LazyFeature(
        # Also serves /.well-known/oauth-* (OAuth metadata discovery).
        # No /mcp/oauth prefix here: the mounted /mcp sub-app would
        # shadow it, and there are no actual routes there anyway.
        name="mcp_byok_oauth",
        route_category=RouteCategory.AUTH,
        module_path="litellm.proxy.mcp_server.byok_oauth_endpoints",
        path_prefixes=("/v1/mcp/oauth", "/.well-known/oauth-"),
    ),
    LazyFeature(
        name="mcp_rest",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.mcp_server.rest_endpoints",
        path_prefixes=("/mcp-rest",),
    ),
    LazyFeature(
        # Hardcoded /mcp matches BASE_MCP_ROUTE; importing the constant
        # here would defeat lazy loading.
        name="mcp_app",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.mcp_server.server",
        path_prefixes=("/mcp",),
        register_fn=_mount_app("/mcp", app_of=_module_app),
        persistent_swagger_stub=True,
    ),
    LazyFeature(
        name="config_overrides",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.management_endpoints.config_override_endpoints",
        path_prefixes=("/config_overrides",),
    ),
    LazyFeature(
        name="codex_passthrough",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.pass_through_endpoints.codex_passthrough_endpoints",
        path_prefixes=("/backend-api/codex/",),
    ),
    LazyFeature(
        name="antigravity_subscription",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.pass_through_endpoints.antigravity_subscription",
        path_prefixes=("/antigravity/code-assist/",),
    ),
    LazyFeature(
        name="cursor_cli_passthrough",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.pass_through_endpoints.cursor_cli_passthrough_endpoints",
        path_prefixes=("/cursor-cli/",),
    ),
    LazyFeature(
        name="llm_passthrough",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints",
        path_prefixes=(
            "/anthropic/",
            "/assemblyai/",
            "/azure/",
            "/azure_ai/",
            "/azure_speech/",
            "/bedrock/",
            "/cohere/",
            "/comprehendmedical",
            "/cursor/",
            "/deepgram/",
            "/eu.assemblyai/",
            "/fal_ai/",
            "/gemini/",
            "/gigachat/",
            "/milvus/",
            "/mistral/",
            "/nvidia_nim/",
            "/openai/",
            "/opensearch/",
            "/openai_passthrough/",
            "/tinyfish/",
            "/transcribe",
            "/eu_jev/",
            "/laya/",
            "/bespoke/",
            "/openrouter/",
            "/vertex-ai/",
            "/vertex_ai/",
            "/vllm/",
            "/watsonx/",
        ),
    ),
    LazyFeature(
        name="realtime",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.realtime_endpoints.endpoints",
        path_prefixes=("/openai/v1/realtime", "/v1/realtime", "/realtime"),
    ),
    LazyFeature(
        name="live_sessions",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.realtime_endpoints.live_endpoints",
        path_prefixes=("/openai/v1/live", "/v1/live", "/live"),
    ),
    LazyFeature(
        name="anthropic_passthrough",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.anthropic_endpoints.endpoints",
        path_prefixes=("/v1/messages", "/anthropic", "/api/event_logging"),
    ),
    LazyFeature(
        name="anthropic_skills",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.anthropic_endpoints.skills_endpoints",
        path_prefixes=("/v1/skills", "/skills"),
    ),
    LazyFeature(
        name="claude_code_gateway",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.anthropic_endpoints.gateway_endpoints",
        path_prefixes=("/claude_code_gateway",),
    ),
    LazyFeature(
        name="langfuse_passthrough",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.vertex_ai_endpoints.langfuse_endpoints",
        path_prefixes=("/langfuse",),
    ),
    LazyFeature(
        name="evals",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.openai_evals_endpoints.endpoints",
        path_prefixes=("/v1/evals", "/evals"),
    ),
    LazyFeature(
        name="decisions",
        route_category=RouteCategory.INFERENCE,
        module_path="litellm.proxy.decisions_endpoints.endpoints",
        path_prefixes=(
            "/v1/decisions",
            "/decisions",
            "/v1/systemone",
            "/systemone",
            "/v1beta/decisions",
            "/v1/extraction",
            "/extraction",
        ),
    ),
    LazyFeature(
        name="skill_hub",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.discovery_endpoints.skill_hub_endpoints",
        path_prefixes=("/skill-hub",),
        register_fn=_include_skill_hub,
    ),
    LazyFeature(
        name="claude_code_marketplace",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.anthropic_endpoints.claude_code_endpoints",
        path_prefixes=("/claude-code",),
        register_fn=_include_router(_claude_code_marketplace_router),
    ),
    LazyFeature(
        name="scim",
        route_category=RouteCategory.SCIM,
        module_path="litellm.proxy.management_endpoints.scim.scim_v2",
        path_prefixes=("/scim",),
        register_fn=_include_router(_scim_router),
    ),
    LazyFeature(
        name="cloudzero",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.spend_tracking.cloudzero_endpoints",
        path_prefixes=("/cloudzero",),
    ),
    LazyFeature(
        name="vantage",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.spend_tracking.vantage_endpoints",
        path_prefixes=("/vantage",),
    ),
    LazyFeature(
        name="prompts",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.prompts.prompt_endpoints",
        path_prefixes=("/prompts", "/utils/dotprompt_json_converter"),
    ),
    LazyFeature(
        name="jwt_mappings",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.management_endpoints.jwt_key_mapping_endpoints",
        path_prefixes=("/jwt/key/mapping",),
    ),
    LazyFeature(
        name="compliance",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.management_endpoints.compliance_endpoints",
        path_prefixes=("/compliance",),
    ),
    LazyFeature(
        name="access_groups",
        route_category=RouteCategory.MANAGEMENT,
        module_path="litellm.proxy.management_endpoints.access_group_endpoints",
        path_prefixes=("/access_group", "/v1/access_group", "/v1/unified_access_group"),
    ),
)


class LazyFeatureMiddleware:
    """ASGI middleware that imports + registers a feature router on first
    matching request. Idempotent; once loaded, subsequent requests skip."""

    def __init__(
        self,
        app: ASGIApp,
        fastapi_app: "FastAPI",
        features: tuple[LazyFeature, ...] = LAZY_FEATURES,
    ):
        self.app = app
        self._fastapi_app = fastapi_app
        self._features = features
        # SERVER_ROOT_PATH is a process-startup env var, cache it
        # once instead of recomputing per request. Lazy import to avoid
        # pulling proxy.utils into this module's import graph at startup
        # (proxy_server imports both).
        from litellm.proxy.utils import get_server_root_path

        self._root_path = get_server_root_path()
        # Loaded set / per-feature locks live on app.state so the warm endpoint
        # and the middleware share them — preventing duplicate registrations
        # when both paths fire for the same feature.
        if not hasattr(fastapi_app.state, "lazy_loaded"):
            fastapi_app.state.lazy_loaded = set()
            fastapi_app.state.lazy_locks = {}

    @property
    def _loaded(self) -> set[str]:
        return _lazy_loaded(self._fastapi_app)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Short-circuit once every feature has loaded.
        if scope["type"] in ("http", "websocket") and len(self._loaded) < len(self._features):
            path: str = str(_scope_value(scope, "path"))
            # Strip the request's root_path so prefix matching works under a
            # server root path. Without this, requests like /api/v1/policies/...
            # never match the registered prefixes (/policies/...) and lazy
            # features stay unloaded — every endpoint under them returns 404.
            # scope["root_path"] wins over the cached env scalar: FastAPI
            # stamps SERVER_ROOT_PATH there, and PerRequestRootPathMiddleware
            # resolves SERVER_ROOT_PATHS prefixes there per request. The
            # `+ "/"` boundary prevents false-positive matches (e.g. /apiv2
            # against root /api); a pre-stripped path is left alone.
            root_path: Final = str(_scope_value(scope, "root_path")) or self._root_path
            if root_path and path.startswith(root_path + "/"):
                path = path[len(root_path) :]  # rebind-ok: local strip after the boundary check above
            for feat in self._features:
                if feat.module_path in self._loaded or not feat.matches(path):
                    continue
                if _eager_route_wins(self._fastapi_app, feat, scope):
                    continue
                await _force_load(self._fastapi_app, feat, self._features)
        name_server_span_after_route_load(len(self._fastapi_app.routes))
        await self.app(scope, receive, send)


def _scope_value(scope: Mapping[str, object], key: str) -> object:
    return scope.get(key, "")


class _LazySlotsState(Protocol):
    @property
    def lazy_slots(self) -> Mapping[str, BaseRoute | None]: ...


class _LazyRoutesState(Protocol):
    @property
    def lazy_routes(self) -> Mapping[str, tuple[BaseRoute, ...]]: ...


def _lazy_slots(app: "FastAPI") -> Mapping[str, BaseRoute | None]:
    state: Final = app.state
    return state.lazy_slots if has_attributes(state, _LazySlotsState, "lazy_slots") else MappingProxyType({})


def _lazy_routes(app: "FastAPI") -> Mapping[str, tuple[BaseRoute, ...]]:
    state: Final = app.state
    return state.lazy_routes if has_attributes(state, _LazyRoutesState, "lazy_routes") else MappingProxyType({})


class _LazyPathFilterState(Protocol):
    @property
    def serves_lazy_path(self) -> LazyPathFilter: ...


def _serves_every_path(feat: LazyFeature, path: str) -> bool:
    return True


def limit_lazy_paths(app: "FastAPI", serves: LazyPathFilter) -> None:
    """Applies to features that loaded during startup as well as to those that load later."""
    by_module: Final = MappingProxyType({feat.module_path: feat for feat in _attached_features(app)})
    app.state.serves_lazy_path = serves  # rebind-ok: the app owns which lazy paths it serves
    app.state.lazy_routes = MappingProxyType(  # rebind-ok: the app owns the record of which routes each feature added
        {
            module_path: tuple(r for r in routes if serves(by_module[module_path], str(getattr(r, "path", ""))))
            for module_path, routes in _lazy_routes(app).items()
        }
    )


def lazy_path_filter(app: "FastAPI") -> LazyPathFilter:
    state: Final = app.state
    if not has_attributes(state, _LazyPathFilterState, "serves_lazy_path"):
        return _serves_every_path
    return state.serves_lazy_path


def reserve_lazy_slot(app: "FastAPI", name: str, features: tuple[LazyFeature, ...] = LAZY_FEATURES) -> None:
    """Record the route the feature's router used to be included after, so its routes
    are spliced back in there once it loads and keep the same precedence. Anchoring on
    the route rather than its index survives later reordering of the table."""
    feat: Final = next(f for f in features if f.name == name)
    anchor: Final = app.router.routes[-1] if app.router.routes else None
    app.state.lazy_slots = MappingProxyType({**_lazy_slots(app), feat.module_path: anchor})


def _slot_index(routes: Sequence[BaseRoute], anchor: BaseRoute | None) -> int:
    if anchor is None:
        return 0
    return next((i + 1 for i, route in enumerate(routes) if route is anchor), len(routes))


def _eager_route_wins(app: "FastAPI", feat: LazyFeature, scope: Scope) -> bool:
    """Routes ahead of a feature's reserved slot beat its routes in Starlette's scan,
    so a request one of them fully matches never needs the feature loaded."""
    slots: Final = _lazy_slots(app)
    if feat.module_path not in slots:
        return False
    ahead: Final = app.router.routes[: _slot_index(app.router.routes, slots[feat.module_path])]
    return any(route.matches(scope)[0] is Match.FULL for route in ahead)


def _in_registry_order(
    routes: Sequence[BaseRoute],
    lazy_routes: Mapping[str, tuple[BaseRoute, ...]],
    features: tuple[LazyFeature, ...],
    slots: Mapping[str, BaseRoute | None],
) -> tuple[BaseRoute, ...]:
    """Lazy routers land in registry order, not first-request order, so overlapping
    paths (/openai/{endpoint:path} vs /openai/v1/realtime/calls) resolve the same
    way no matter which feature a deployment happens to hit first. Features with a
    reserved slot go back where they were eagerly included; the rest follow every
    eager route."""
    rank: Final = MappingProxyType({f.module_path: i for i, f in enumerate(features)})
    modules: Final = tuple(sorted(lazy_routes, key=lambda m: rank.get(m, len(rank))))
    lazy_ids: Final = frozenset(id(route) for module_path in modules for route in lazy_routes[module_path])
    eager: Final = tuple(route for route in routes if id(route) not in lazy_ids)

    def slot_of(module_path: str) -> int:
        return _slot_index(eager, slots[module_path]) if module_path in slots else len(eager)

    return tuple(
        route
        for index in range(len(eager) + 1)
        for route in (
            *(r for module_path in modules if slot_of(module_path) == index for r in lazy_routes[module_path]),
            *eager[index : index + 1],
        )
    )


def _route_table(
    app: "FastAPI",
    routes: Sequence[BaseRoute],
    lazy_routes: Mapping[str, tuple[BaseRoute, ...]],
    features: tuple[LazyFeature, ...],
) -> list[BaseRoute]:  # mutable-ok: assigned to Router.routes, a list
    ordered: Final = _in_registry_order(routes, lazy_routes, features, _lazy_slots(app))
    if builtin_pass_through_routes_first():
        return hot_routes_first(ordered)
    return hot_routes_first(
        configured_pass_through_routes_first(ordered, tuple(chain.from_iterable(lazy_routes.values())))
    )


async def _force_load(app: "FastAPI", feat: LazyFeature, features: tuple[LazyFeature, ...] = LAZY_FEATURES) -> bool:
    """Import + register a lazy feature exactly once per (app, module).
    Shared by the middleware and the /lazy/warm endpoint."""
    async with _lazy_lock(app, feat.module_path):
        if feat.module_path in _lazy_loaded(app):
            return False
        # Import on a thread (heavy modules take 1-3 s). register_fn
        # mutates app.router.routes, so it stays on the loop thread.
        imported: Final = asyncio.get_running_loop().run_in_executor(None, importlib.import_module, feat.module_path)
        await asyncio.wait((imported,))
        return _install(app, feat, imported.result, features)


def _install(
    app: "FastAPI", feat: LazyFeature, import_module: Callable[[], object], features: tuple[LazyFeature, ...]
) -> bool:
    try:
        _register_feature(app, feat, import_module(), features)
        return True
    except Exception as exc:
        _mark_failed(app, feat, exc)
        return False


def _lazy_loaded(app: "FastAPI") -> set[str]:
    if not hasattr(app.state, "lazy_loaded"):
        app.state.lazy_loaded = set[str]()
        app.state.lazy_locks = dict[str, asyncio.Lock]()
    loaded: Final[set[str]] = app.state.lazy_loaded
    return loaded


def _lazy_lock(app: "FastAPI", module_path: str) -> asyncio.Lock:
    if not hasattr(app.state, "lazy_locks"):
        app.state.lazy_locks = dict[str, asyncio.Lock]()
    locks: Final[dict[str, asyncio.Lock]] = app.state.lazy_locks
    return locks.setdefault(module_path, asyncio.Lock())


def register_feature_routes(app: "FastAPI", feat: LazyFeature, module: object) -> tuple[BaseRoute, ...]:
    routes_before: Final = frozenset(id(route) for route in app.router.routes)
    feat.register_fn(app, module)
    serves: Final = lazy_path_filter(app)
    app.router.routes[:] = [  # rebind-ok: the app owns its route table
        route
        for route in app.router.routes
        if id(route) in routes_before or serves(feat, str(getattr(route, "path", "")))
    ]
    added: Final = tuple(route for route in app.router.routes if id(route) not in routes_before)
    if feat.route_category is not None:
        mark_routes(added, feat.route_category)
    return added


def _register_feature(app: "FastAPI", feat: LazyFeature, module: object, features: tuple[LazyFeature, ...]) -> None:
    lazy_routes: Final[Mapping[str, tuple[BaseRoute, ...]]] = MappingProxyType(
        {**_lazy_routes(app), feat.module_path: register_feature_routes(app, feat, module)}
    )
    app.state.lazy_routes = lazy_routes  # rebind-ok: the app owns the record of which routes each feature added
    app.router.routes[:] = _route_table(  # rebind-ok: the app owns its route table
        app, app.router.routes, lazy_routes, features
    )
    _lazy_loaded(app).add(feat.module_path)
    app.openapi_schema = None
    verbose_proxy_logger.info(
        "Lazy-loaded optional feature %r (module: %s)",
        feat.name,
        feat.module_path,
    )


def _mark_failed(app: "FastAPI", feat: LazyFeature, exc: Exception) -> None:
    # Mark loaded anyway so we don't retry on every request.
    _lazy_loaded(app).add(feat.module_path)
    verbose_proxy_logger.warning(
        "Failed to lazy-load optional feature %r (module: %s): %s. "
        "This feature's endpoints will return 404 until restart.",
        feat.name,
        feat.module_path,
        exc,
    )


def lazy_routes_disabled() -> bool:
    return os.getenv("LITELLM_DISABLE_LAZY_ROUTES", "").lower() in ("1", "true", "yes", "on")


def register_all_features(app: "FastAPI", features: tuple[LazyFeature, ...] = LAZY_FEATURES) -> None:
    """Register every feature router now, in registry order, so app.routes is
    complete before the app serves its first request."""
    for feat in features:
        _install(app, feat, partial(importlib.import_module, feat.module_path), features)


def attach_lazy_features(app: "FastAPI", features: tuple[LazyFeature, ...] = LAZY_FEATURES) -> None:
    app.state.lazy_features = features  # rebind-ok: the app owns its configured lazy router registry
    if lazy_routes_disabled():
        app.router.lifespan_context = _register_all_on_startup(app.router.lifespan_context, features)
        return
    include_router(app, _make_warmup_router(app, features), RouteCategory.DATAPLANE_LOCAL)
    app.add_middleware(LazyFeatureMiddleware, fastapi_app=app, features=features)


class _LazyFeaturesState(Protocol):
    @property
    def lazy_features(self) -> tuple[LazyFeature, ...]: ...


def _attached_features(app: "FastAPI") -> tuple[LazyFeature, ...]:
    state: Final = app.state
    return state.lazy_features if has_attributes(state, _LazyFeaturesState, "lazy_features") else ()


async def load_lazy_features(app: "FastAPI", names: frozenset[str]) -> None:
    features: Final = _attached_features(app)
    for feat in features:
        if feat.name in names and feat.module_path not in _lazy_loaded(app):
            await _force_load(app, feat, features)


def _register_all_on_startup(inner: "Lifespan[FastAPI]", features: tuple[LazyFeature, ...]) -> "Lifespan[FastAPI]":
    """Registering at startup, once every route the app defines exists, lands the features
    where lazy mode splices them: after every eager route (so /mcp/proxy, defined after
    attach_lazy_features(), still beats the /mcp mount) and before LITELLM_WORKER_STARTUP_HOOKS
    or an outer lifespan can filter the table. The inner lifespan then adds routes of its own
    (config pass-through endpoints), so the table is put back in lazy mode's order once it is up."""

    @asynccontextmanager
    async def lifespan(app: "FastAPI") -> AsyncGenerator[Mapping[str, object]]:
        register_all_features(app, features)
        async with inner(app) as state:
            _restore_registry_order(app, features)
            yield state if state is not None else {}

    return lifespan


def _restore_registry_order(app: "FastAPI", features: tuple[LazyFeature, ...]) -> None:
    present: Final = frozenset(id(route) for route in app.router.routes)
    still_routed: Final = MappingProxyType(
        {module_path: tuple(r for r in routes if id(r) in present) for module_path, routes in _lazy_routes(app).items()}
    )
    app.router.routes[:] = _route_table(  # rebind-ok: the app owns its route table
        app, app.router.routes, still_routed, features
    )
    app.openapi_schema = None


def _make_warmup_router(app: "FastAPI", features: tuple[LazyFeature, ...] = LAZY_FEATURES) -> "APIRouter":
    """POST /lazy/warm/{name}: load a feature and return its partial openapi
    so the Swagger plugin can merge in-place without a full /openapi.json refetch.
    Requires auth — anyone who can hit the proxy can already trigger the same
    imports by sending a real request to a feature's prefix, but gating this
    debug endpoint avoids unauthenticated callers forcing the import chain."""
    from fastapi import APIRouter, Depends, HTTPException
    from fastapi.openapi.utils import get_openapi

    from litellm.litellm_core_utils.core_helpers import as_str_mapping
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    router: Final = APIRouter()

    @router.post(
        "/lazy/warm/{name}",
        include_in_schema=False,
        dependencies=[Depends(user_api_key_auth)],
    )
    async def warm(name: str):
        feat: Final = next((f for f in features if f.name == name), None)
        if feat is None:
            raise HTTPException(404, f"unknown lazy feature: {name}")
        if feat.persistent_swagger_stub:
            return {"stub_path": None, "paths": {}, "components": {"schemas": {}}}

        await _force_load(app, feat, features)

        feat_routes: Final = [r for r in app.routes if feat.matches(getattr(r, "path", ""))]
        full: Final[Mapping[str, object]] = MappingProxyType(
            get_openapi(title=app.title, version=app.version, routes=feat_routes)
        )
        paths: Final = as_str_mapping(full.get("paths", {})) or {}
        components: Final = as_str_mapping(full.get("components", {})) or {}
        # Force all operations under one tag so they group under a single Swagger
        # section — many lazy modules tag routes inconsistently.
        for path_ops in paths.values():
            for op in (as_str_mapping(path_ops) or {}).values():
                operation = as_str_mapping(op)
                if isinstance(operation, dict):
                    operation["tags"] = [feat.name]
        return {
            "stub_path": feat.path_prefixes[0],
            "paths": full.get("paths", {}),
            "components": {"schemas": components.get("schemas", {})},
        }

    return router


def lazy_owned_routes(app: "FastAPI") -> frozenset[int]:
    """ids of the routes lazy features have registered on this app. A route added later at
    one of their paths (a config pass-through at /v1/decisions) goes ahead of them, the
    precedence lazy mode gives it when the feature has not loaded by the time the config is read."""
    return frozenset(id(route) for route in chain.from_iterable(_lazy_routes(app).values()))


def loaded_lazy_modules(app: "FastAPI") -> frozenset[str]:
    """The set of lazy feature modules whose routers are actually registered
    on this app (tracked by _install), empty until a feature loads or eager startup runs.
    sys.modules is the wrong signal: boot code imports several feature modules
    (mcp_management, cloudzero, vantage, config_overrides) without mounting
    their routers, and their stubs must still be injected."""
    loaded: Final = getattr(app.state, "lazy_loaded", None)
    if not isinstance(loaded, set):
        return frozenset()
    return frozenset(m for m in loaded if isinstance(m, str))


class _SnapshotLookup(Protocol):
    def get(self, key: str, default: object = None, /) -> object: ...


class _SnapshotEntries(Protocol):
    def items(self) -> Iterable[tuple[object, object]]: ...


def _snapshot_child(node: object, key: str, default: object) -> object:
    return require_attributes(node, _SnapshotLookup, "get").get(key, default)


def _snapshot_entries(node: object) -> Iterable[tuple[object, object]]:
    return require_attributes(node, _SnapshotEntries, "items").items()


def inject_lazy_stubs(
    schema: dict,
    loaded_modules: AbstractSet[str],
    features: tuple[LazyFeature, ...] = LAZY_FEATURES,
    serves: LazyPathFilter = _serves_every_path,
) -> dict:
    """Inject openapi entries for features not in loaded_modules. Uses the
    snapshot file when available (full route info), otherwise falls back to a
    single placeholder per feature. Any failure logs and returns the schema
    unchanged so /openapi.json never 500s on a cosmetic injection bug."""
    try:
        from litellm.proxy._lazy_openapi_snapshot import load_snapshot

        snapshot: Final = load_snapshot()
        paths: Final = schema.setdefault("paths", {})
        schemas: Final = schema.setdefault("components", {}).setdefault("schemas", {})

        for feat in features:
            if feat.module_path in loaded_modules and not feat.persistent_swagger_stub:
                continue

            fragment = require_attributes(snapshot, _SnapshotLookup, "get").get(feat.name) if snapshot else None
            if fragment:
                for p, ops in _snapshot_entries(_snapshot_child(fragment, "paths", {})):
                    if serves(feat, str(p)):
                        paths.setdefault(p, ops)
                for name, sch in _snapshot_entries(
                    _snapshot_child(_snapshot_child(fragment, "components", {}), "schemas", {})
                ):
                    schemas.setdefault(name, sch)
                continue

            prefix = feat.path_prefixes[0]
            if prefix in paths or not serves(feat, prefix):
                continue
            paths[prefix] = {
                "get": {
                    "tags": [feat.name],
                    "summary": feat.name,
                    "responses": {"200": {"description": "OK"}},
                }
            }
    except Exception as exc:
        verbose_proxy_logger.warning("inject_lazy_stubs failed: %s", exc)
    return schema


def lazy_tag_to_prefix() -> dict[str, str]:
    """feature.name -> first prefix, used by the Swagger warmup JS plugin.
    Returns empty when the snapshot is loaded — the plugin is unnecessary
    because /openapi.json already has full route info."""
    from litellm.proxy._lazy_openapi_snapshot import load_snapshot

    if lazy_routes_disabled() or load_snapshot():
        return {}
    return {feat.name: feat.path_prefixes[0] for feat in LAZY_FEATURES if not feat.persistent_swagger_stub}
