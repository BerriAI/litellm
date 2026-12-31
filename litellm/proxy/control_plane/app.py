"""App factory for the LiteLLM global control plane. Enterprise only: refuses to build without a valid license."""

import asyncio
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from types import TracebackType
from typing import Final, Protocol

from fastapi import FastAPI, Request
from fastapi.routing import APIRoute
from starlette._utils import get_route_path
from starlette.routing import BaseRoute, Match, Mount
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from litellm._version import version
from litellm.proxy.common_utils.admin_ui_utils import is_admin_ui_disabled
from litellm.proxy.control_plane.audit.dependencies import get_audit_log
from litellm.proxy.control_plane.audit.router import router as audit_router
from litellm.proxy.control_plane.auth.dependencies import get_telemetry, get_token_verifier
from litellm.proxy.control_plane.auth.router import get_login_service
from litellm.proxy.control_plane.auth.router import router as auth_router
from litellm.proxy.control_plane.common.exceptions import (
    bad_request,
    error_body,
    error_response,
    install_exception_handlers,
    not_found,
)
from litellm.proxy.control_plane.container import Container
from litellm.proxy.control_plane.dataplanes.dependencies import (
    get_control_plane_settings,
    get_dataplane_client,
    get_fanout,
    get_registry,
)
from litellm.proxy.control_plane.dataplanes.router import router as dataplanes_router
from litellm.proxy.control_plane.fleet.reconcile import run_reconciliation
from litellm.proxy.control_plane.fleet.registry import Fleet
from litellm.proxy.control_plane.fleet.router import get_fleet
from litellm.proxy.control_plane.fleet.router import router as fleet_router
from litellm.proxy.control_plane.health.router import router as health_router
from litellm.proxy.control_plane.proxy.router import router as proxy_router
from litellm.proxy.control_plane.roles.router import router as roles_router
from litellm.proxy.control_plane.store.dependencies import get_runtime_config
from litellm.proxy.control_plane.store.postgres import PostgresStore
from litellm.proxy.control_plane.usage.router import router as usage_router
from litellm.proxy.middleware.malformed_host_header_middleware import (
    INVALID_HOST_MESSAGE,
    MalformedHostHeaderMiddleware,
)
from litellm.proxy.middleware.request_size_limit_middleware import RequestSizeLimitMiddleware
from litellm.proxy.scalar_reference import SCALAR_ASSET_PATH, mount_api_references
from litellm.proxy.ui_static import get_ui_root_path, mount_control_plane_ui
from litellm.proxy.utils import get_server_root_path
from litellm.types.proxy.discovery_endpoints.ui_discovery_endpoints import (
    LITELLM_UI_CONFIG_PATH,
    UI_CONFIG_PATH,
    ControlPlaneUiDiscovery,
)

TITLE: Final = "LiteLLM Control Plane"
_UI_PATHS: Final = ("/ui", "/_next", "/litellm-asset-prefix/_next")
_UI_CONFIG_PATHS: Final = (UI_CONFIG_PATH, LITELLM_UI_CONFIG_PATH)
_REFERENCE_ASSET_PATHS: Final = (SCALAR_ASSET_PATH, "/swagger")
_NOT_FOUND: Final = error_response(not_found("Not Found"))
MAX_REQUEST_SIZE_MB: Final = 1
REQUEST_TOO_LARGE: Final = error_response(
    error_body("request-too-large", "Payload Too Large", 413, "Request size is too large. Max size is 1 MB.")
)


class License(Protocol):
    def is_premium(self) -> bool: ...


class LicenseRequired(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            "The LiteLLM control plane is an enterprise feature. Set LITELLM_LICENSE to a valid license key."
        )


class ControlPlaneRequestSizeLimitMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self._middleware = RequestSizeLimitMiddleware(
            app,
            get_max_request_size_mb=lambda: MAX_REQUEST_SIZE_MB,
            is_request_size_limit_enabled=lambda: True,
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        replacing_413: Final = ContextVar("control_plane_request_too_large", default=False)

        async def send_problem(message: Message) -> None:
            if message["type"] == "http.response.start" and message["status"] == 413:
                replacing_413.set(True)
                await send(
                    {
                        "type": "http.response.start",
                        "status": REQUEST_TOO_LARGE.status_code,
                        "headers": list(REQUEST_TOO_LARGE.raw_headers),
                    }
                )
                return
            if replacing_413.get() and message["type"] == "http.response.body":
                if not message.get("more_body", False):
                    await send({"type": "http.response.body", "body": REQUEST_TOO_LARGE.body, "more_body": False})
                return
            await send(message)

        await self._middleware(scope, receive, send_problem)


@dataclass(slots=True)
class _Lifespan:
    container: Container
    fleet: Fleet
    reconciliation: asyncio.Task[None] | None = None

    def __call__(self, app: FastAPI) -> "_Lifespan":
        return self

    async def __aenter__(self) -> None:
        await self.container.runtime_config.start()
        self.container.audit_log.pipeline.start()
        runtime: Final = self.container.runtime_config
        if isinstance(runtime.store, PostgresStore) and runtime.stream is not None:
            self.reconciliation = asyncio.create_task(
                run_reconciliation(runtime, *self.fleet.sweeps),
                name="control-plane-fleet",
            )

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        try:
            try:
                if self.reconciliation is not None:
                    self.reconciliation.cancel()
                    with suppress(asyncio.CancelledError):
                        await self.reconciliation
            finally:
                await self.container.runtime_config.close()
        finally:
            try:
                await self.container.audit_log.pipeline.close()
            finally:
                self.container.telemetry.shutdown()


class _UiDiscoveryRoute(APIRoute):
    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        if scope.get("method") != "GET":
            return Match.NONE, {}
        return super().matches(scope)


def _mount_ui_config(app: FastAPI, api_prefix: str) -> None:
    async def get_ui_config(request: Request) -> ControlPlaneUiDiscovery:
        return ControlPlaneUiDiscovery(
            server_root_path=get_ui_root_path(request.scope),
            proxy_base_url=None,
            auto_redirect_to_sso=False,
            admin_ui_disabled=is_admin_ui_disabled(),
            sso_configured=False,
            hide_default_credentials_hint=True,
            control_plane_api_prefix=api_prefix,
            litellm_version=None if version == "unknown" else version,
        )

    for path in _UI_CONFIG_PATHS:
        app.router.add_api_route(path, get_ui_config, methods=["GET"], route_class_override=_UiDiscoveryRoute)


def _is_ui_path(path: str) -> bool:
    return path in _UI_CONFIG_PATHS or any(path == prefix or path.startswith(f"{prefix}/") for prefix in _UI_PATHS)


@dataclass(frozen=True, slots=True)
class _ExistingRoutes:
    routes: tuple[BaseRoute, ...]
    redirect_slashes: bool

    def matches(self, scope: Scope, *, skip_reference_mount: str = "") -> bool:
        path: Final = get_route_path(scope)
        routes: Final = (
            tuple(
                route for route in self.routes if not (isinstance(route, Mount) and route.path == skip_reference_mount)
            )
            if skip_reference_mount
            else self.routes
        )
        if any(route.matches(scope)[0] is not Match.NONE for route in routes):
            return True
        if not self.redirect_slashes or path == "/":
            return False
        full_path: Final[object] = scope.get("path")
        if not isinstance(full_path, str):
            return False
        alternate: Final = {**scope, "path": full_path.rstrip("/") if path.endswith("/") else f"{full_path}/"}
        return any(route.matches(alternate)[0] is not Match.NONE for route in routes)


class _ControlPlaneUiMiddleware:
    def __init__(self, app: ASGIApp, server_root_path: str, api_prefix: str, existing_routes: _ExistingRoutes) -> None:
        self.app = app
        self.server_root_path: Final = server_root_path.rstrip("/")
        self.reference_mount: Final = next(
            (
                prefix
                for prefix in _REFERENCE_ASSET_PATHS
                if self.server_root_path == prefix or self.server_root_path.startswith(f"{prefix}/")
            ),
            "",
        )
        self.api_prefix: Final = api_prefix
        self.existing_routes: Final = existing_routes

    def _is_mounted_route(self, path: str) -> bool:
        return (
            _is_ui_path(path)
            or path.rstrip("/") in {self.api_prefix, "/healthz", "/readyz", "/docs/oauth2-redirect"}
            or path.startswith((f"{self.api_prefix}/", f"{SCALAR_ASSET_PATH}/", "/swagger/"))
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path: Final = get_route_path(scope)
        relative: Final = path.removeprefix(self.server_root_path)
        method: Final = scope.get("method")
        candidate: Final = relative if self.server_root_path and path.startswith(f"{self.server_root_path}/") else path
        ui_path: Final = candidate.rstrip("/")
        discovery_head: Final = method == "HEAD" and ui_path in _UI_CONFIG_PATHS
        serves_ui: Final = method in {"GET", "HEAD"} and not discovery_head
        root: Final = get_ui_root_path(scope)
        mounted: Final = {**scope, "root_path": f"{root}{self.server_root_path}"}
        if not serves_ui and _is_ui_path(ui_path):
            rebase_api: Final = (
                self.server_root_path
                and candidate == relative
                and (ui_path == self.api_prefix or ui_path.startswith(f"{self.api_prefix}/"))
                and not self.existing_routes.matches(scope)
                and self.existing_routes.matches(mounted)
            )
            target: Final = mounted if rebase_api else scope
            if discovery_head and not self.existing_routes.matches(target):
                await _NOT_FOUND(scope, receive, send)
                return
            await self.app(target, receive, send)
            return
        skip_reference_mount: Final = self.reference_mount if _is_ui_path(relative) else ""
        if self.existing_routes.matches(scope, skip_reference_mount=skip_reference_mount):
            await self.app(scope, receive, send)
            return
        if path.endswith("/") and any(candidate.rstrip("/") in _UI_CONFIG_PATHS for candidate in (path, relative)):
            await _NOT_FOUND(scope, receive, send)
            return
        if self.server_root_path and path.startswith(f"{self.server_root_path}/") and self._is_mounted_route(relative):
            await self.app(mounted, receive, send)
            return
        if self.server_root_path and _is_ui_path(path) and not get_ui_root_path(scope):
            await self.app(
                {**scope, "root_path": self.server_root_path, "path": f"{self.server_root_path}{path}"},
                receive,
                send,
            )
            return
        await self.app(scope, receive, send)


def _invalid_host_response(_scope: Scope) -> ASGIApp:
    return error_response(bad_request(INVALID_HOST_MESSAGE))


def create_app(container: Container, license_check: License) -> FastAPI:
    if not license_check.is_premium():
        raise LicenseRequired()

    api_prefix: Final = container.settings.api_prefix
    server_root_path: Final = get_server_root_path()
    docs_url: Final = f"{api_prefix}/docs"
    swagger_url: Final = f"{api_prefix}/swagger"
    fleet: Final = Fleet.build(
        container.runtime_config, container.dataplane_client, container.fanout, container.audit_log
    )
    app: Final = FastAPI(
        title=TITLE,
        version="1",
        lifespan=_Lifespan(container, fleet),
        docs_url=None,
        redoc_url=None,
        openapi_url=f"{api_prefix}/openapi.json",
    )
    app.add_middleware(ControlPlaneRequestSizeLimitMiddleware)
    container.telemetry.instrument(app, documentation_paths=(docs_url, swagger_url))
    app.dependency_overrides[get_token_verifier] = lambda: container.token_verifier
    app.dependency_overrides[get_telemetry] = lambda: container.telemetry
    app.dependency_overrides[get_login_service] = lambda: container.login_service
    app.dependency_overrides[get_registry] = lambda: container.registry
    app.dependency_overrides[get_control_plane_settings] = lambda: container.settings
    app.dependency_overrides[get_dataplane_client] = lambda: container.dataplane_client
    app.dependency_overrides[get_fanout] = lambda: container.fanout
    app.dependency_overrides[get_audit_log] = lambda: container.audit_log
    app.dependency_overrides[get_runtime_config] = lambda: container.runtime_config
    app.dependency_overrides[get_fleet] = lambda: fleet
    install_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(auth_router, prefix=container.settings.api_prefix)
    app.include_router(dataplanes_router, prefix=container.settings.api_prefix)
    app.include_router(usage_router, prefix=container.settings.api_prefix)
    app.include_router(fleet_router, prefix=container.settings.api_prefix)
    app.include_router(proxy_router, prefix=container.settings.api_prefix)
    app.include_router(audit_router, prefix=container.settings.api_prefix)
    app.include_router(roles_router, prefix=container.settings.api_prefix)
    mount_api_references(app, docs_url, swagger_url)
    existing_routes: Final = _ExistingRoutes(tuple(app.routes), app.router.redirect_slashes)
    if mount_control_plane_ui(app, existing_routes.matches, disabled=is_admin_ui_disabled(), api_prefix=api_prefix):
        _mount_ui_config(app, api_prefix)
        app.add_middleware(
            _ControlPlaneUiMiddleware,
            server_root_path=server_root_path,
            api_prefix=api_prefix,
            existing_routes=existing_routes,
        )
    app.add_middleware(MalformedHostHeaderMiddleware, invalid_host_response=_invalid_host_response)
    return app
