import asyncio
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from time import monotonic
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException, Request
from starlette.types import Message

import litellm
from litellm._internal_context import provider_attempt_guard
from litellm.litellm_core_utils.access_windows import is_window_active
from litellm.proxy._types import ModelAccessDeniedProxyException, ProxyException
from litellm.proxy.auth.auth_checks import DelegatedModelPermissions
from litellm.proxy.auth.connected_app_admission import (
    ConnectedAdmissionError,
    ConnectedDecision,
    ConnectedRoute,
    admit_connected_request,
    connected_admission_error,
    connected_resource_decision,
    connected_route,
)
from litellm.proxy.auth.connected_app_model_request import (
    InvalidConnectedModelRequest,
    validate_connected_model_request,
)
from litellm.proxy.auth.connected_app_oauth import connected_execution_enabled
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.common_utils.http_parsing_utils import read_request_body, safe_set_request_parsed_body
from litellm.proxy.common_utils.model_listing_utils import CallerAliases, dispatched_model
from litellm.proxy.db.connected_apps import ConnectedAppPolicyUnavailable
from litellm.proxy.route_llm_request import route_request
from litellm.router_strategy.auto_router.auto_router_model_naming import classify_strategy_router_model
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.router import Deployment

if TYPE_CHECKING:
    from litellm.proxy.route_llm_request import RouteType


class ConnectedModelDenied(ValueError):
    pass


_RELOAD_TASKS: Final = set[asyncio.Task[object]]()


def require_connected_router(decision: ConnectedDecision, router: litellm.Router | None) -> litellm.Router:
    from litellm.proxy import proxy_server as proxy

    decision.require_unexpired(monotonic())
    if (
        router is not None
        and router is proxy.llm_router
        and (proxy.proxy_config.loaded_connected_generation(router) == decision.registry_generation)
    ):
        return router
    if not _RELOAD_TASKS and proxy.prisma_client is not None:
        task: Final = asyncio.create_task(
            proxy.proxy_config.add_deployment(proxy.prisma_client, proxy.proxy_logging_obj)
        )
        _RELOAD_TASKS.add(task)
        task.add_done_callback(_RELOAD_TASKS.discard)
    raise ConnectedAppPolicyUnavailable("Connected model registry is stale")


def connected_deployment_allowed(team_id: str | None, deployment: Deployment, *, listing: bool = False) -> bool:
    info: Final = deployment.model_info
    now: Final = datetime.now(timezone.utc)
    active_windows: Final = tuple(window for window in info.access_windows or () if is_window_active(window, now))
    if deployment.blocked or info.blocked:
        return False
    if listing and info.discoverable is False:
        return False
    if info.team_id is not None and info.team_id != team_id:
        return False
    if active_windows and not any(team_id in window.team_ids for window in active_windows):
        return False
    return classify_strategy_router_model(deployment.litellm_params.model) is None


def connected_route_candidates(
    router: litellm.Router, team_id: str | None, model: str, *, listing: bool = False
) -> frozenset[str]:
    require_connected_model_name(model)
    registry: Final = router.registry()
    ids: Final = registry.names(model, kind="route_candidates", team_id=team_id)
    if not ids or any(
        (deployment := registry.deployment(deployment_id)) is None
        or not connected_deployment_allowed(team_id, deployment, listing=listing)
        for deployment_id in ids
    ):
        raise ConnectedModelDenied
    return ids


def require_connected_model_name(model: str) -> None:
    if not model or any(marker in model for marker in ("\n", "\r", ",", "://", "*")):
        raise ConnectedModelDenied


def connected_model_processing_request(request: Request) -> Request:
    headers: Final = [
        (name, value) for name, value in request.headers.raw if name.lower() in (b"content-type", b"accept")
    ]
    scope: Final = {**request.scope, "headers": headers}
    header_cache: Final = dict(Request(scope).headers)
    request.state._cached_headers = header_cache  # rebind-ok: the shared state must not retain unfiltered headers
    body: Final = request.stream()

    async def receive() -> Message:
        chunk: Final = await anext(body, None)
        if chunk is None:
            return await request.receive()
        return {"type": "http.request", "body": chunk, "more_body": bool(chunk)}

    return Request(scope, receive)


async def authenticate_connected_model(request: Request, custom_header: str | None) -> UserAPIKeyAuth:
    try:
        return await _authenticate_connected_model(request, custom_header)
    except InvalidConnectedModelRequest as exc:
        raise ConnectedAdmissionError("invalid_request", 400) from exc
    except (ConnectedModelDenied, ModelAccessDeniedProxyException) as exc:
        raise ConnectedAdmissionError("gateway_permission_denied", 403) from exc
    except litellm.BudgetExceededError as exc:
        raise ConnectedAdmissionError("rate_limit_exceeded", 429) from exc
    except HTTPException as exc:
        if exc.status_code in (404, 429, 503):
            code: Final = {
                404: "gateway_capability_unsupported",
                429: "rate_limit_exceeded",
                503: "gateway_policy_unavailable",
            }
            raise ConnectedAdmissionError(code[exc.status_code], exc.status_code) from exc
        raise
    except Exception as exc:
        error: Final = connected_admission_error(exc)
        if error is not None:
            raise error from exc
        raise


async def _authenticate_connected_model(request: Request, custom_header: str | None) -> UserAPIKeyAuth:
    from litellm.proxy import proxy_server as proxy
    from litellm.proxy.auth.user_api_key_auth import run_centralized_common_checks

    route: Final = connected_route(request)
    if route not in (ConnectedRoute.MODELS, ConnectedRoute.CHAT, ConnectedRoute.RESPONSES, ConnectedRoute.COMPACT):
        raise HTTPException(404)
    if not connected_execution_enabled():
        raise HTTPException(404)
    if request.query_params:
        raise InvalidConnectedModelRequest("Connected model routes do not accept query overrides")
    decision: Final = await admit_connected_request(request, route, custom_header)
    require_connected_router(decision, proxy.llm_router)
    state: Final = request.state
    auth: Final = delegated_model_auth(decision, route)
    path: Final = route.value[1]
    RouteChecks.should_call_route(route=path, valid_token=auth, request=request)
    body: Final[dict[str, object]] = {}
    if route is not ConnectedRoute.MODELS:
        try:
            body.update(validate_connected_model_request(route, await read_request_body(request)))
        except ProxyException as exc:
            raise InvalidConnectedModelRequest("Invalid connected model request body") from exc
        body.update(disable_fallbacks=True, num_retries=0)
    state.delegated_model_permissions = await run_centralized_common_checks(
        auth, connected_model_processing_request(request), body, path
    )
    if route is not ConnectedRoute.MODELS:
        safe_set_request_parsed_body(request, body)
    return auth


def bind_connected_deployment_ceiling(
    request: Request, data: Mapping[str, object], auth: UserAPIKeyAuth, router: litellm.Router | None
) -> None:
    decision: Final = connected_resource_decision(request)
    if decision is None:
        return
    if decision.database_generation is None or decision.record.get("team_id") != auth.team_id:
        raise ConnectedAppPolicyUnavailable("No authoritative Connected deployment policy")
    model: Final = data.get("model")
    if model is None:
        return
    if not isinstance(model, str):
        raise ConnectedModelDenied
    active_router: Final = require_connected_router(decision, router)
    state: Final = request.state
    state.connected_deployment_ids = connected_route_candidates(active_router, auth.team_id, model)
    state.connected_model = model


def delegated_model_auth(decision: ConnectedDecision, route: ConnectedRoute) -> UserAPIKeyAuth:
    auth: Final = UserAPIKeyAuth(
        user_id=str(decision.record["user_id"]),
        team_id=str(team_id) if (team_id := decision.record["team_id"]) is not None else None,
        org_id=org_id if isinstance(org_id := decision.record.get("organization_id"), str) else None,
        request_route=route.value[1],
    )
    auth.is_delegated = True
    auth.requires_fresh_policy = True
    return auth


async def connected_models_list(
    request: Request, router: litellm.Router | None, auth: UserAPIKeyAuth
) -> Mapping[str, object]:
    from litellm.proxy import proxy_server as proxy

    active_router: Final = await verify_connected_model_dispatch(request, router)
    permissions: Final = getattr(request.state, "delegated_model_permissions", None)
    if not isinstance(permissions, DelegatedModelPermissions):
        raise ConnectedAdmissionError("gateway_policy_unavailable", 503)
    aliases: Final = await proxy.request_caller_aliases(auth)
    registry_aliases: Final = active_router.registry().aliases()
    public_aliases: Final = tuple(
        name for name, alias in registry_aliases.items() if not isinstance(alias, Mapping) or not alias.get("hidden")
    )
    listing: Final = await proxy._key_model_listing(  # pyright: ignore[reportPrivateUsage]  # shared model listing owner
        auth, aliases, frozenset(), offered_model_names=public_aliases, delegated_permissions=permissions
    )
    await verify_connected_model_dispatch(request, active_router)
    return {"object": "list", "data": listing.rows}


async def filter_connected_model_entries(
    entries: Sequence[tuple[str, str]],
    aliases: CallerAliases,
    auth: UserAPIKeyAuth,
    permissions: DelegatedModelPermissions,
    router: litellm.Router | None,
) -> tuple[tuple[str, str], ...]:
    if router is None:
        raise ConnectedAdmissionError("gateway_policy_unavailable", 503)
    accepted: Final = list[tuple[str, str]]()
    for name, _ in entries:
        model = dispatched_model(name, aliases)
        try:
            connected_route_candidates(router, auth.team_id, model, listing=True)
            await permissions.check(model, router)
        except (ConnectedModelDenied, ModelAccessDeniedProxyException):
            continue
        accepted.append((name, model))
    return tuple(accepted)


async def verify_connected_model_dispatch(request: Request, router: litellm.Router | None) -> litellm.Router:
    decision: Final[ConnectedDecision] = request.state.connected_app_decision
    try:
        await decision.verify_current()
        return require_connected_router(decision, router)
    except Exception as exc:
        error: Final = connected_admission_error(exc)
        if error is not None:
            raise error from exc
        raise


async def dispatch_connected_model(
    request: Request,
    data: Mapping[str, object],
    route_type: "RouteType",
    router: litellm.Router | None,
    auth: UserAPIKeyAuth,
) -> object:
    if not auth.is_delegated:
        raise ConnectedAdmissionError("gateway_permission_denied", 403)
    active_router: Final = await verify_connected_model_dispatch(request, router)
    model: Final[str] = request.state.connected_model
    deployment_ids: Final[frozenset[str]] = request.state.connected_deployment_ids
    if data.get("model") != model or any(key in data for key in ("api_key", "api_base", "custom_llm_provider")):
        raise ConnectedAdmissionError("gateway_permission_denied", 403)

    async def guard(deployment_id: object) -> None:
        await verify_connected_model_dispatch(request, active_router)
        if not isinstance(deployment_id, str) or deployment_id not in deployment_ids:
            raise ConnectedAdmissionError("gateway_permission_denied", 403)
        deployment: Final = active_router.registry().deployment(deployment_id)
        if deployment is None or not connected_deployment_allowed(auth.team_id, deployment):
            raise ConnectedAdmissionError("gateway_permission_denied", 403)

    token: Final = provider_attempt_guard.set(guard)
    try:
        call: Final = await route_request(
            data={**data, "disable_fallbacks": True, "num_retries": 0, "caching": False},
            route_type=route_type,
            llm_router=active_router,
            user_model=None,
            connected_router_only=True,
        )
        return await call
    finally:
        provider_attempt_guard.reset(token)
