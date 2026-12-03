import asyncio
from collections.abc import Mapping
from datetime import datetime, timezone
from time import monotonic
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException, Request

import litellm
from litellm._internal_context import provider_attempt_guard
from litellm.litellm_core_utils.access_windows import is_window_active
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.proxy._types import Litellm_EntityType, ProxyException
from litellm.proxy.auth.auth_checks import check_model_access_helper
from litellm.proxy.auth.connected_app_admission import (
    ConnectedAdmissionError,
    ConnectedDecision,
    ConnectedRoute,
    admit_connected_request,
    connected_admission_error,
    connected_route,
)
from litellm.proxy.auth.connected_app_model_request import (
    InvalidConnectedModelRequest,
    validate_connected_model_request,
)
from litellm.proxy.auth.connected_app_oauth import connected_execution_enabled
from litellm.proxy.common_utils.http_parsing_utils import read_request_body, safe_set_request_parsed_body
from litellm.proxy.db.connected_apps import ConnectedAppPolicyUnavailable
from litellm.proxy.hooks.model_max_budget_limiter import team_member_budget_entity_id
from litellm.proxy.route_llm_request import route_request
from litellm.router_strategy.auto_router.auto_router_model_naming import classify_strategy_router_model
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.model_listing import ModelInfoResponse
from litellm.types.router import Deployment
from litellm.types.semantic_cache import semantic_cache_params

if TYPE_CHECKING:
    from litellm.proxy.db.connected_app_model_policy import ConnectedModelPolicy
    from litellm.proxy.hooks.model_max_budget_limiter import PROXY_VirtualKeyModelMaxBudgetLimiter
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


def model_deployment_allowed(
    policy: "ConnectedModelPolicy", router: litellm.Router, model: str, deployment: Deployment, *, listing: bool = False
) -> bool:
    info: Final = deployment.model_info
    now: Final = datetime.now(timezone.utc)
    active_windows: Final = tuple(window for window in info.access_windows or () if is_window_active(window, now))
    if deployment.blocked or info.blocked:
        return False
    if listing and info.discoverable is False:
        return False
    if info.team_id is not None and info.team_id != policy.team_id:
        return False
    if active_windows and not any(policy.team_id in window.team_ids for window in active_windows):
        return False
    if classify_strategy_router_model(deployment.litellm_params.model) is not None:
        return False
    names: Final = {model, deployment.model_name, info.team_public_model_name or deployment.model_name}
    restrictions: Final = (
        policy.user.models
        if policy.team_id is None
        else tuple(m for m in policy.user.models if m != "no-default-models"),
        (*policy.team.models, *policy.access_group_models) if policy.team is not None else (),
        policy.member.models if policy.member is not None else (),
        policy.organization.models if policy.organization is not None else (),
        *policy.object_permission_models,
    )
    return all(
        "no-default-models" not in models
        and any(check_model_access_helper(name, router, list(models), team_id=policy.team_id) for name in names)
        for models in restrictions
    )


def resolve_connected_model(
    policy: "ConnectedModelPolicy", router: litellm.Router, requested: str, *, listing: bool = False
) -> tuple[str, frozenset[str]]:
    if not requested or any(marker in requested for marker in ("\n", "\r", ",", "://", "*")):
        raise ConnectedModelDenied
    registry: Final = router.registry()
    alias: Final = policy.aliases.get(requested, requested)
    global_target: Final = litellm.model_alias_map.get(alias, alias)
    model: Final = resolve_model_group_alias(registry.aliases(), global_target) or global_target
    ids: Final = registry.names(model, kind="route_candidates", team_id=policy.team_id)
    if not ids or any(
        (deployment := registry.deployment(deployment_id)) is None
        or not model_deployment_allowed(policy, router, model, deployment, listing=listing)
        for deployment_id in ids
    ):
        raise ConnectedModelDenied
    return model, ids


def connected_model_auth(policy: "ConnectedModelPolicy", route: str) -> UserAPIKeyAuth:
    team, member, org = policy.team, policy.member, policy.organization
    team_metadata: Final = team.metadata if team else None
    if team_metadata and team_metadata.get("model_config"):
        raise ConnectedAppPolicyUnavailable("Team credential overrides are not supported for connected models")
    auth: Final = UserAPIKeyAuth(
        user_id=policy.user_id,
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id=policy.team_id,
        org_id=policy.organization_id,
        request_route=route,
        user_rpm_limit=policy.user.rpm_limit,
        user_tpm_limit=policy.user.tpm_limit,
        team_rpm_limit=team.rpm_limit if team else None,
        team_tpm_limit=team.tpm_limit if team else None,
        team_tpd_limit=team.tpd_limit if team else None,
        team_metadata={
            key: team_metadata[key]
            for key in (
                "guardrails",
                "policies",
                "zguard_policy_id",
                "cache_params",
                "tags",
                "priority",
                "model_rpm_limit",
                "model_tpm_limit",
            )
            if key in team_metadata
        }
        if team_metadata is not None
        else None,
        user_semantic_cache_params=semantic_cache_params(policy.user.metadata),
        user_model_max_budget=policy.user.model_max_budget,
        team_model_max_budget=dict(team.model_max_budget) if team and team.model_max_budget is not None else None,
        team_member_model_max_budget=member.model_max_budget if member else None,
        team_member_rpm_limit=member.rpm_limit if member else None,
        team_member_tpm_limit=member.tpm_limit if member else None,
        organization_rpm_limit=org.rpm_limit if org else None,
        organization_tpm_limit=org.tpm_limit if org else None,
    )
    auth.is_delegated = True
    return auth


async def enforce_connected_model_budgets(
    policy: "ConnectedModelPolicy", model: str, limiter: "PROXY_VirtualKeyModelMaxBudgetLimiter"
) -> None:
    team_id: Final = policy.team_id
    if policy.organization and policy.organization.model_max_budget:
        raise ConnectedAppPolicyUnavailable("Organization per-model budgets are not supported for connected models")
    scopes: Final = (
        (Litellm_EntityType.USER, policy.user_id, policy.user),
        (Litellm_EntityType.TEAM, team_id, policy.team),
        (
            Litellm_EntityType.TEAM_MEMBER,
            team_member_budget_entity_id(user_id=policy.user_id, team_id=team_id) if team_id else None,
            policy.member,
        ),
    )
    try:
        for entity_type, entity_id, limits in scopes:
            if entity_id is not None and limits and limits.model_max_budget:
                await limiter.require_primary_model_budget(
                    entity_type, entity_id, team_id, limits.model_max_budget, model
                )
    except litellm.BudgetExceededError:
        raise
    except Exception as exc:
        raise ConnectedAppPolicyUnavailable("Cannot enforce connected per-model budget") from exc


def connected_model_processing_request(request: Request) -> Request:
    headers: Final = [
        (name, value) for name, value in request.headers.raw if name.lower() in (b"content-type", b"accept")
    ]
    scope: Final = {**request.scope, "headers": headers}
    return Request(scope, request.receive)


async def authenticate_connected_model(request: Request, custom_header: str | None) -> UserAPIKeyAuth:
    try:
        return await _authenticate_connected_model(request, custom_header)
    except InvalidConnectedModelRequest as exc:
        raise ConnectedAdmissionError("invalid_request", 400) from exc
    except ConnectedModelDenied as exc:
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
    from litellm.proxy.auth.user_api_key_auth import reserve_budget_after_common_checks

    route: Final = connected_route(request)
    if route not in (ConnectedRoute.MODELS, ConnectedRoute.CHAT, ConnectedRoute.RESPONSES, ConnectedRoute.COMPACT):
        raise HTTPException(404)
    if not connected_execution_enabled():
        raise HTTPException(404)
    if request.query_params:
        raise InvalidConnectedModelRequest("Connected model routes do not accept query overrides")
    decision: Final = await admit_connected_request(request, route, custom_header)
    policy: Final = decision.model_policy
    if policy is None:
        raise ConnectedAppPolicyUnavailable("Missing connected model policy")
    router: Final = require_connected_router(decision, proxy.llm_router)
    auth: Final = connected_model_auth(policy, route.value[1])
    if route is ConnectedRoute.MODELS:
        return auth
    try:
        body: Final = dict(validate_connected_model_request(route, await read_request_body(request)))
    except ProxyException as exc:
        raise InvalidConnectedModelRequest("Invalid connected model request body") from exc
    requested: Final = body["model"]
    if not isinstance(requested, str):
        raise InvalidConnectedModelRequest("Missing connected model")
    model, ids = resolve_connected_model(policy, router, requested)
    await enforce_connected_model_budgets(policy, model, proxy.model_max_budget_limiter)
    body.update(model=model, disable_fallbacks=True, num_retries=0)
    state: Final = request.state
    state.connected_model = model
    state.connected_deployment_ids = ids
    safe_set_request_parsed_body(request, body)
    await reserve_budget_after_common_checks(
        request_data=body,
        route=route.value[1],
        llm_router=router,
        user_api_key_auth_obj=auth,
        team_object=None,
        user_object=None,
        prisma_client=proxy.prisma_client,
        user_api_key_cache=proxy.user_api_key_cache,
        proxy_logging_obj=proxy.proxy_logging_obj,
        skip_budget_checks=False,
        general_settings=proxy.general_settings_view(),
        request=request,
        connected_policy=policy,
    )
    return auth


async def connected_models_list(request: Request, router: litellm.Router | None) -> Mapping[str, object]:
    from litellm.proxy.utils import create_model_info_response

    decision: Final[ConnectedDecision] = request.state.connected_app_decision
    active_router: Final = await verify_connected_model_dispatch(request, router)
    policy: Final = decision.model_policy
    if policy is None:
        raise ConnectedAppPolicyUnavailable("Missing connected model policy")
    registry: Final = active_router.registry()
    listing: Final = list[ModelInfoResponse]()
    public_aliases: Final = {
        name for name, alias in registry.aliases().items() if not isinstance(alias, Mapping) or not alias.get("hidden")
    }
    for name in sorted(set(registry.names(team_id=policy.team_id)) | policy.aliases.keys() | public_aliases):
        try:
            resolve_connected_model(policy, active_router, name, listing=True)
        except ConnectedModelDenied:
            continue
        listing.append(create_model_info_response(name, "openai"))
    return {"object": "list", "data": listing}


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
    decision: Final[ConnectedDecision] = request.state.connected_app_decision
    if decision.model_policy is None:
        raise ConnectedAdmissionError("gateway_policy_unavailable", 503)
    policy: Final = decision.model_policy
    model: Final[str] = request.state.connected_model
    deployment_ids: Final[frozenset[str]] = request.state.connected_deployment_ids
    if data.get("model") != model or any(key in data for key in ("api_key", "api_base", "custom_llm_provider")):
        raise ConnectedAdmissionError("gateway_permission_denied", 403)

    async def guard(deployment_id: object) -> None:
        await verify_connected_model_dispatch(request, active_router)
        if not isinstance(deployment_id, str) or deployment_id not in deployment_ids:
            raise ConnectedAdmissionError("gateway_permission_denied", 403)
        deployment: Final = active_router.registry().deployment(deployment_id)
        if deployment is None or not model_deployment_allowed(policy, active_router, model, deployment):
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
