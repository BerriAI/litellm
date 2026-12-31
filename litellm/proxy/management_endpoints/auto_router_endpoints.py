"""
AUTO ROUTER MANAGEMENT ENDPOINTS

POST /auto_router/test_routing - Route one request through an unsaved complexity-router config
POST /auto_router/validate_complexity_router_config - Dry-run the complexity-router write gate without saving
"""

import asyncio
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import chain, groupby
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Protocol, TypeVar
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, field_validator

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.exceptions import BadRequestError, BudgetExceededError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.llm_judge import judge_target
from litellm.litellm_core_utils.url_utils import SSRFError, async_validate_outbound_url
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # shared factory leaves params untyped
)
from litellm.proxy._types import (
    CommonProxyErrors,
    LiteLLM_TeamTable,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import (  # noqa: F401  # legacy module exports
    _virtual_key_max_budget_check,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    can_key_call_resolved_model,
    virtual_key_max_budget_check,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.db.autorouter_session_rollup import (
    AUTOROUTER_BENCHMARKS_SQL,
    bounded_session_id,
)
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.prisma_query_span import sql_relation
from litellm.proxy.litellm_pre_call_utils import (
    LiteLLMProxyRequestSetup,
    refresh_proxy_server_request_body_snapshot,
)
from litellm.proxy.management.teams.authz import is_team_admin
from litellm.proxy.management_endpoints.common_daily_activity import daily_activity_scope
from litellm.proxy.management_helpers.auto_router_permissions import (
    authorize_member_auto_router_dependencies,
    authorize_member_auto_router_team,
    auto_router_environment_reference_error,
    raise_auto_router_environment_reference_error,
    validate_member_auto_router_config,
)
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.repositories.autorouter_session_repository import AutoRouterSessionRepository
from litellm.repositories.base_repository import SupportsModelDump
from litellm.repositories.daily_activity_sql import build_where_clause
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import VerificationTokenRepository
from litellm.router_api import RoutingContext
from litellm.router_strategy.auto_router.auto_router_model_naming import (
    StrategyRouterDependencyRole,
    classify_strategy_router_model,
    strategy_router_dependencies,
)
from litellm.router_strategy.complexity_router import ComplexityRouter
from litellm.router_strategy.complexity_router.request_models import (
    AutoRouterRoutingTestRequest,
    RequestComplexityRouterConfig,
)
from litellm.router_strategy.emissary_router.config import (
    EmissaryConnection,
    EmissaryConnectionError,
    resolve_emissary_connection,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.management_endpoints.auto_router_endpoints import (
    SHADOW_EVAL_RUBRIC_VERSION,
    SHADOW_EVAL_TURN_VALVE,
    AutoRouterAvailabilityRequest,
    AutoRouterAvailabilityResponse,
    AutoRouterBenchmarkGroup,
    AutoRouterBenchmarksResponse,
    AutoRouterBenchmarkTotals,
    AutoRouterCacheBucket,
    AutoRouterCacheStats,
    AutoRouterRoutingTestResponse,
    AutoRouterSessionResponse,
    ComplexityRouterConfigValidationRequest,
    ComplexityRouterConfigValidationResponse,
    EmissaryRouterModelsRequest,
    EmissaryRouterModelsResponse,
    ShadowEvalDirection,
    ShadowEvalGradePair,
    ShadowEvalJobResponse,
    ShadowEvalJobTargetResponse,
    ShadowEvalResult,
    ShadowEvalRubricJobResponse,
    ShadowEvalRubricResultResponse,
    ShadowEvalRubricSlice,
    ShadowEvalSlice,
    ShadowEvalTargetType,
    StartShadowEvalRequest,
    StartShadowEvalRubricRequest,
)

if TYPE_CHECKING:
    from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

    from litellm.proxy.utils import PrismaClient
    from litellm.router import Router
else:
    try:
        from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
    except ImportError:
        # fastapi is only required for proxy, not for SDK usage
        pass

router: Final = APIRouter()


class _TeamTable(Protocol):
    async def find_unique(self, *, where: Mapping[str, object]) -> SupportsModelDump | None: ...


class _VerificationTokenRow(Protocol):
    @property
    def token(self) -> str: ...

    @property
    def key_alias(self) -> str | None: ...

    @property
    def key_name(self) -> str | None: ...

    @property
    def team_id(self) -> str | None: ...


class _VerificationTokenTable(Protocol):
    async def find_unique(self, *, where: Mapping[str, object]) -> _VerificationTokenRow | None: ...

    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_VerificationTokenRow]: ...


class _TeamRow(Protocol):
    @property
    def team_id(self) -> str: ...

    @property
    def team_alias(self) -> str | None: ...


class _TeamRowsTable(Protocol):
    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_TeamRow]: ...


class _UserRow(Protocol):
    @property
    def user_id(self) -> str: ...

    @property
    def user_email(self) -> str | None: ...


class _UserRowsTable(Protocol):
    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_UserRow]: ...


class _ShadowEvalJobRow(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def group_id(self) -> str: ...

    @property
    def target_type(self) -> str: ...

    @property
    def target_id(self) -> str: ...


class _ShadowEvalJobTable(Protocol):
    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_ShadowEvalJobRow]: ...

    async def create_many(self, data: Sequence[Mapping[str, object]]) -> int: ...


class _ShadowEvalAttemptRow(Protocol):
    @property
    def error(self) -> str | None: ...


class _ShadowEvalFunnelTable(Protocol):
    async def create_many(self, data: Sequence[Mapping[str, object]], *, skip_duplicates: bool) -> int: ...


class _ShadowEvalAttemptTable(Protocol):
    async def find_first(
        self, *, where: Mapping[str, object], order: Mapping[str, str]
    ) -> _ShadowEvalAttemptRow | None: ...


def _team_table(prisma_client: "PrismaClient") -> _TeamTable:
    return TeamRepository(prisma_client).table


def _verification_tokens(prisma_client: "PrismaClient") -> _VerificationTokenTable:
    return VerificationTokenRepository(prisma_client).table


def _team_rows(prisma_client: "PrismaClient") -> _TeamRowsTable:
    return TeamRepository(prisma_client).table


def _user_rows(prisma_client: "PrismaClient") -> _UserRowsTable:
    return UserRepository(prisma_client).table


class _ShadowEvalJobRepository(PrismaTableRepository[_ShadowEvalJobRow]):
    table_name = "litellm_shadowevaljob"


class _ShadowEvalFunnelRepository(PrismaTableRepository[object]):
    table_name = "litellm_shadowevalfunnel"


class _ShadowEvalAttemptRepository(PrismaTableRepository[_ShadowEvalAttemptRow]):
    table_name = "litellm_shadowevalattempt"


def _shadow_eval_jobs(prisma_client: "PrismaClient") -> _ShadowEvalJobTable:
    return _ShadowEvalJobRepository(prisma_client).table


def _shadow_eval_funnel(prisma_client: "PrismaClient") -> _ShadowEvalFunnelTable:
    return _ShadowEvalFunnelRepository(prisma_client).table


def _shadow_eval_attempts(prisma_client: "PrismaClient") -> _ShadowEvalAttemptTable:
    return _ShadowEvalAttemptRepository(prisma_client).table


_RAW_ROWS: Final = TypeAdapter(Sequence[dict[str, object]], config=ConfigDict(strict=True))


async def _query_raw(prisma_client: "PrismaClient", query: str, *args: object) -> Sequence[Mapping[str, object]]:
    from litellm.proxy.utils import query_raw_rows

    async with db_span("auto_router_report_query", sql_relation(query)):
        return _RAW_ROWS.validate_python(await query_raw_rows(prisma_client.db, query, *args))


async def _execute_raw(prisma_client: "PrismaClient", query: str, *args: object) -> int:
    return await prisma_client.db.execute_raw(query, *args)


async def _authorize_router_dry_run(user_api_key_dict: UserAPIKeyAuth, team_id: str | None) -> LiteLLM_TeamTable | None:
    from litellm.proxy.management_endpoints.model_management_endpoints import (
        ModelManagementAuthChecks,
    )
    from litellm.proxy.proxy_server import premium_user, prisma_client

    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return None

    if team_id is None:
        raise HTTPException(
            status_code=403,
            detail={
                "error": f"User does not have permission to dry-run an auto router. Your role={user_api_key_dict.user_role}. Call as a PROXY_ADMIN, or as a team admin by specifying a team_id."
            },
        )

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    team_row: Final = await _team_table(prisma_client).find_unique(
        where={"team_id": team_id},
    )
    if team_row is None:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Team id={team_id} does not exist in db"},
        )

    team: Final = LiteLLM_TeamTable.model_validate(team_row.model_dump())
    if is_team_admin(user_api_key_dict=user_api_key_dict, team_obj=team):
        ModelManagementAuthChecks.can_user_make_team_model_call(
            team_id=team_id,
            user_api_key_dict=user_api_key_dict,
            team_obj=team,
            premium_user=premium_user,
        )
        return None
    authorize_member_auto_router_team(
        user_api_key_dict=user_api_key_dict,
        team=team,
        premium_user=premium_user,
    )
    return team


async def _authorize_member_dry_run_config(
    *,
    config: Mapping[str, object],
    default_model: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    team: LiteLLM_TeamTable,
) -> UserAPIKeyAuth:
    from litellm.proxy.proxy_server import llm_router, prisma_client

    if prisma_client is None or llm_router is None:
        raise HTTPException(status_code=503, detail="Cannot verify auto-router model access")
    validated: Final = validate_member_auto_router_config(config)
    scoped_actor: Final = user_api_key_dict.model_copy(
        update=MappingProxyType({"team_id": team.team_id, "team_models": team.models, "org_id": team.organization_id})
    )
    await authorize_member_auto_router_dependencies(
        config=validated,
        default_model=default_model,
        user_api_key_dict=scoped_actor,
        team=team,
        prisma_client=prisma_client,
        llm_router=llm_router,
    )
    return scoped_actor


def _models_this_test_can_call(config: RequestComplexityRouterConfig) -> tuple[str, ...]:
    """The models the routing test itself would send a request to, and so spend on.

    Excludes every tier's models: the prompt is never sent to the model it routed to.
    """
    return tuple(
        dependency.model_name
        for dependency in strategy_router_dependencies(
            MappingProxyType(
                {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": config.model_dump(exclude_none=True),
                }
            )
        )
        if dependency.role in ("classifier", "embedding", "evaluation")
    )


async def _authorize_models_this_test_can_call(
    config: RequestComplexityRouterConfig,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: "Router",
) -> None:
    """Hold a classifier or embedding call to the caller's model access and key budget.

    Those calls go through the router rather than through /v1/chat/completions, so the model
    checks a real request gets in user_api_key_auth would otherwise be skipped, letting a
    caller spend on a model their key cannot call, and this route is not an LLM API route, so
    the key's own budget is not checked either. Test Connection gets both for free by routing
    its calls through the proxy. Team and member budgets are already enforced on every route.
    """
    models: Final = _models_this_test_can_call(config)
    if not models and config.classifier_type != "oss_classifier":
        return

    from litellm.proxy.proxy_server import proxy_logging_obj

    for model in models:
        await can_key_call_resolved_model(
            model=model,
            llm_model_list=llm_router.registry().all(),
            valid_token=user_api_key_dict,
            llm_router=llm_router,
        )

    try:
        await virtual_key_max_budget_check(
            valid_token=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
        )
    except BudgetExceededError as e:
        raise ProxyException(
            message=e.message,
            type=ProxyErrorTypes.budget_exceeded,
            param=None,
            code=status.HTTP_400_BAD_REQUEST,
        ) from e

    if config.classifier_type == "oss_classifier" and user_api_key_dict.budget_throttle_pct is not None:
        raise ProxyException(
            message="Budget has been exceeded! OSS Classifier Test Routing requires available budget.",
            type=ProxyErrorTypes.budget_exceeded,
            param=None,
            code=status.HTTP_400_BAD_REQUEST,
        )


@router.post(
    "/auto_router/validate_complexity_router_config",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=ComplexityRouterConfigValidationResponse,
    status_code=status.HTTP_200_OK,
)
async def validate_complexity_router_config(
    data: ComplexityRouterConfigValidationRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ComplexityRouterConfigValidationResponse:
    """
    Validate a complexity-router config without saving it.

    Runs the same check every write path runs (the router's own pydantic model), so a form can
    show the backend's exact verdict while the operator is still editing rather than after a
    rejected save. Uses the same team opt-in and model-access checks as configuration
    writes for members. Nothing is created, routed, or billed.
    """
    member_team: Final = await _authorize_router_dry_run(user_api_key_dict=user_api_key_dict, team_id=data.team_id)

    raise_auto_router_environment_reference_error(
        auto_router_environment_reference_error(data.complexity_router_config, user_api_key_dict)
    )

    from litellm.router_strategy.auto_router.auto_router_model_naming import (
        validate_complexity_router_config_write,
    )

    error: Final = validate_complexity_router_config_write(data.complexity_router_config)
    if error is None and member_team is not None:
        await _authorize_member_dry_run_config(
            config=data.complexity_router_config,
            default_model=None,
            user_api_key_dict=user_api_key_dict,
            team=member_team,
        )
    return ComplexityRouterConfigValidationResponse(valid=error is None, error=error)


@router.post(
    "/auto_router/availability",
    tags=["model management"],
    response_model=AutoRouterAvailabilityResponse,
)
async def get_auto_router_availability(
    data: AutoRouterAvailabilityRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> AutoRouterAvailabilityResponse:
    from litellm.proxy.management_helpers.auto_router_availability import auto_router_availability
    from litellm.proxy.proxy_server import (
        _license_check,  # pyright: ignore[reportPrivateUsage]  # same entitlement owner as the model write gate
        heuristic_v1_tuning_baselines,
        llm_router,
        proxy_config,
    )

    member_team: Final = await _authorize_router_dry_run(user_api_key_dict, data.team_id)
    rows: Final = proxy_config.auto_router_db_catalog
    if rows is None or llm_router is None:
        raise HTTPException(status_code=503, detail="Auto-router availability is unavailable")
    saved: Final = next((row for row in rows if row.model_id == data.saved_model_id), None)
    if data.saved_model_id is not None:
        if saved is None:
            raise HTTPException(status_code=404, detail="Saved auto router is unavailable")
        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN and (
            saved.team_id != data.team_id or (member_team is not None and saved.created_by != user_api_key_dict.user_id)
        ):
            raise HTTPException(status_code=403, detail="Cannot check another user's auto router")
    existing: Final = saved.deployment if saved is not None else None
    others: Final = tuple(row.deployment for row in rows if row is not saved) + tuple(
        llm_router.registry().deployments(source="config")
    )
    candidate: Final = MappingProxyType(
        {
            "litellm_params": MappingProxyType(
                {"model": "auto_router/complexity_router", "complexity_router_config": data.complexity_router_config}
            ),
            "model_info": MappingProxyType({"id": data.saved_model_id or "availability-new-router", "db_model": True}),
        }
    )
    return auto_router_availability(
        others=others,
        existing=existing,
        candidate=candidate,
        baselines=heuristic_v1_tuning_baselines,
        limit=_license_check.auto_router_capability_limit(),
    )


async def _resolve_saved_routing_test(
    data: AutoRouterRoutingTestRequest,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: "Router",
) -> AutoRouterRoutingTestRequest:
    if data.saved_model_id is None:
        return data
    deployment: Final = llm_router.registry().deployment(data.saved_model_id)
    if deployment is None or deployment.model_info.blocked:
        raise HTTPException(status_code=404, detail="Saved auto router is unavailable")
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN and deployment.model_info.team_id != data.team_id:
        raise HTTPException(status_code=403, detail="Saved auto router belongs to a different team")
    await can_key_call_resolved_model(
        model=deployment.model_info.team_public_model_name or deployment.model_name,
        llm_model_list=llm_router.registry().all(),
        valid_token=user_api_key_dict,
        llm_router=llm_router,
    )
    params: Final = deployment.litellm_params
    if classify_strategy_router_model(params.model or "") != "complexity" or params.complexity_router_config is None:
        raise HTTPException(status_code=400, detail="Saved deployment is not a complexity auto router")
    return data.model_copy(
        update=MappingProxyType(
            {
                "complexity_router_config": RequestComplexityRouterConfig.model_validate(
                    params.complexity_router_config
                ),
                "default_model": params.complexity_router_default_model,
                "router_name": deployment.model_name,
            }
        )
    )


@router.post(
    "/auto_router/test_routing",
    openapi_extra=route_category(RouteCategory.RUNS_CALLER_INPUT),
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=AutoRouterRoutingTestResponse,
    status_code=status.HTTP_200_OK,
)
async def preview_auto_router_routing(
    data: AutoRouterRoutingTestRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    http_request: Request,
) -> AutoRouterRoutingTestResponse:
    """
    Route a single request through a complexity-router config and report where it landed.

    Answers "which model would this request get?" for a config that only exists in a form,
    so an auto router can be checked before it is created. The request is classified by the
    same pre-routing hook a live request runs, over the same messages, system prompt and tool
    definitions, then dropped: nothing is sent to the model it routed to, and no auto router is
    created. A heuristic config therefore spends nothing, while an `llm` classifier or semantic
    keyword matching bills its classifier/embedding call to the calling key, like Test Connection
    does.

    Send `messages` to classify a real turn, with `system` and `tools` beside it when the surface
    carries them top level, as Anthropic /v1/messages does. `prompt` is the single-ask shorthand and
    routes as one user turn with nothing around it.

    **Example Request:**
    ```json
    {
        "messages": [
            {"role": "system", "content": "You are a database migration assistant"},
            {"role": "user", "content": "the index is not unique"},
            {"role": "assistant", "content": "Then two workers can both insert. Add a unique index"},
            {"role": "user", "content": "ok do it"}
        ],
        "tools": [{"type": "function", "function": {"name": "Bash", "description": "Run a command"}}],
        "complexity_router_config": {
            "tiers": {"SIMPLE": ["gpt-4o-mini"], "REASONING": ["o3"]},
            "classifier_type": "heuristic"
        }
    }
    ```
    """
    from litellm.proxy.common_utils.model_listing_utils import dispatch
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        prisma_client,
        proxy_logging_obj,
        request_caller_aliases,
        user_api_key_cache,
        user_model,
    )
    from litellm.proxy.utils import get_available_models_for_user

    member_team: Final = await _authorize_router_dry_run(user_api_key_dict=user_api_key_dict, team_id=data.team_id)
    if llm_router is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.no_llm_router.value},
        )
    resolved: Final = await _resolve_saved_routing_test(data, user_api_key_dict, llm_router)
    if data.saved_model_id is None:
        raise_auto_router_environment_reference_error(
            auto_router_environment_reference_error(
                data.complexity_router_config.model_dump(exclude_none=True), user_api_key_dict
            )
        )
    actor: Final = (
        await _authorize_member_dry_run_config(
            config=resolved.complexity_router_config.model_dump(exclude_none=True),
            default_model=resolved.default_model,
            user_api_key_dict=user_api_key_dict,
            team=member_team,
        )
        if member_team is not None
        else user_api_key_dict
    )
    request_data: Final[dict[str, object]] = {  # mutable-ok: auth and routing enrich this request in place
        **resolved.wire_body(),
        "metadata": {},
        "proxy_server_request": {"body": None},
    }

    if member_team is not None and _models_this_test_can_call(resolved.complexity_router_config):
        from litellm.proxy.auth.user_api_key_auth import (
            run_centralized_common_checks,  # pyright: ignore[reportPrivateUsage]  # reuse the serving admission policy
        )

        await run_centralized_common_checks(
            user_api_key_auth_obj=actor,
            request=http_request,
            request_data=request_data,
            route="/auto_router/test_routing",
        )

    await _authorize_models_this_test_can_call(
        config=resolved.complexity_router_config,
        user_api_key_dict=actor,
        llm_router=llm_router,
    )

    try:
        complexity_strategy: Final = ComplexityRouter(
            model_name=resolved.router_name,
            ctx=RoutingContext(llm_router),
            complexity_router_config=resolved.complexity_router_config.model_dump(exclude_none=True),
            default_model=resolved.complexity_router_config.resolve_default_model(resolved.default_model),
            derive_savings_baseline=False,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail={"error": f"Could not route this prompt: {e}"}) from e

    request_kwargs: Final = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data=request_data,
        user_api_key_dict=actor,
        _metadata_variable_name="metadata",
    )
    refresh_proxy_server_request_body_snapshot(request_kwargs)

    try:
        hook_response: Final = await complexity_strategy.async_pre_routing_hook(
            model=resolved.router_name,
            request_kwargs=request_kwargs,
            messages=request_kwargs["messages"],
        )
    except Exception as e:  # noqa: BLE001 -- surfaces any classifier/plugin failure to the caller as a 400 instead of a 500, since the config under test is caller input
        verbose_proxy_logger.exception("Auto router routing test failed. Due to error - %s", e)
        raise HTTPException(
            status_code=400,
            detail={"error": f"Could not route this prompt: {e}"},
        ) from e

    if hook_response is None or hook_response.routing_decision is None:
        raise HTTPException(
            status_code=400,
            detail={"error": "The router made no decision for this prompt. Check that at least one tier has a model."},
        )

    available_models: Final = await get_available_models_for_user(
        user_api_key_dict=user_api_key_dict,
        llm_router=llm_router,
        general_settings=general_settings,
        user_model=user_model,
        prisma_client=prisma_client,
        proxy_logging_obj=proxy_logging_obj,
        team_id=data.team_id,
        user_api_key_cache=user_api_key_cache,
        served_model=partial(dispatch, aliases=await request_caller_aliases(user_api_key_dict, data.team_id)),
    )
    return AutoRouterRoutingTestResponse(
        routed_model=hook_response.model,
        routed_model_configured=hook_response.model in frozenset(available_models),
        routing_decision=hook_response.routing_decision,
    )


class _SessionAggRow(LiteLLMBaseModel):
    """One router's window: session shape from overlapping sessions, money from the selected days."""

    router_name: str
    router_type: str
    tier_turns: Mapping[str, int] = MappingProxyType({})
    sessions: int = 0
    session_turns: int = 0
    unordered_turns: int = 0
    covered_turns: int = 0
    cache_hits: int = 0
    same_model_turns: int = 0
    same_model_hits: int = 0
    first_visit_turns: int = 0
    first_visit_hits: int = 0
    return_turns: int = 0
    return_hits: int = 0
    return_expired_misses: int = 0
    return_within_ttl_misses: int = 0
    ttl_5m_turns: int = 0
    ttl_1h_turns: int = 0
    total_tokens: int = 0
    day_total_tokens: int | None = None
    session_seconds: float = 0.0
    turns: int = 0
    spend: float = 0.0
    saved_spend: float = 0.0
    savings_estimated_turns: int = 0
    savings_estimated_actual_spend: float = 0.0
    savings_estimated_classifier_cost: float | None = None
    savings_estimated_saved_spend: float = 0.0
    compared_routers_turns: int = 0
    compared_routers_spend: float = 0.0
    compared_routers_classifier_cost: float | None = None
    classifier_cost: float = 0.0
    classifier_cost_recorded_turns: int = 0


_SESSION_AGG_ROWS: Final = TypeAdapter(list[_SessionAggRow])


def _parse_benchmark_day(value: str) -> datetime:
    try:
        parsed: Final = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid date format: {value}. Expected: 'YYYY-MM-DD'")
    return parsed.replace(tzinfo=None)


def _pct(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return round(100.0 * numerator / denominator, 1)


def _cache_bucket(turns: int, hits: int) -> AutoRouterCacheBucket:
    return AutoRouterCacheBucket(turns=turns, hits=hits, hit_rate_pct=_pct(hits, turns))


_SAVINGS_COMPARED_ROUTER_TYPES: Final = frozenset({"complexity", "switchyard"})


def _savings_cohort(
    turns: int, estimated_turns: int, spend: float, saved_spend: float
) -> tuple[float | None, float | None]:
    if turns > 0 and estimated_turns == 0 and saved_spend == 0:
        return None, None
    return saved_spend, spend + saved_spend


def _compared_row(row: _SessionAggRow) -> _SessionAggRow:
    _, baseline_spend = _savings_cohort(row.turns, row.savings_estimated_turns, row.spend, row.saved_spend)
    compared: Final = row.router_type in _SAVINGS_COMPARED_ROUTER_TYPES and baseline_spend is not None
    if not compared:
        return row.model_copy(
            update={
                "savings_estimated_turns": 0,
                "savings_estimated_actual_spend": 0.0,
                "savings_estimated_classifier_cost": 0.0,
                "savings_estimated_saved_spend": 0.0,
                "compared_routers_classifier_cost": 0.0,
            }
        )
    classifier_cost: Final = row.classifier_cost if row.classifier_cost_recorded_turns == row.turns else None
    every_turn: Final = {
        "compared_routers_turns": row.turns,
        "compared_routers_spend": row.spend,
        "compared_routers_classifier_cost": classifier_cost,
    }
    if row.router_type == "switchyard":
        return row.model_copy(
            update={
                **every_turn,
                "savings_estimated_classifier_cost": (
                    classifier_cost if row.savings_estimated_turns == row.turns or classifier_cost == 0 else None
                ),
            }
        )
    return row.model_copy(
        update={
            **every_turn,
            "savings_estimated_turns": row.turns,
            "savings_estimated_actual_spend": row.spend,
            "savings_estimated_classifier_cost": classifier_cost,
            "savings_estimated_saved_spend": row.saved_spend,
        }
    )


def _per_session(row: _SessionAggRow, total: float) -> float | None:
    """Unknown, not zero, when routed requests have no session rows of their own to average over."""
    if row.sessions:
        return total / row.sessions
    return None if row.turns else 0.0


def _benchmark_totals(row: _SessionAggRow) -> AutoRouterBenchmarkTotals:
    return_misses: Final = row.return_turns - row.return_hits
    saved_spend, baseline_spend = _savings_cohort(
        row.turns, row.savings_estimated_turns, row.savings_estimated_actual_spend, row.savings_estimated_saved_spend
    )
    sessions: Final = row.sessions
    return AutoRouterBenchmarkTotals(
        sessions=sessions,
        turns=row.turns,
        total_tokens=row.day_total_tokens,
        avg_turns_per_session=_per_session(row, row.session_turns),
        avg_session_seconds=_per_session(row, row.session_seconds),
        avg_tokens_per_session=_per_session(row, row.total_tokens),
        spend=row.spend,
        savings_estimated_turns=row.savings_estimated_turns,
        savings_estimated_actual_spend=row.savings_estimated_actual_spend,
        savings_estimated_classifier_cost=row.savings_estimated_classifier_cost,
        compared_routers_turns=row.compared_routers_turns,
        compared_routers_spend=row.compared_routers_spend,
        compared_routers_classifier_cost=row.compared_routers_classifier_cost,
        saved_spend=saved_spend,
        classifier_cost=row.classifier_cost if row.classifier_cost_recorded_turns == row.turns else None,
        baseline_spend=baseline_spend,
        saved_pct=_pct(saved_spend, baseline_spend) if saved_spend is not None and baseline_spend is not None else None,
        cache=AutoRouterCacheStats(
            coverage_pct=_pct(row.covered_turns, row.session_turns),
            hit_rate_pct=_pct(row.cache_hits, row.covered_turns),
            same_model=_cache_bucket(row.same_model_turns, row.same_model_hits),
            first_visit=_cache_bucket(row.first_visit_turns, row.first_visit_hits),
            return_to_tier=_cache_bucket(row.return_turns, row.return_hits),
            unordered_turns=row.unordered_turns,
            return_misses_expired=row.return_expired_misses,
            return_misses_within_ttl=row.return_within_ttl_misses,
            return_misses_unknown=max(return_misses - row.return_expired_misses - row.return_within_ttl_misses, 0),
            ttl_5m_turns=row.ttl_5m_turns,
            ttl_1h_turns=row.ttl_1h_turns,
        ),
    )


def _benchmark_group(row: _SessionAggRow) -> AutoRouterBenchmarkGroup:
    totals: Final = _benchmark_totals(row)
    return AutoRouterBenchmarkGroup(
        router_name=row.router_name,
        router_type=row.router_type,
        tier_turns=row.tier_turns,
        sessions=totals.sessions,
        turns=totals.turns,
        total_tokens=totals.total_tokens,
        avg_turns_per_session=totals.avg_turns_per_session,
        avg_session_seconds=totals.avg_session_seconds,
        avg_tokens_per_session=totals.avg_tokens_per_session,
        spend=totals.spend,
        saved_spend=totals.saved_spend,
        savings_estimated_turns=totals.savings_estimated_turns,
        savings_estimated_actual_spend=totals.savings_estimated_actual_spend,
        savings_estimated_classifier_cost=totals.savings_estimated_classifier_cost,
        compared_routers_turns=totals.compared_routers_turns,
        compared_routers_spend=totals.compared_routers_spend,
        compared_routers_classifier_cost=totals.compared_routers_classifier_cost,
        classifier_cost=totals.classifier_cost,
        baseline_spend=totals.baseline_spend,
        saved_pct=totals.saved_pct,
        cache=totals.cache,
    )


def _summed_agg_row(rows: Sequence[_SessionAggRow]) -> _SessionAggRow:
    return _SessionAggRow(
        router_name="",
        router_type="",
        tier_turns=MappingProxyType({}),
        sessions=sum(row.sessions for row in rows),
        session_turns=sum(row.session_turns for row in rows),
        turns=sum(row.turns for row in rows),
        unordered_turns=sum(row.unordered_turns for row in rows),
        covered_turns=sum(row.covered_turns for row in rows),
        cache_hits=sum(row.cache_hits for row in rows),
        same_model_turns=sum(row.same_model_turns for row in rows),
        same_model_hits=sum(row.same_model_hits for row in rows),
        first_visit_turns=sum(row.first_visit_turns for row in rows),
        first_visit_hits=sum(row.first_visit_hits for row in rows),
        return_turns=sum(row.return_turns for row in rows),
        return_hits=sum(row.return_hits for row in rows),
        return_expired_misses=sum(row.return_expired_misses for row in rows),
        return_within_ttl_misses=sum(row.return_within_ttl_misses for row in rows),
        ttl_5m_turns=sum(row.ttl_5m_turns for row in rows),
        ttl_1h_turns=sum(row.ttl_1h_turns for row in rows),
        total_tokens=sum(row.total_tokens for row in rows),
        day_total_tokens=(
            sum(row.day_total_tokens or 0 for row in rows)
            if all(row.day_total_tokens is not None for row in rows)
            else None
        ),
        spend=sum(row.spend for row in rows),
        saved_spend=sum(row.saved_spend for row in rows),
        savings_estimated_turns=sum(row.savings_estimated_turns for row in rows),
        savings_estimated_actual_spend=sum(row.savings_estimated_actual_spend for row in rows),
        savings_estimated_classifier_cost=(
            sum(row.savings_estimated_classifier_cost or 0.0 for row in rows)
            if all(row.savings_estimated_classifier_cost is not None for row in rows)
            else None
        ),
        savings_estimated_saved_spend=sum(row.savings_estimated_saved_spend for row in rows),
        compared_routers_turns=sum(row.compared_routers_turns for row in rows),
        compared_routers_spend=sum(row.compared_routers_spend for row in rows),
        compared_routers_classifier_cost=(
            sum(row.compared_routers_classifier_cost or 0.0 for row in rows)
            if all(row.compared_routers_classifier_cost is not None for row in rows)
            else None
        ),
        classifier_cost=sum(row.classifier_cost for row in rows),
        classifier_cost_recorded_turns=sum(row.classifier_cost_recorded_turns for row in rows),
        session_seconds=sum(row.session_seconds for row in rows),
    )


async def _recorded_autorouter_savings(
    prisma_client: "PrismaClient", start_day: str, end_day: str, api_key: str | None, user_id: str | None
) -> float:
    """The selected days' auto-router savings exactly as the Overall view sums them: same table, same filters."""
    where, params = build_where_clause(
        daily_activity_scope(
            table="litellm_dailyuserspend",
            entity_id_field="user_id",
            entity_id=user_id,
            exclude_entity_ids=None,
            api_key=(api_key,) if api_key is not None else None,
            start_date=start_day,
            end_date=end_day,
            model=None,
            timezone_offset_minutes=None,
        )
    )
    rows: Final = await _query_raw(
        prisma_client,
        f'SELECT COALESCE(SUM(autorouter_savings_spend), 0)::float8 AS saved FROM "LiteLLM_DailyUserSpend" WHERE {where}',
        *params,
    )
    return float(rows[0]["saved"]) if rows else 0.0


def _with_recorded_savings(
    totals: AutoRouterBenchmarkTotals, rows: Sequence[_SessionAggRow], recorded: float
) -> AutoRouterBenchmarkTotals:
    """The headline is the recorded total. Savings outside the compared routers void the cost comparison,
    and the part no router's day rows account for is reported as unattributed."""
    if math.isclose(recorded, totals.saved_spend or 0.0, abs_tol=1e-9):
        return totals
    unattributed: Final = recorded - sum(row.saved_spend for row in rows)
    return totals.model_copy(
        update={
            "saved_spend": recorded,
            "unattributed_saved_spend": None if math.isclose(unattributed, 0.0, abs_tol=1e-9) else unattributed,
            "baseline_spend": None,
            "saved_pct": None,
        }
    )


def _strategy_router_key(deployment: object) -> tuple[str, str] | None:
    """``(model_name, kind)`` for a deployment whose routing the session rollup records.

    Kinds come from ``classify_strategy_router_model``, the same rule the Router registers a
    deployment by, so this arm cannot disagree with the arm that stamped ``router_type`` onto
    the session rows. Semantic auto-routers return None: they record no routing decision, so
    they can never own a session row, and ``AutoRouterBenchmarkGroup.router_type`` has no
    value for them. A permanent zero would read as "no traffic" rather than "not instrumented".
    """
    deployment_fields: Final = as_str_mapping(deployment)
    if deployment_fields is None:
        return None
    litellm_params: Final = as_str_mapping(deployment_fields.get("litellm_params"))
    router_name: Final = deployment_fields.get("model_name")
    if not (litellm_params is not None and isinstance(router_name, str) and router_name):
        return None
    model: Final = litellm_params.get("model")
    if not isinstance(model, str):
        return None
    kind: Final = classify_strategy_router_model(model)
    return None if kind is None or kind == "semantic" else (router_name, kind)


def _idle_router_groups(
    llm_router: "Router | None", covered: frozenset[tuple[str, str]]
) -> tuple[AutoRouterBenchmarkGroup, ...]:
    """Zeroed groups for configured strategy routers the window's traffic did not cover.

    The dashboard's router picker has to list a router the moment it is created rather than
    once it has spent something, so the registry drives the list and the rollup only supplies
    the measures. ``_summed_agg_row`` over no sessions is already the zero element of the
    fold, so a group with every measure at zero costs one relabel rather than a literal that
    would go stale the next time the response grows a field.
    """
    if llm_router is None:
        return ()
    zero: Final = _summed_agg_row(())
    idle: Final = frozenset(
        key
        for key in map(_strategy_router_key, llm_router.registry().all() or ())
        if key is not None and key not in covered
    )
    return tuple(
        _benchmark_group(zero.model_copy(update=MappingProxyType({"router_name": name, "router_type": kind})))
        for name, kind in sorted(idle)
    )


@router.get(
    "/auto_router/benchmarks",
    tags=("auto router",),
    dependencies=(Depends(user_api_key_auth),),
    response_model=AutoRouterBenchmarksResponse,
)
async def get_auto_router_benchmarks(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    start_date: Annotated[
        str | None, Query(description="YYYY-MM-DD UTC, inclusive (defaults to 30 days before end_date)")
    ] = None,
    end_date: Annotated[str | None, Query(description="YYYY-MM-DD UTC, inclusive (defaults to today)")] = None,
    api_key: Annotated[str | None, Query(min_length=1, description="Filter to one virtual key token hash")] = None,
    user_id: Annotated[
        str | None, Query(min_length=1, description="Filter to one canonical internal user recorded on each turn")
    ] = None,
) -> AutoRouterBenchmarksResponse:
    """
    Benchmarks for the auto-router dashboard: session shape, savings against the configured
    baseline, and prompt-caching behaviour bucketed by what the router did.

    Reads session rollups folded once per request at spend-write time, so this endpoint
    never scans LiteLLM_SpendLogs. A user filter selects only turns attributed to that
    internal user when written; older key-only history remains outside user views. Money counts
    only requests on the selected UTC days, and the all-router savings headline is the same daily
    total the Overall view reads. Session shape and caching cover every session that overlaps the
    window, whole. Overall hit rate is over telemetry-bearing turns; each bucket's hit rate is
    over that bucket's turns.

    The rollup supplies the measures, never the list. Which routers appear comes from the
    model registry, so one shows up as soon as it is configured and reads zero until it
    serves traffic, and `routers_in_scope` counts those too rather than only the routers the
    window recorded.
    """
    from litellm.proxy.proxy_server import llm_router, prisma_client

    _require_admin_viewer(user_api_key_dict, "view auto-router benchmarks across the deployment")
    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    end_day: Final = (
        _parse_benchmark_day(end_date)
        if end_date
        else datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    )
    start_day: Final = _parse_benchmark_day(start_date) if start_date else end_day - timedelta(days=30)
    if end_day < start_day:
        raise HTTPException(status_code=400, detail="end_date must not be earlier than start_date")

    first_day: Final = start_day.strftime("%Y-%m-%d")
    last_day: Final = end_day.strftime("%Y-%m-%d")
    raw_rows, recorded = await asyncio.gather(
        _query_raw(
            prisma_client,
            AUTOROUTER_BENCHMARKS_SQL,
            start_day.isoformat(),
            (end_day + timedelta(days=1)).isoformat(),
            api_key,
            user_id,
            first_day,
            last_day,
        ),
        _recorded_autorouter_savings(prisma_client, first_day, last_day, api_key, user_id),
    )
    rows: Final = tuple(_compared_row(row) for row in _SESSION_AGG_ROWS.validate_python(raw_rows or ()))
    totals: Final = _with_recorded_savings(_benchmark_totals(_summed_agg_row(rows)), rows, recorded)
    unattributed: Final = MappingProxyType(
        {"baseline_spend": None, "saved_pct": None} if totals.unattributed_saved_spend is not None else {}
    )
    groups: Final = (
        *(_benchmark_group(row).model_copy(update=unattributed) for row in rows),
        *_idle_router_groups(llm_router, frozenset((row.router_name, row.router_type) for row in rows)),
    )
    return AutoRouterBenchmarksResponse(
        start_date=first_day,
        end_date=last_day,
        routers_in_scope=len(groups),
        totals=totals,
        groups=groups,
    )


@router.get(
    "/auto_router/session",
    openapi_extra=route_category(RouteCategory.CALLER_KEY),
    tags=("auto router",),
    dependencies=(Depends(user_api_key_auth),),
    response_model=AutoRouterSessionResponse,
)
async def get_auto_router_session(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    session_id: Annotated[
        str, Query(description="The client session id (x-*-session-id header) the turns were sent under")
    ],
) -> AutoRouterSessionResponse:
    """
    One auto-routed session, for the key that ran it: the model its last turn was routed to and the
    session's spend against the router's savings baseline. Built for a coding agent's status line
    or stop hook, so any virtual key may call it and only ever sees rows written under its own
    key hash. Reads the LiteLLM_AutoRouterSession rollup, which the asynchronous spend flush
    fills a moment after each turn; a session with no flushed auto-routed turn yet is a 404. The
    id is bounded the way the writer bounded it, so an oversized client id still finds its row.
    """
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    api_key: Final = user_api_key_dict.api_key
    if api_key is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session {session_id!r} has no per-key auto-router record, because the caller has no key",
        )
    row: Final = await AutoRouterSessionRepository(prisma_client).find_latest_for_key(
        api_key, bounded_session_id(session_id)
    )
    if row is None:
        raise HTTPException(
            status_code=404, detail=f"No auto-routed turns recorded for session {session_id!r} under this key"
        )
    total: Final = await proxy_logging_obj.session_spend_totals.read(api_key, session_id) if api_key else None
    saved_spend, baseline_spend = _savings_cohort(row.turns, row.savings_estimated_turns, row.spend, row.saved_spend)
    _, estimated_baseline_spend = _savings_cohort(
        row.turns, row.savings_estimated_turns, row.savings_estimated_actual_spend, row.savings_estimated_saved_spend
    )
    return AutoRouterSessionResponse(
        session_id=session_id,
        router_name=row.router_name,
        router_type=row.router_type,
        turns=row.turns,
        last_model=row.last_model,
        spend=row.spend,
        total_spend=total,
        savings_estimated_turns=row.savings_estimated_turns,
        savings_estimated_actual_spend=row.savings_estimated_actual_spend,
        saved_spend=saved_spend,
        baseline_spend=baseline_spend,
        savings_estimated_baseline_spend=estimated_baseline_spend,
        baseline_model=row.baseline_model,
        baseline_models=row.baseline_models,
    )


# ---------------------------------------------------------------------------
# Shadow eval: pre-adoption evaluation of an auto-router against live traffic.
# The job row is immutable config plus stopped_at; status, counts, spend, and errors
# are derived from the append-only attempt rows, so reads here are aggregations
# bounded by each job's max_turns through the attempt table's job_id index.
# ---------------------------------------------------------------------------


def _require_admin_viewer(user_api_key_dict: UserAPIKeyAuth, action: str) -> None:
    if user_api_key_dict.user_role not in (
        LitellmUserRoles.PROXY_ADMIN,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    ):
        raise HTTPException(status_code=403, detail=f"Only proxy admin roles can {action}")


def _require_admin_writer(user_api_key_dict: UserAPIKeyAuth, action: str) -> None:
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail=f"Only a proxy admin can {action}")


def _is_configured_pre_routing_strategy(llm_router: "Router", router_name: str) -> bool:
    router_registry: Final = llm_router.registry()
    return any(
        router_name in registry
        for registry in (
            router_registry.plugins("auto"),
            router_registry.plugins("complexity"),
            router_registry.plugins("adaptive"),
            router_registry.plugins("quality"),
            router_registry.plugins("switchyard"),
            router_registry.plugins("emissary"),
        )
    )


def _sdk_model_is_missing_anthropic_credentials(model: str) -> bool:
    _, provider, _, _ = litellm.get_llm_provider(model=model)
    if provider != "anthropic" or litellm.anthropic_key or litellm.api_key:
        return False
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo
    from litellm.secret_managers.main import secret_manager_would_be_consulted

    if AnthropicModelInfo.get_api_key() or AnthropicModelInfo.get_auth_token():
        return False
    return not any(
        secret_manager_would_be_consulted(secret_name) for secret_name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
    )


def _validate_plain_model(
    llm_router: "Router | None", model: str, field_name: str, team_ids: Sequence[str | None]
) -> None:
    """Reject a model the dispatch path cannot resolve, at start rather than as a silently
    growing error count once the job is already sampling and billing. Both the judge and a
    reverse job's baseline must be plain models: an auto-router in either slot would
    re-route per turn, so the comparison would have no fixed arm to attribute results to.

    Resolvability is asked once per team the job samples for, because that is the identity
    the call carries: a name only one team can reach fails every turn for the other keys,
    which is the growing error count this check exists to prevent."""
    if llm_router is not None and _is_configured_pre_routing_strategy(llm_router, model):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} '{model}' is an auto-router; it must be a plain model",
        )
    targets: Final = tuple((team, judge_target(llm_router, model, team)) for team in team_ids)
    unreachable: Final = tuple(team for team, target in targets if target.via == "nothing")
    if unreachable:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{field_name} '{model}' is neither a model configured on this proxy nor a "
                "provider-qualified public model name (e.g. 'anthropic/claude-sonnet-5')" + _for_teams(unreachable)
            ),
        )
    sdk_teams: Final = tuple(team for team, target in targets if target.via == "sdk")
    if not sdk_teams:
        return
    if not _sdk_model_is_missing_anthropic_credentials(model):
        return
    raise HTTPException(
        status_code=400,
        detail=(
            f"{field_name} '{model}' uses the LiteLLM SDK but required credentials are not configured: "
            "ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN" + _for_teams(sdk_teams)
        ),
    )


def _for_teams(team_ids: Sequence[str | None]) -> str:
    """Name the teams a fault applies to, when it does not apply to every key alike."""
    named: Final = tuple(sorted(team for team in team_ids if team is not None))
    return f" for team {', '.join(named)}" if named else ""


def _validate_model_scope(llm_router: "Router | None", models: Sequence[str]) -> None:
    """Reject a scope naming a model no request on this proxy could carry, at start rather
    than as a job that silently samples nothing. The question is "could any caller ask for
    this name", not "does it resolve for the job's teams": a user target's traffic can arrive
    on any team's key, so a team-public name is a legitimate scope for it, and an auto-router
    is one too (a forward job on router A scoped to router B samples what B serves today).
    Nothing here is ever dispatched to."""
    unreachable: Final = tuple(
        model
        for model in models
        if judge_target(llm_router, model).via == "nothing"
        and (llm_router is None or model not in llm_router.registry().names(kind="team_public"))
    )
    if unreachable:
        raise HTTPException(
            status_code=400,
            detail="models not served by this proxy: " + ", ".join(f"'{model}'" for model in unreachable),
        )


_JUDGED_ROLES: Final[frozenset[StrategyRouterDependencyRole]] = frozenset({"tier", "default"})


def _router_arm_models(llm_router: "Router | None", router_name: str) -> tuple[tuple[str, str], ...]:
    """``(role, model_name)`` for every model the router under evaluation can answer with.

    Drawn from ``strategy_router_dependencies``, the single answer to "what does this router
    call", so this cannot disagree with the health check's reading of the same deployment.
    Only the roles that SERVE are arms: the classifier and embedding models pick the tier,
    they never produce a response anyone judges, so a judge sharing them carries no
    self-preference.

    A semantic auto-router keeps its routes in an opaque config blob or a file, so only its
    default model is enumerable and the guard below is incomplete for it. That direction is
    deliberate: it can miss a collision, never invent one.

    Which tiers a router declares is a property of its config and not of who is calling, so
    this lookup is unscoped; what each tier NAME resolves to is the team-dependent half, and
    it belongs to the caller that compares them.
    """
    deployments: Final = llm_router.registry().deployments(router_name) if llm_router is not None else None
    return tuple(
        dict.fromkeys(
            (dependency.role, dependency.model_name)
            for deployment in deployments or ()
            for dependency in strategy_router_dependencies(deployment["litellm_params"])
            if dependency.role in _JUDGED_ROLES
        )
    )


def _judge_collisions_for_team(
    llm_router: "Router | None", data: StartShadowEvalRequest, team_id: str | None
) -> tuple[tuple[str, str], ...]:
    """``(role, model_name)`` for each arm the judge would also be, as one team's keys see it.

    Both sides resolve under the SAME team, since two names are the same model only for a
    caller who can reach both; resolving the judge for one team against an arm for another
    invents a collision no request could produce.
    """
    judge: Final = judge_target(llm_router, data.judge_model, team_id).models
    return tuple(
        (role, model)
        for role, model in (
            *(arm for name in data.router_names for arm in _router_arm_models(llm_router, name)),
            *((("baseline", data.baseline_model),) if data.baseline_model is not None else ()),
        )
        if judge & judge_target(llm_router, model, team_id).models
    )


def _validate_judge_is_not_a_candidate(
    llm_router: "Router | None", data: StartShadowEvalRequest, team_ids: Sequence[str | None]
) -> None:
    """Reject a judge that is one of the two arms it grades.

    A judge scores its own output higher than a rival's, so a run whose judge also serves an
    arm reports a win rate for that arm that measures the judge rather than the models, and
    the whole job's spend buys a result that has to be discarded. Both arms are in scope: the
    router answers with a tier or default model in either direction, and a reverse job's
    ``baseline_model`` is the fixed arm the router is compared against.

    Names are compared by what would ANSWER them, not by spelling: the shipped default judge
    ``anthropic/claude-sonnet-5`` collides with a tier deployment an admin named
    ``sonnet-tier``, and an alias collides with its target, neither of which a string
    comparison sees.

    A collision for ONE team is a collision for the job, because the verdicts every key
    produces land in the same win rates.
    """
    collisions: Final = tuple(
        dict.fromkeys(
            collision for team_id in team_ids for collision in _judge_collisions_for_team(llm_router, data, team_id)
        )
    )
    if not collisions:
        return
    raise HTTPException(
        status_code=400,
        detail=(
            f"judge_model '{data.judge_model}' is also an arm this job would judge: "
            + ", ".join(f"{role} model '{model}'" for role, model in collisions)
            + ". A judge scores its own answers higher than a rival's, so the win rates would "
            "measure the judge; pick a judge that serves neither arm"
        ),
    )


def _is_unique_violation(error: Exception) -> bool:
    """Whether a Prisma create failed on a unique index. One active job per target and
    direction lives in a partial unique index (raw SQL in the migration; schema.prisma
    cannot express partial indexes), so the read-then-create check above it is advisory:
    two concurrent starts pass the read, and the loser must surface as the same 409
    rather than a 500."""
    try:
        from prisma.errors import UniqueViolationError
    except ImportError:
        return "unique constraint" in str(error).lower() or "P2002" in str(error)
    return isinstance(error, UniqueViolationError)


class _AttemptAggRow(LiteLLMBaseModel):
    grp: str
    turn_count: int
    real_wins: int
    shadow_wins: int
    ties: int
    avg_confidence: float | None
    real_spend: float
    shadow_spend: float
    cache_hit_turns: int


_ATTEMPT_AGG_ROWS: Final = TypeAdapter(list[_AttemptAggRow])

_ATTEMPT_AGG_COLUMNS: Final = """
    COUNT(*)::int AS turn_count,
    COUNT(*) FILTER (WHERE outcome = 'real')::int AS real_wins,
    COUNT(*) FILTER (WHERE outcome = 'shadow')::int AS shadow_wins,
    COUNT(*) FILTER (WHERE outcome = 'tie')::int AS ties,
    AVG(confidence)::float AS avg_confidence,
    COALESCE(SUM(real_cost + real_classifier_cost) FILTER (WHERE real_cost IS NOT NULL AND NOT real_cache_hit), 0)::float AS real_spend,
    COALESCE(SUM(shadow_cost + shadow_classifier_cost) FILTER (WHERE real_cost IS NOT NULL AND NOT real_cache_hit), 0)::float AS shadow_spend,
    COUNT(*) FILTER (WHERE real_cache_hit)::int AS cache_hit_turns
"""

_ATTEMPT_AGG_SELECT: Final = (
    _ATTEMPT_AGG_COLUMNS
    + """
FROM "LiteLLM_ShadowEvalAttempt"
WHERE job_id = ANY($1::text[]) AND outcome != 'error'
GROUP BY 1
"""
)

_ATTEMPT_AGG_BY_TIER_SQL: Final = "SELECT COALESCE(tier, 'UNCLASSIFIED') AS grp," + _ATTEMPT_AGG_SELECT
_ATTEMPT_AGG_BY_MODEL_SQL: Final = "SELECT COALESCE(real_model, 'unknown') AS grp," + _ATTEMPT_AGG_SELECT
_ATTEMPT_AGG_BY_LEG_SQL: Final = "SELECT job_id AS grp," + _ATTEMPT_AGG_SELECT

# Attempt rows from before arm stamping carry no router_name; they belong to the job's
# own router, which the join reads off the leg.
_ATTEMPT_AGG_BY_ROUTER_SQL: Final = (
    "SELECT COALESCE(a.router_name, j.router_name) AS grp,"
    + _ATTEMPT_AGG_COLUMNS
    + """
FROM "LiteLLM_ShadowEvalAttempt" a
JOIN "LiteLLM_ShadowEvalJob" j ON j.id = a.job_id
WHERE a.job_id = ANY($1::text[]) AND a.outcome != 'error'
GROUP BY 1
"""
)

# These guards derive spend from attempt rows, the cross-pod authority; the sampler also
# reads the live counter, so admission can stop before a row-based guard would fire (safe
# direction, and mid-deploy rows from old pods price as judge-only until the deploy ends).
_SWEEP_FINISHED_JOBS_SQL: Final = """
UPDATE "LiteLLM_ShadowEvalJob" j SET stopped_at = (NOW() AT TIME ZONE 'utc')
WHERE j.target_type = $2 AND j.target_id = ANY($1::text[]) AND j.stopped_at IS NULL
  AND (
    j.ends_at <= (NOW() AT TIME ZONE 'utc')
    OR (SELECT COUNT(*) FROM "LiteLLM_ShadowEvalAttempt" a WHERE a.job_id = j.id) >= j.max_turns
    OR (
      j.max_budget IS NOT NULL
      AND (SELECT COALESCE(SUM(a.judge_cost + a.shadow_cost + a.shadow_classifier_cost), 0) FROM "LiteLLM_ShadowEvalAttempt" a WHERE a.job_id = j.id) >= j.max_budget
    )
  )
"""

_ATTEMPT_TOTALS_SQL: Final = """
SELECT
    COUNT(*) FILTER (WHERE outcome != 'error')::int AS judged_count,
    COUNT(*) FILTER (WHERE outcome = 'error')::int AS error_count,
    COALESCE(SUM(judge_cost), 0)::float AS judge_spend
FROM "LiteLLM_ShadowEvalAttempt"
WHERE job_id = ANY($1::text[])
"""

_ATTEMPT_COUNTS_SQL: Final = """
SELECT a.job_id, COUNT(*)::int AS attempt_count, COALESCE(SUM(a.judge_cost + a.shadow_cost + a.shadow_classifier_cost), 0)::float AS spend
FROM "LiteLLM_ShadowEvalAttempt" a
JOIN "LiteLLM_ShadowEvalJob" j ON j.id = a.job_id
WHERE a.job_id = ANY($1::text[]) AND (j.stopped_at IS NULL OR a.created_at <= j.stopped_at)
GROUP BY a.job_id
"""

_FUNNEL_TOTALS_SQL: Final = """
SELECT COUNT(*)::int AS legs_with_rows,
    COALESCE(SUM(not_sampled), 0)::int AS not_sampled,
    COALESCE(SUM(same_model), 0)::int AS same_model,
    COALESCE(SUM(unjudgeable), 0)::int AS unjudgeable,
    COALESCE(SUM(shed), 0)::int AS shed,
    COALESCE(SUM(withheld), 0)::int AS withheld
FROM "LiteLLM_ShadowEvalFunnel"
WHERE job_id = ANY($1::text[])
"""


_STOP_JOB_SQL: Final = """
UPDATE "LiteLLM_ShadowEvalJob"
SET stopped_by = $2, stopped_at = COALESCE(stopped_at, $3::timestamp)
WHERE group_id = $1 AND stopped_by IS NULL
  AND ends_at > (NOW() AT TIME ZONE 'utc')
  AND EXISTS (
    SELECT 1 FROM "LiteLLM_ShadowEvalJob" k
    WHERE k.group_id = $1 AND k.stopped_at IS NULL
      AND (SELECT COUNT(*) FROM "LiteLLM_ShadowEvalAttempt" a WHERE a.job_id = k.id) < k.max_turns
      AND (
        k.max_budget IS NULL
        OR (SELECT COALESCE(SUM(a.judge_cost + a.shadow_cost + a.shadow_classifier_cost), 0) FROM "LiteLLM_ShadowEvalAttempt" a WHERE a.job_id = k.id) < k.max_budget
      )
  )
"""


class _FunnelTotalsRow(LiteLLMBaseModel):
    legs_with_rows: int
    not_sampled: int
    same_model: int
    unjudgeable: int
    shed: int
    withheld: int


class _AttemptCountRow(LiteLLMBaseModel):
    job_id: str
    attempt_count: int
    spend: float


_ATTEMPT_COUNT_ROWS: Final = TypeAdapter(list[_AttemptCountRow])


_LIST_LEGS_SQL: Final = """
SELECT * FROM "LiteLLM_ShadowEvalJob"
WHERE group_id IN (
    SELECT group_id FROM "LiteLLM_ShadowEvalJob"
    GROUP BY group_id ORDER BY MAX(created_at) DESC LIMIT $1::int
)
"""

_LIST_LEGS_BY_TARGET_SQL: Final = """
SELECT * FROM "LiteLLM_ShadowEvalJob"
WHERE group_id IN (
    SELECT group_id FROM "LiteLLM_ShadowEvalJob" WHERE target_type = $2 AND target_id = $3
    GROUP BY group_id ORDER BY MAX(created_at) DESC LIMIT $1::int
)
"""


class _AttemptTotalsRow(LiteLLMBaseModel):
    judged_count: int
    error_count: int
    judge_spend: float


_ATTEMPT_TOTALS_ROWS: Final = TypeAdapter(list[_AttemptTotalsRow])

# Grades are counted per arm on the same rows the preference results read (errors
# excluded); a verdict row without grades is counted as ungraded, never as a grade.
_RUBRIC_GRADE_COUNTS_SQL: Final = """
SELECT COALESCE(a.router_name, j.router_name) AS grp, a.real_grade, a.shadow_grade, COUNT(*)::int AS turn_count
FROM "LiteLLM_ShadowEvalAttempt" a
JOIN "LiteLLM_ShadowEvalJob" j ON j.id = a.job_id
WHERE a.job_id = ANY($1::text[]) AND a.outcome != 'error'
GROUP BY 1, 2, 3
"""


class _GradeCountRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    grp: str
    real_grade: int | None
    shadow_grade: int | None
    turn_count: int

    @property
    def grade_pair(self) -> tuple[int, int] | None:
        if self.real_grade is None or self.shadow_grade is None:
            return None
        return self.real_grade, self.shadow_grade


_GRADE_COUNT_ROWS: Final = TypeAdapter(list[_GradeCountRow])


def _rubric_slice(group: str, rows: Sequence[_GradeCountRow]) -> ShadowEvalRubricSlice:
    pairs: Final = sorted(frozenset(pair for row in rows if (pair := row.grade_pair) is not None))
    return ShadowEvalRubricSlice(
        group=group,
        graded_count=sum(row.turn_count for row in rows if row.grade_pair is not None),
        ungraded_count=sum(row.turn_count for row in rows if row.grade_pair is None),
        grade_distribution=tuple(
            ShadowEvalGradePair(
                real_grade=real_grade,
                shadow_grade=shadow_grade,
                turn_count=sum(row.turn_count for row in rows if row.grade_pair == (real_grade, shadow_grade)),
            )
            for real_grade, shadow_grade in pairs
        ),
    )


def _pct_of(numerator: int, denominator: int) -> float:
    return _pct(numerator, denominator)


def _slices(rows: Sequence[_AttemptAggRow]) -> tuple[ShadowEvalSlice, ...]:
    return tuple(
        ShadowEvalSlice(
            group=row.grp,
            turn_count=row.turn_count,
            real_win_rate_pct=_pct_of(row.real_wins, row.turn_count),
            shadow_win_rate_pct=_pct_of(row.shadow_wins, row.turn_count),
            tie_rate_pct=_pct_of(row.ties, row.turn_count),
            avg_judge_confidence=round(row.avg_confidence or 0.0, 3),
            real_spend=row.real_spend,
            shadow_spend=row.shadow_spend,
            cache_hit_turns=row.cache_hit_turns,
        )
        for row in sorted(rows, key=lambda r: r.turn_count, reverse=True)
    )


def _leg_group_id(leg: "_LegRow") -> str:
    return leg.group_id


class _LegRow(LiteLLMBaseModel):
    """One LiteLLM_ShadowEvalJob row, validated off the untyped prisma record. A row is
    one target's leg of a job; the legs of a job share group_id and identical config,
    written together by one create_many. The API's job id is the group id, so leg ids
    never leave the server (attempts reference them internally)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    group_id: str
    target_type: ShadowEvalTargetType
    target_id: str
    router_name: str
    router_names: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    direction: ShadowEvalDirection
    baseline_model: str | None = None
    skip_same_model: bool = False
    judge_model: str
    shadow_percentage: float
    max_turns: int
    max_budget: float | None = None
    created_at: datetime
    ends_at: datetime
    stopped_at: datetime | None = None
    stopped_by: str | None = None
    rubric: str | None = None
    rubric_version: int | None = None

    @property
    def arm_router_names(self) -> tuple[str, ...]:
        """The job's full router set; rows from before router_names existed hold it in
        router_name alone. The one place that reading lives on the endpoint side."""
        return self.router_names or (self.router_name,)

    @field_validator("created_at", "ends_at", "stopped_at")
    @classmethod
    def _as_aware_utc(cls, value: datetime | None) -> datetime | None:
        """The columns store naive UTC wall time (prisma's convention); prisma reads hand
        back aware datetimes while raw SQL reads hand back naive ones, so this boundary
        makes every read aware UTC before anything compares or serializes them."""
        if value is None or value.tzinfo is not None:
            return value
        return value.replace(tzinfo=timezone.utc)


_LEG_ROWS: Final = TypeAdapter(list[_LegRow])


async def _leg_attempt_counts(prisma_client: "PrismaClient", legs: Sequence[_LegRow]) -> Mapping[str, _AttemptCountRow]:
    """Each leg's attempt count and recorded spend by leg id, judged and errored alike, in
    one grouped read. They are the same figures the sampler budgets against max_turns and
    max_budget, so the derived status flips to completed exactly when sampling actually
    ends. A stamped leg's figures freeze at its stopped_at: in-flight attempts that land
    after the stamp are excluded, so they can never reclassify a leg that was stopped
    under budget as budget-spent."""
    if not legs:
        return MappingProxyType({})
    rows: Final = _ATTEMPT_COUNT_ROWS.validate_python(
        await _query_raw(prisma_client, _ATTEMPT_COUNTS_SQL, [leg.id for leg in legs]) or ()
    )
    return MappingProxyType({row.job_id: row for row in rows})


def _group_response(
    group_id: str, legs: Sequence[_LegRow], attempt_counts: Mapping[str, _AttemptCountRow]
) -> ShadowEvalJobResponse:
    """The one constructor of a job response: the caller names the group and passes that
    group's legs. Config is read off the first leg because every leg carries the same copy,
    written by one create_many. No caller may serialize a raw row (that would leak a leg id
    as the job id)."""
    first: Final = legs[0]
    return ShadowEvalJobResponse(
        job_id=group_id,
        targets=tuple(
            ShadowEvalJobTargetResponse(
                target_type=leg.target_type,
                target_id=leg.target_id,
                max_turns=leg.max_turns,
                max_budget=leg.max_budget,
                stopped_at=leg.stopped_at,
                attempt_count=stats.attempt_count if (stats := attempt_counts.get(leg.id)) else 0,
                spend=round(stats.spend, 6) if stats else 0.0,
            )
            for leg in sorted(legs, key=lambda leg: (leg.target_type, leg.target_id))
        ),
        router_names=first.arm_router_names,
        models=first.models,
        direction=first.direction,
        baseline_model=first.baseline_model,
        skip_same_model=first.skip_same_model,
        judge_model=first.judge_model,
        shadow_percentage=first.shadow_percentage,
        created_at=first.created_at,
        ends_at=first.ends_at,
        stopped_by=next((leg.stopped_by for leg in legs if leg.stopped_by is not None), None),
    )


_NO_TARGET_LABELS: Final[tuple[str | None, str | None]] = (None, None)


def _target_labels(
    key_rows: Sequence[_VerificationTokenRow],
    team_rows: Sequence[_TeamRow],
    user_rows: Sequence[_UserRow],
) -> Mapping[tuple[str, str], tuple[str | None, str | None]]:
    """Display labels by (target_type, target_id): a key's (alias, masked name), a
    team's (alias, None), a user's (email, None)."""
    return MappingProxyType(
        {
            key: value
            for key, value in chain(
                ((("key", row.token), (row.key_alias, row.key_name)) for row in key_rows),
                ((("team", row.team_id), (row.team_alias, None)) for row in team_rows),
                ((("user", row.user_id), (row.user_email, None)) for row in user_rows),
            )
        }
    )


def _target_ids_of(responses: Sequence[ShadowEvalJobResponse], target_type: ShadowEvalTargetType) -> tuple[str, ...]:
    return tuple(
        sorted(
            frozenset(
                target.target_id
                for response in responses
                for target in response.targets
                if target.target_type == target_type
            )
        )
    )


async def _with_target_labels(
    prisma_client: "PrismaClient", responses: Sequence[ShadowEvalJobResponse]
) -> tuple[ShadowEvalJobResponse, ...]:
    """Resolve every scoped target's id to a display label in one batched read per kind,
    so the UI can say whose traffic a job shadows: a key's alias and masked name, a
    team's alias, a user's email. Deleted targets resolve to None."""
    if not responses:
        return ()
    tokens: Final = _target_ids_of(responses, "key")
    team_ids: Final = _target_ids_of(responses, "team")
    user_ids: Final = _target_ids_of(responses, "user")
    key_rows: Final = (
        await _verification_tokens(prisma_client).find_many(where={"token": {"in": list(tokens)}}) if tokens else ()
    )
    team_rows: Final = (
        await _team_rows(prisma_client).find_many(where={"team_id": {"in": list(team_ids)}}) if team_ids else ()
    )
    user_rows: Final = (
        await _user_rows(prisma_client).find_many(where={"user_id": {"in": list(user_ids)}}) if user_ids else ()
    )
    labels: Final = _target_labels(key_rows or (), team_rows or (), user_rows or ())
    return tuple(
        response.model_copy(
            update={
                "targets": tuple(
                    target.model_copy(
                        update={
                            "target_alias": labels.get((target.target_type, target.target_id), _NO_TARGET_LABELS)[0],
                            "key_name": labels.get((target.target_type, target.target_id), _NO_TARGET_LABELS)[1],
                        }
                    )
                    for target in response.targets
                )
            }
        )
        for response in responses
    )


async def _job_funnel(prisma_client: "PrismaClient", leg_ids: Sequence[str]) -> _FunnelTotalsRow | None:
    """Job-level coverage counts, or None unless EVERY leg has a funnel row: a partial seed
    (one leg's insert failed) must read as unknown, not as counts missing a leg's traffic."""
    funnel_rows: Final = await _query_raw(prisma_client, _FUNNEL_TOTALS_SQL, list(leg_ids))
    counted: Final = _FunnelTotalsRow.model_validate(funnel_rows[0]) if funnel_rows else None
    return counted if counted is not None and counted.legs_with_rows == len(leg_ids) else None


async def _shadow_eval_results(
    prisma_client: "PrismaClient", legs: Sequence[_LegRow], funnel: _FunnelTotalsRow | None
) -> tuple[ShadowEvalResult | None, Mapping[tuple[str, str], ShadowEvalSlice]]:
    """One job's stratified verdicts, plus each target's own slice keyed by the
    (target_type, target_id) pair so a key, team, and user sharing an id can never
    collapse into one entry. Tier answers "where does the router do well"; the model
    stratification groups by whichever model served the real arm, so it answers "which
    of the models these targets use today would the router beat" forward, and "for the
    turns the router sent to X, did X beat the baseline" in reverse; the per-target
    slices answer "which target's traffic does the router suit". Reads are bounded by
    the job's own attempts (<= the sum of its targets' max_turns) via the job_id index."""
    leg_ids: Final = [leg.id for leg in legs]
    by_tier: Final = _ATTEMPT_AGG_ROWS.validate_python(
        await _query_raw(prisma_client, _ATTEMPT_AGG_BY_TIER_SQL, leg_ids) or ()
    )
    if not by_tier:
        return None, MappingProxyType({})
    by_model: Final = _ATTEMPT_AGG_ROWS.validate_python(
        await _query_raw(prisma_client, _ATTEMPT_AGG_BY_MODEL_SQL, leg_ids) or ()
    )
    target_by_leg: Final = MappingProxyType({leg.id: (leg.target_type, leg.target_id) for leg in legs})
    by_leg: Final = _ATTEMPT_AGG_ROWS.validate_python(
        await _query_raw(prisma_client, _ATTEMPT_AGG_BY_LEG_SQL, leg_ids) or ()
    )
    verdicts_by_target: Final[Mapping[tuple[str, str], ShadowEvalSlice]] = MappingProxyType(
        {
            target_by_leg[slice.group]: slice.model_copy(update={"group": target_by_leg[slice.group][1]})
            for slice in _slices(by_leg)
        }
    )
    by_router: Final = _ATTEMPT_AGG_ROWS.validate_python(
        await _query_raw(prisma_client, _ATTEMPT_AGG_BY_ROUTER_SQL, leg_ids) or ()
    )
    total_turns: Final = sum(r.turn_count for r in by_tier)
    result: Final = ShadowEvalResult(
        by_tier=_slices(by_tier),
        by_current_model=_slices(by_model),
        by_router=_slices(by_router),
        overall_shadow_win_rate_pct=_pct_of(sum(r.shadow_wins for r in by_tier), total_turns),
        overall_tie_rate_pct=_pct_of(sum(r.ties for r in by_tier), total_turns),
        sampled_real_spend=sum(r.real_spend for r in by_tier),
        sampled_shadow_spend=sum(r.shadow_spend for r in by_tier),
        not_sampled_count=funnel.not_sampled if funnel is not None else None,
        unjudgeable_count=funnel.unjudgeable if funnel is not None else None,
        shed_count=funnel.shed if funnel is not None else None,
        withheld_count=funnel.withheld if funnel is not None else None,
    )
    return result, verdicts_by_target


@router.post(
    "/auto_router/shadow_eval/start",
    tags=("auto router",),
    dependencies=(Depends(user_api_key_auth),),
    response_model=ShadowEvalJobResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_shadow_eval(
    data: StartShadowEvalRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ShadowEvalJobResponse:
    """
    Start a shadow eval: duplicate a sampled slice of one or more targets' live traffic
    against a second arm, judge the two responses blind, and stratify win rates by tier,
    by the model that served the real arm, and by target.

    A target is a virtual key, a team, or a user. Team and user targets match on the
    identity every request resolves to at auth time, so they cover JWT-authenticated
    traffic, which presents no virtual key; a user target samples that user's traffic
    across all their teams, whether it arrives on a JWT or a key they own. models narrows
    every target to requests for those model groups, so a user plus one model samples that
    user's traffic on that model across every key they own; it is forward-only, since a
    reverse job already samples exactly the traffic its own router served.

    A forward job answers whether the targets should adopt router_name: it samples the
    requests the router did not serve and duplicates them through it. A reverse job
    answers whether a target already on the router still gains from it: it samples the
    requests the router did serve and duplicates them against baseline_model. A target
    can hold one active job per direction, so both questions can run at once, and a
    request matching several jobs' targets (say its key and its team) is sampled by
    each, separately budgeted.

    Shadow responses are never served to users. Each target samples until its recorded
    eval spend, the shadow and judge calls' own cost, reaches max_budget dollars, the
    job's window ends, or the job is stopped, so one target running out of budget does
    not end sampling for the others; sampling changes propagate to pods within about 10
    seconds. Shadow and judge calls bill to the sampled request's own identity but are
    excluded from request counts and auto-router adoption metrics.
    """
    _require_admin_writer(user_api_key_dict, "start a shadow eval")
    return await _create_shadow_eval_job(data, user_api_key_dict, rubric=None)


async def _create_shadow_eval_job(
    data: StartShadowEvalRequest, user_api_key_dict: UserAPIKeyAuth, rubric: str | None
) -> ShadowEvalJobResponse:
    """Validate and claim a job for an authorized writer. The rubric columns are written
    only for a rubric job, so a preference-only job inserts exactly what it always did."""
    from litellm.proxy.proxy_server import llm_router, prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    unconfigured: Final = tuple(
        name
        for name in data.router_names
        if llm_router is None or not _is_configured_pre_routing_strategy(llm_router, name)
    )
    if unconfigured:
        raise HTTPException(
            status_code=400, detail=f"Not a configured auto-router: {', '.join(repr(n) for n in unconfigured)}"
        )
    token_rows: Final = (
        await _verification_tokens(prisma_client).find_many(where={"token": {"in": list(data.api_key_ids)}})
        if data.api_key_ids
        else ()
    )
    team_rows: Final = (
        await _team_rows(prisma_client).find_many(where={"team_id": {"in": list(data.team_ids)}})
        if data.team_ids
        else ()
    )
    user_rows: Final = (
        await _user_rows(prisma_client).find_many(where={"user_id": {"in": list(data.user_ids)}})
        if data.user_ids
        else ()
    )
    unknown_keys: Final = sorted(frozenset(data.api_key_ids) - frozenset(row.token for row in token_rows or ()))
    unknown_teams: Final = sorted(frozenset(data.team_ids) - frozenset(row.team_id for row in team_rows or ()))
    unknown_users: Final = sorted(frozenset(data.user_ids) - frozenset(row.user_id for row in user_rows or ()))
    unknown_parts: Final = tuple(
        part
        for part in (
            (
                f"api_key_ids not on this proxy: {', '.join(unknown_keys)}; pass each key's token hash, "
                "the value the key list and key info endpoints report"
            )
            if unknown_keys
            else None,
            f"team_ids not on this proxy: {', '.join(unknown_teams)}" if unknown_teams else None,
            f"user_ids not on this proxy: {', '.join(unknown_users)}" if unknown_users else None,
        )
        if part is not None
    )
    if unknown_parts:
        raise HTTPException(status_code=400, detail=". ".join(unknown_parts))

    # Every model check below runs once per team the job samples for, since that is the
    # identity the shadow and judge calls carry and therefore what the router selects on.
    # A user target's traffic can span teams, so it validates unscoped (None); each
    # sampled attempt still resolves the judge under its own request's team at eval time.
    team_ids: Final = tuple(
        dict.fromkeys(
            (
                *(row.team_id for row in token_rows or ()),
                *data.team_ids,
                *((None,) if data.user_ids else ()),
            )
        )
    )
    _validate_plain_model(llm_router, data.judge_model, "judge_model", team_ids)
    if data.baseline_model is not None:
        _validate_plain_model(llm_router, data.baseline_model, "baseline_model", team_ids)
    _validate_judge_is_not_a_candidate(llm_router, data, team_ids)
    _validate_model_scope(llm_router, data.models)

    requested_targets: Final[tuple[tuple[ShadowEvalTargetType, str], ...]] = (
        *(("key", key) for key in data.api_key_ids),
        *(("team", team) for team in data.team_ids),
        *(("user", user) for user in data.user_ids),
    )
    requested_by_type: Final[tuple[tuple[ShadowEvalTargetType, tuple[str, ...]], ...]] = tuple(
        (target_type, ids)
        for target_type, ids in (("key", data.api_key_ids), ("team", data.team_ids), ("user", data.user_ids))
        if ids
    )
    # A job whose window passed or whose budget ran out stopped sampling on its own,
    # but its legs still hold their slots in the per-target, per-direction partial unique
    # index until stamped; free them so a new eval can start. Sweeping both directions is
    # deliberate. Sweep and claim filter on exact (target_type, id) pairs so a team id
    # that happens to equal a key hash never matches the other kind's slot.
    for target_type, ids in requested_by_type:
        await _execute_raw(prisma_client, _SWEEP_FINISHED_JOBS_SQL, list(ids), target_type)
    claimed: Final = await _shadow_eval_jobs(prisma_client).find_many(
        where={
            "OR": [
                {"target_type": target_type, "target_id": {"in": list(ids)}} for target_type, ids in requested_by_type
            ],
            "direction": data.direction,
            "stopped_at": None,
        },
    )
    if claimed:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Already in an active {data.direction} shadow eval job: "
                + ", ".join(sorted(f"{row.target_type} {row.target_id} (job {row.group_id})" for row in claimed))
                + ". Stop it first."
            ),
        )
    now: Final = datetime.now(timezone.utc)
    group_id: Final = str(uuid4())
    ends_at: Final = now + timedelta(days=data.duration_days)
    shared_config: Final = {
        "group_id": group_id,
        # a pre-router_names pod samples router_name alone, so it must be a real arm
        "router_name": data.router_names[0],
        "router_names": list(data.router_names),
        "models": list(data.models),
        "direction": data.direction,
        "baseline_model": data.baseline_model,
        "skip_same_model": data.skip_same_model,
        "judge_model": data.judge_model,
        "shadow_percentage": data.shadow_percentage,
        "max_turns": SHADOW_EVAL_TURN_VALVE,
        "max_budget": data.max_budget,
        "created_by": user_api_key_dict.user_id,
        "created_at": now,
        "ends_at": ends_at,
        **({"rubric": rubric, "rubric_version": SHADOW_EVAL_RUBRIC_VERSION} if rubric is not None else {}),
    }
    try:
        # Leg ids are minted here rather than by the DB default so the funnel seed below
        # writes from the same values with no read-back, which a lagging read replica
        # (DATABASE_URL_READ_REPLICA) could otherwise return empty.
        leg_ids: Final = tuple(str(uuid4()) for _ in requested_targets)
        await _shadow_eval_jobs(prisma_client).create_many(
            data=[
                {
                    **shared_config,
                    "id": leg_id,
                    "target_type": target_type,
                    "target_id": target_id,
                }
                for leg_id, (target_type, target_id) in zip(leg_ids, requested_targets)
            ]
        )
    except Exception as e:
        if not _is_unique_violation(e):
            raise
        raise HTTPException(
            status_code=409,
            detail=(
                f"A requested target was claimed by another {data.direction} shadow eval job concurrently. "
                "Stop it first."
            ),
        ) from e
    # Seed a zero funnel row per leg NOW: a fully covered job never skips a request, so
    # waiting for the first skip would leave it indistinguishable from a pre-funnel job
    # (null coverage). A failed seed degrades this job to exactly that, nothing worse.
    try:
        await _shadow_eval_funnel(prisma_client).create_many(
            data=[{"job_id": leg_id} for leg_id in leg_ids],
            skip_duplicates=True,
        )
    except Exception as seed_err:  # noqa: BLE001  # coverage is advisory; the job must still start
        verbose_proxy_logger.error("shadow_eval: funnel seed failed for job %s: %s", group_id, seed_err)
    labels: Final = _target_labels(token_rows or (), team_rows or (), user_rows or ())
    return ShadowEvalJobResponse(
        job_id=group_id,
        targets=tuple(
            ShadowEvalJobTargetResponse(
                target_type=target_type,
                target_id=target_id,
                max_turns=SHADOW_EVAL_TURN_VALVE,
                max_budget=data.max_budget,
                target_alias=labels.get((target_type, target_id), _NO_TARGET_LABELS)[0],
                key_name=labels.get((target_type, target_id), _NO_TARGET_LABELS)[1],
            )
            for target_type, target_id in sorted(requested_targets)
        ),
        router_names=data.router_names,
        models=data.models,
        direction=data.direction,
        baseline_model=data.baseline_model,
        skip_same_model=data.skip_same_model,
        judge_model=data.judge_model,
        shadow_percentage=data.shadow_percentage,
        created_at=now,
        ends_at=ends_at,
    )


@router.post(
    "/auto_router/shadow_eval/rubric/start",
    tags=["auto router"],
    dependencies=(Depends(user_api_key_auth),),
    response_model=ShadowEvalRubricJobResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_shadow_eval_rubric(
    data: StartShadowEvalRubricRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ShadowEvalRubricJobResponse:
    """
    Start a shadow eval whose judge, besides picking the better response, grades each
    response from 1 (fails the rubric's criteria) to 5 (fully meets them). Everything
    else matches /auto_router/shadow_eval/start, and the job's preference results stay
    on the regular job endpoints. Read grades from
    /auto_router/shadow_eval/{job_id}/rubric_results.

    Disabled unless LITELLM_SHADOW_EVAL_RUBRIC_ENABLED=true. Each worker process reads
    its own environment, so a change applies only once every worker is redeployed or
    restarted with it. A worker without rubric support ignores the setting and samples a
    rubric job as a preference-only job, so enable it only after every API and sampling
    worker sharing the database runs a version with this route. Workers with the setting
    off neither start nor sample rubric jobs.

    Rolling back to a version without rubric support is not zero-downtime for rubric
    jobs. Before any older worker starts: apply the setting off to every upgraded worker,
    stop every running rubric job with /auto_router/shadow_eval/{job_id}/stop, and wait
    until every upgraded worker's in-flight evaluations have finished, for example by
    draining or stopping those workers. The roughly 10 second job cache expiry alone does
    not guarantee that drain.
    """
    from litellm.integrations.shadow_eval_logger import (
        SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR,
        is_shadow_eval_rubric_enabled,
    )

    _require_admin_writer(user_api_key_dict, "start a shadow eval")
    if not is_shadow_eval_rubric_enabled():
        raise HTTPException(
            status_code=400,
            detail=(
                f"Rubric shadow evals are disabled. Set {SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR}=true once every "
                "worker sharing this database supports rubric grading"
            ),
        )
    job: Final = await _create_shadow_eval_job(data, user_api_key_dict, rubric=data.rubric)
    return ShadowEvalRubricJobResponse.model_validate(
        {
            **job.model_dump(exclude={"router_name", "status"}),
            "rubric": data.rubric,
            "rubric_version": SHADOW_EVAL_RUBRIC_VERSION,
        }
    )


@router.get(
    "/auto_router/shadow_eval/{job_id}/rubric_results",
    tags=["auto router"],
    dependencies=(Depends(user_api_key_auth),),
    response_model=ShadowEvalRubricResultResponse,
)
async def get_shadow_eval_rubric_results(
    job_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ShadowEvalRubricResultResponse:
    """A rubric job's grades: graded and ungraded turn counts and the joint distribution
    of (real_grade, shadow_grade), overall and per router arm. A job started without a
    rubric is a 404 here."""
    from litellm.proxy.proxy_server import prisma_client

    _require_admin_viewer(user_api_key_dict, "view shadow evals")
    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    legs: Final = _LEG_ROWS.validate_python(
        await _shadow_eval_jobs(prisma_client).find_many(where={"group_id": job_id}) or ()
    )
    first: Final = legs[0] if legs else None
    if first is None or first.rubric is None or first.rubric_version is None:
        raise HTTPException(status_code=404, detail=f"No rubric shadow eval job {job_id}")
    rows: Final = _GRADE_COUNT_ROWS.validate_python(
        await _query_raw(prisma_client, _RUBRIC_GRADE_COUNTS_SQL, [leg.id for leg in legs]) or ()
    )
    routers: Final = sorted(frozenset((*first.arm_router_names, *(row.grp for row in rows))))
    return ShadowEvalRubricResultResponse(
        job_id=job_id,
        rubric=first.rubric,
        rubric_version=first.rubric_version,
        overall=_rubric_slice("all", rows),
        by_router=tuple(_rubric_slice(name, tuple(row for row in rows if row.grp == name)) for name in routers),
    )


@router.get(
    "/auto_router/shadow_eval",
    tags=("auto router",),
    dependencies=(Depends(user_api_key_auth),),
    response_model=list[ShadowEvalJobResponse],
)
async def list_shadow_eval_jobs(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    target_type: Annotated[
        ShadowEvalTargetType | None, Query(description="Kind of target to filter on; requires target_id")
    ] = None,
    target_id: Annotated[
        str | None, Query(description="Filter to jobs that shadow this target, alone or alongside others")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200, description="Newest jobs to return")] = 50,
) -> tuple[ShadowEvalJobResponse, ...]:
    """List shadow eval jobs, newest first, each target with its attempt count so status
    is accurate. Judged counts, spend, and results ride the detail endpoint only."""
    from litellm.proxy.proxy_server import prisma_client

    _require_admin_viewer(user_api_key_dict, "view shadow evals")
    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    filter_type: Final = target_type if isinstance(target_type, str) else None
    filter_id: Final = target_id if isinstance(target_id, str) else None
    if (filter_type is None) != (filter_id is None):
        raise HTTPException(status_code=400, detail="target_type and target_id filter together; pass both or neither")
    legs: Final = _LEG_ROWS.validate_python(
        (
            await _query_raw(prisma_client, _LIST_LEGS_BY_TARGET_SQL, limit, filter_type, filter_id)
            if filter_type and filter_id
            else await _query_raw(prisma_client, _LIST_LEGS_SQL, limit)
        )
        or ()
    )
    by_group: Final[Mapping[str, tuple[_LegRow, ...]]] = MappingProxyType(
        {group_id: tuple(group) for group_id, group in groupby(sorted(legs, key=_leg_group_id), key=_leg_group_id)}
    )
    newest_first: Final = sorted(
        by_group, key=lambda group_id: max(leg.created_at for leg in by_group[group_id]), reverse=True
    )
    counts: Final = await _leg_attempt_counts(prisma_client, legs)
    return await _with_target_labels(
        prisma_client, tuple(_group_response(group_id, by_group[group_id], counts) for group_id in newest_first)
    )


@router.get(
    "/auto_router/shadow_eval/{job_id}",
    tags=("auto router",),
    dependencies=(Depends(user_api_key_auth),),
    response_model=ShadowEvalJobResponse,
)
async def get_shadow_eval_job(
    job_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ShadowEvalJobResponse:
    """One job with derived counts, judge spend, latest error, and stratified results."""
    from litellm.proxy.proxy_server import prisma_client

    _require_admin_viewer(user_api_key_dict, "view shadow evals")
    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    legs: Final = _LEG_ROWS.validate_python(
        await _shadow_eval_jobs(prisma_client).find_many(where={"group_id": job_id}) or ()
    )
    if not legs:
        raise HTTPException(status_code=404, detail=f"No shadow eval job {job_id}")
    leg_ids: Final = [leg.id for leg in legs]
    totals: Final = _ATTEMPT_TOTALS_ROWS.validate_python(
        await _query_raw(prisma_client, _ATTEMPT_TOTALS_SQL, leg_ids) or ()
    )
    latest_error: Final = await _shadow_eval_attempts(prisma_client).find_first(
        where={"job_id": {"in": leg_ids}, "outcome": "error"},
        order={"created_at": "desc"},
    )
    labeled: Final = await _with_target_labels(
        prisma_client, (_group_response(job_id, legs, await _leg_attempt_counts(prisma_client, legs)),)
    )
    funnel: Final = await _job_funnel(prisma_client, leg_ids)
    results, verdicts_by_target = await _shadow_eval_results(prisma_client, legs, funnel)
    return labeled[0].model_copy(
        update={
            "judged_count": totals[0].judged_count if totals else 0,
            "error_count": totals[0].error_count if totals else 0,
            "judge_spend": round(totals[0].judge_spend, 6) if totals else 0.0,
            "last_error": latest_error.error if latest_error else None,
            "results": results,
            "same_model_skipped_count": funnel.same_model if funnel is not None else None,
            "targets": tuple(
                target.model_copy(update={"verdicts": verdicts_by_target.get((target.target_type, target.target_id))})
                for target in labeled[0].targets
            ),
        }
    )


@router.post(
    "/auto_router/shadow_eval/{job_id}/stop",
    tags=("auto router",),
    dependencies=(Depends(user_api_key_auth),),
    response_model=ShadowEvalJobResponse,
)
async def stop_shadow_eval_job(
    job_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ShadowEvalJobResponse:
    """Stop an active shadow eval job, every target it scopes at once. Attempts are kept;
    sampling halts within ~10s. Targets that already stopped on their own budget keep the
    stopped_at they earned. The statement is the whole state machine: it claims the job
    only while a leg still samples inside the window with no stop recorded, so a racing
    operator, a same-instant budget spend, and a repeat stop all read the same 400 with
    the status the job actually holds."""
    from litellm.proxy.proxy_server import prisma_client

    _require_admin_writer(user_api_key_dict, "stop a shadow eval")
    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    stamp: Final = datetime.now(timezone.utc)
    operator: Final = user_api_key_dict.user_id or "operator"
    claimed: Final = await _execute_raw(
        prisma_client, _STOP_JOB_SQL, job_id, operator, stamp.replace(tzinfo=None).isoformat()
    )
    legs: Final = _LEG_ROWS.validate_python(
        await _shadow_eval_jobs(prisma_client).find_many(where={"group_id": job_id}) or ()
    )
    if not legs:
        raise HTTPException(status_code=404, detail=f"No shadow eval job {job_id}")
    counts: Final = await _leg_attempt_counts(prisma_client, legs)
    current: Final = _group_response(job_id, legs, counts)
    if claimed == 0:
        raise HTTPException(status_code=400, detail=f"Job {job_id} is already {current.status}")
    labeled: Final = await _with_target_labels(prisma_client, (current,))
    return labeled[0]


_EMISSARY_UNAVAILABLE: Final = "Emissary is unavailable"
_SECRET_REFERENCE_PREFIXES: Final = ("os.environ/", "oidc/")


class _EmissaryLabel(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    providers: Mapping[str, object] = Field(default_factory=lambda: MappingProxyType({}))


class _EmissaryRouterModel(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    models: object = None


class _EmissaryRouterModelsPayload(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    default: str | None = None
    router_models: tuple[Mapping[str, object], ...]


_ParsedT = TypeVar("_ParsedT")
_EMISSARY_ROUTER_MODEL: Final = TypeAdapter(_EmissaryRouterModel)
_EMISSARY_LABEL: Final = TypeAdapter(_EmissaryLabel)
_EMISSARY_LABEL_LIST: Final = TypeAdapter(tuple[object, ...])


def _parsed_or_none(adapter: TypeAdapter[_ParsedT], value: object) -> _ParsedT | None:
    try:
        return adapter.validate_python(value)
    except ValidationError:
        return None


def _emissary_labels(models: object) -> tuple[_EmissaryLabel, ...]:
    labels: Final = (
        _parsed_or_none(_EMISSARY_LABEL, entry) for entry in _parsed_or_none(_EMISSARY_LABEL_LIST, models) or ()
    )
    return tuple(label for label in labels if label is not None)


def _provider_model(model: str) -> tuple[str, str] | None:
    try:
        resolved_model, provider, _, _ = get_llm_provider(model=model)
    except BadRequestError:
        return None
    return resolved_model, provider


def _label_groups(label: _EmissaryLabel, served: Mapping[str, frozenset[tuple[str, str]]]) -> tuple[str, ...]:
    offered: Final = frozenset(
        (model, provider) for provider, model in label.providers.items() if isinstance(model, str)
    )
    return tuple(group for group, provider_models in served.items() if provider_models & offered)


def _label_suggestions(
    labels: Sequence[_EmissaryLabel], served: Mapping[str, frozenset[tuple[str, str]]]
) -> Mapping[str, str]:
    matches: Final = ((label.name, _label_groups(label, served)) for label in labels)
    return MappingProxyType({name: groups[0] for name, groups in matches if len(groups) == 1})


def suggest_mapping(
    router_models: Sequence[Mapping[str, object]], groups: Mapping[str, Sequence[str]]
) -> Mapping[str, Mapping[str, str]]:
    """Map each router model id to {label: model group}, where the group is the only one whose
    deployments serve one of the label's provider models. A malformed router model, label or provider
    entry gets no suggestion."""
    served: Final = MappingProxyType(
        {group: frozenset(filter(None, map(_provider_model, models))) for group, models in groups.items()}
    )
    parsed: Final = (_parsed_or_none(_EMISSARY_ROUTER_MODEL, entry) for entry in router_models)
    return MappingProxyType(
        {
            router_model.id: _label_suggestions(_emissary_labels(router_model.models), served)
            for router_model in parsed
            if router_model is not None
        }
    )


def _deployment_models(llm_router: "Router", group: str) -> tuple[str, ...]:
    params: Final = tuple(
        deployment["litellm_params"] for deployment in llm_router.registry().deployments(group, source="all")
    )
    return tuple(entry["model"] for entry in params if "model" in entry)


def _is_auto_router_group(models: Sequence[str]) -> bool:
    return any(classify_strategy_router_model(model) is not None for model in models)


def _suggestible_groups(llm_router: "Router | None") -> Mapping[str, tuple[str, ...]]:
    if llm_router is None:
        return MappingProxyType({})
    served: Final = ((group, _deployment_models(llm_router, group)) for group in llm_router.registry().names())
    return MappingProxyType({group: models for group, models in served if not _is_auto_router_group(models)})


def _saved_emissary_connection(llm_router: "Router | None", model_id: str) -> tuple[str | None, str | None]:
    deployment: Final = llm_router.registry().deployment(model_id) if llm_router is not None else None
    if deployment is None or classify_strategy_router_model(deployment.litellm_params.model or "") != "emissary":
        raise HTTPException(status_code=404, detail="Emissary auto router not found")
    return deployment.litellm_params.api_key, deployment.litellm_params.api_base


async def _validate_emissary_api_base(api_base: str) -> None:
    try:
        parsed: Final = urlsplit(api_base)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid Emissary API base") from None
    has_user_info: Final = parsed.username is not None or parsed.password is not None
    if parsed.scheme not in ("http", "https") or not parsed.hostname or has_user_info:
        raise HTTPException(
            status_code=400, detail="API base must be an HTTP or HTTPS endpoint without user information"
        )
    if parsed.query or parsed.fragment:
        raise HTTPException(status_code=400, detail="API base cannot contain a query or fragment")
    try:
        await async_validate_outbound_url(api_base)
    except SSRFError:
        raise HTTPException(
            status_code=400,
            detail="API base must resolve to a public address, or its host must be in user_url_allowed_hosts",
        ) from None


async def _fetch_emissary_router_models(
    http_client: httpx.AsyncClient, connection: EmissaryConnection
) -> _EmissaryRouterModelsPayload:
    try:
        response: Final = await http_client.get(
            f"{connection.api_base}/v1/router-models",
            headers={"Authorization": f"Bearer {connection.api_key}"},
            follow_redirects=False,
        )
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail=_EMISSARY_UNAVAILABLE) from None
    if response.status_code in (401, 403):
        raise HTTPException(status_code=400, detail="Emissary rejected the API key")
    if not response.is_success:
        raise HTTPException(status_code=502, detail=_EMISSARY_UNAVAILABLE)
    try:
        return _EmissaryRouterModelsPayload.model_validate_json(response.content)
    except ValidationError:
        raise HTTPException(status_code=502, detail=_EMISSARY_UNAVAILABLE) from None


async def emissary_http_client() -> httpx.AsyncClient:
    return get_async_httpx_client(
        llm_provider=httpxSpecialProvider.PassThroughEndpoint, params={"follow_redirects": False, "timeout": 10}
    ).client


@router.post(
    "/auto_router/emissary/router_models",
    tags=["auto router"],
    dependencies=(Depends(user_api_key_auth),),
    response_model=EmissaryRouterModelsResponse,
)
async def emissary_router_models(
    data: EmissaryRouterModelsRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    http_client: Annotated[httpx.AsyncClient, Depends(emissary_http_client)],
) -> EmissaryRouterModelsResponse:
    """List Emissary's router models, with a suggested LiteLLM model group for each Emissary model label.

    Requires a proxy admin. Pass `model_id` to use a saved Emissary auto router's stored key and base, or
    `api_key` and `api_base` to try new ones. A missing base falls back to EMISSARY_API_BASE, and a missing key
    to EMISSARY_API_KEY only when no base is given. The key is never returned. A label gets a suggestion only
    when exactly one model group, auto routers aside, serves one of the provider models Emissary lists for it.
    """
    from litellm.proxy.proxy_server import llm_router

    _require_admin_writer(user_api_key_dict, "list Emissary router models")
    if data.model_id is not None and (data.api_key or data.api_base):
        raise HTTPException(status_code=400, detail="Saved credentials cannot be combined with connection overrides")
    api_key, api_base = (
        _saved_emissary_connection(llm_router, data.model_id)
        if data.model_id is not None
        else (data.api_key, data.api_base)
    )
    if any(
        value is not None and value.startswith(_SECRET_REFERENCE_PREFIXES) for value in (data.api_key, data.api_base)
    ):
        raise HTTPException(
            status_code=400, detail="Connection settings must use literal values, not secret references"
        )
    connection: Final = resolve_emissary_connection(api_key, api_base)
    if isinstance(connection, EmissaryConnectionError):
        raise HTTPException(status_code=400, detail="An Emissary API key is required")
    await _validate_emissary_api_base(connection.api_base)
    payload: Final = await _fetch_emissary_router_models(http_client, connection)
    return EmissaryRouterModelsResponse(
        default=payload.default,
        router_models=payload.router_models,
        suggested_mapping=suggest_mapping(payload.router_models, _suggestible_groups(llm_router)),
    )
