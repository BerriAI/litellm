"""The budget checks the key path runs inside authentication on main, which the Python auth host still decides
for gateway-auth-core: whether the request is free, the team member budget, the key's budgets and alerts, the
per-model key and user budgets, and the proxy budget alert. The core only decides when each one runs.

TODO: moves to gateway-auth-core one check at a time, as W2 of the auth migration.

Blocked on:
- the spend counters and budget alerts are Python-owned
- the model budget fallback rewrites the request body through the router
- per-model spend lives in `PROXY_VirtualKeyModelMaxBudgetLimiter`
- request pricing, which decides a free request, is read from the router

After the move:
- each check becomes a spend read and a comparison in the core, and this module keeps only the reads and
  alerts"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final

from fastapi import Request
from pydantic import TypeAdapter

import litellm
from litellm._internal_context import with_service_target
from litellm.constants import AUTH_OBJECTS_TARGET
from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.litellm_core_utils.dd_tracing import tracer
from litellm.models.team_membership import LiteLLM_TeamMembership
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import (
    request_skips_budget_checks,
    team_member_max_budget_alert_check,
    virtual_key_max_budget_alert_check,
    virtual_key_max_budget_check,
    virtual_key_soft_budget_check,
)
from litellm.proxy.auth.auth_utils import (
    request_dispatched_to_pass_through_endpoint,
    request_dispatched_to_provider_pass_through,
)
from litellm.proxy.auth.host.facts import with_owner
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import (
    budget_served_model,
    check_key_model_budget_with_fallback,
    check_user_model_budget,
    enforce_user_model_budget,
    fetch_global_spend_with_event_coordination,
    get_model_from_request_context,
)
from litellm.proxy.common_utils.model_listing_utils import resolve_claude_picker_model
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_lookup_gate import bounded_db_lookup
from litellm.proxy.spend_tracking.native_budgets import native_budget_decision
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.spend_counters import team_member_counter
from litellm.repositories.team_membership_repository import TeamMembershipRepository
from litellm.types.integrations.slack_alerting import CallInfo, Litellm_EntityType
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_MODEL_MAX_BUDGET: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)

if TYPE_CHECKING:
    from litellm.proxy.hooks.model_max_budget_limiter import PROXY_VirtualKeyModelMaxBudgetLimiter
    from litellm.proxy.utils import PrismaClient, ProxyLogging
    from litellm.router import Router


def _budget_model_names(model: str | Sequence[str] | None) -> Sequence[str]:
    if model is None:
        return ()
    if isinstance(model, str):
        return (model,)
    return model


@dataclass(frozen=True, slots=True)
class BudgetChecks:
    """Each check raises `litellm.BudgetExceededError` for the first budget the request is over."""

    request: Request
    request_data: dict[str, object]  # mutable-ok: the model budget fallback rewrites the request body
    route: str
    prisma_client: PrismaClient | None
    user_api_key_cache: UserApiKeyCache
    proxy_logging_obj: ProxyLogging
    llm_router: Router | None
    llm_model_list: Sequence[object] | None
    model_max_budget_limiter: PROXY_VirtualKeyModelMaxBudgetLimiter

    def _requested_model(self, team_id: str | None) -> str | list[str] | None:
        return get_model_from_request_context(
            request_data=self.request_data,
            route=self.route,
            request=self.request,
            llm_router=self.llm_router,
            team_id=team_id,
        )

    def _resolve_picker_model(
        self,
        model: str | Sequence[str] | None,
        *,
        team_id: str | None,
        alias_maps: tuple[object, ...] = (),
    ) -> str | Sequence[str] | None:
        if request_dispatched_to_pass_through_endpoint(self.request) or request_dispatched_to_provider_pass_through(
            self.request
        ):
            return model
        if isinstance(model, str):
            return resolve_claude_picker_model(
                model,
                route=self.route,
                team_id=team_id,
                llm_router=self.llm_router,
                alias_maps=alias_maps,
            )
        if isinstance(model, Sequence):
            return [
                resolve_claude_picker_model(
                    item,
                    route=self.route,
                    team_id=team_id,
                    llm_router=self.llm_router,
                    alias_maps=alias_maps,
                )
                for item in model
            ]
        return model

    def _skips_budget_checks_for(self, model: str | Sequence[str] | None) -> bool:
        return request_skips_budget_checks(
            route=self.route,
            model=model,
            llm_router=self.llm_router,
            request_body=self.request_data,
            http_method=RouteChecks.get_request_method(self.request),
        )

    def _resolved_key_model(self, token: UserAPIKeyAuth) -> str | Sequence[str] | None:
        alias_maps: Final[tuple[object, ...]] = tuple(
            m for m in (attribute_or_none(token, "aliases"), attribute_or_none(token, "team_model_aliases")) if m
        )
        return self._resolve_picker_model(
            self._requested_model(token.team_id), team_id=token.team_id, alias_maps=alias_maps
        )

    async def _key_skips_budget_checks(self, token: UserAPIKeyAuth) -> bool:
        return self._skips_budget_checks_for(
            await budget_served_model(
                self._resolved_key_model(token), self.request_data, self.request, self.llm_router, token
            )
        )

    def _request_models(self, token: UserAPIKeyAuth) -> Sequence[str]:
        return _budget_model_names(self._resolved_key_model(token))

    @with_service_target(AUTH_OBJECTS_TARGET)
    async def _team_membership(
        self, prisma_client: PrismaClient, user_id: str, team_id: str
    ) -> LiteLLM_TeamMembership | None:
        cache_key: Final = AuthObject.team_membership(team_id=team_id, user_id=user_id)
        cached: Final = await self.user_api_key_cache.async_get_cache(key=cache_key, model_type=LiteLLM_TeamMembership)
        if cached is not None:
            return cached
        membership: Final = await bounded_db_lookup(
            TeamMembershipRepository(prisma_client).find_with_budget(user_id, team_id), name="team_membership"
        )
        if membership is None:
            return None
        await self.user_api_key_cache.async_set_cache(
            key=cache_key, value=membership, model_type=LiteLLM_TeamMembership, ttl=5
        )
        return membership

    async def key_skips_budget_checks(self, token: UserAPIKeyAuth) -> bool:
        return await self._key_skips_budget_checks(token)

    async def team_member_budget(self, token: UserAPIKeyAuth, owner: LiteLLM_UserTable | None) -> None:
        """The key owner's spend in the key's team against the membership's budget, with an unexpired temporary
        increase applied. Only the request it refuses sends the alert, since `common_checks` sends it otherwise."""
        user_id: Final = token.user_id
        team_id: Final = token.team_id
        if token.team_member_spend is None or self.prisma_client is None or user_id is None or team_id is None:
            return
        membership: Final = await self._team_membership(self.prisma_client, user_id, team_id)
        if membership is None or membership.litellm_budget_table is None:
            return
        max_budget: Final = membership.effective_budget_with_rollover(now=datetime.now(timezone.utc))
        if max_budget is None or max_budget <= 0:
            return
        from litellm.proxy.proxy_server import get_current_spend  # noqa: PLC0415  # proxy global

        spend: Final = await get_current_spend(
            counter_key=team_member_counter(user_id, team_id),
            fallback_spend=token.team_member_spend,
            max_budget=max_budget,
        )
        native: Final = native_budget_decision(
            {
                "check": "team_member_positive",
                "spend": spend,
                "max_budget": max_budget,
                "user_id": user_id,
                "team_id": team_id,
            }
        )
        if not native.refused:
            return
        team_member_max_budget_alert_check(
            team_id=team_id,
            team_alias=token.team_alias,
            team_metadata=token.team_metadata,
            organization_id=token.org_id,
            user_id=user_id,
            user_email=owner.user_email if owner is not None else None,
            proxy_logging_obj=self.proxy_logging_obj,
            spend=spend,
            max_budget=max_budget,
        )
        raise native.error()

    async def key_budgets(
        self, key: UserAPIKeyAuth, owner: LiteLLM_UserTable | None, runs_inference_checks: bool
    ) -> None:
        """The max budget alert, the max budget on LLM routes, the soft budget, then the per-model budgets. An
        over-budget key that opted into throttling is throttled on `key` instead of refused."""
        if runs_inference_checks:
            await virtual_key_max_budget_check(
                valid_token=key, proxy_logging_obj=self.proxy_logging_obj, user_obj=owner
            )
        else:
            await virtual_key_max_budget_alert_check(
                valid_token=key, proxy_logging_obj=self.proxy_logging_obj, user_obj=owner
            )
        await virtual_key_soft_budget_check(valid_token=key, proxy_logging_obj=self.proxy_logging_obj, user_obj=owner)
        await self.key_model_budgets(key, owner)

    async def key_model_budgets(self, key: UserAPIKeyAuth, owner: LiteLLM_UserTable | None) -> None:
        """The key's per-model budgets with the router's model fallback, then its owner's per-model budget."""
        token: Final = with_owner(key, owner)
        models: Final = self._request_models(token)
        if token.model_max_budget and self.prisma_client is not None and models and token.token is not None:
            for model_name in models:
                await check_key_model_budget_with_fallback(
                    valid_token=token,
                    model_max_budget_limiter=self.model_max_budget_limiter,
                    model_name=model_name,
                    request_data=self.request_data,
                    request=self.request,
                    llm_model_list=self.llm_model_list,
                    llm_router=self.llm_router,
                )
            await self._user_model(token, self._request_models(token))
            return
        await self._user_model(token, models)

    async def jwt_user_model(
        self,
        user: LiteLLM_UserTable,
        user_id: str,
        team_id: str | None,
        *,
        alias_maps: tuple[object, ...] = (),
    ) -> None:
        """The per-model budget of the user a JWT acts as, under the same zero-cost model skip as the key path."""
        model: Final = self._resolve_picker_model(
            self._requested_model(team_id), team_id=team_id, alias_maps=alias_maps
        )
        if self._skips_budget_checks_for(model):
            return
        await enforce_user_model_budget(
            user_id=user_id,
            user_model_max_budget=_MODEL_MAX_BUDGET.validate_python(attribute_or_none(user, "model_max_budget")),
            team_id=team_id,
            model_max_budget_limiter=self.model_max_budget_limiter,
            models=_budget_model_names(model),
        )

    async def _user_model(self, token: UserAPIKeyAuth, models: Sequence[str]) -> None:
        await check_user_model_budget(
            valid_token=token, model_max_budget_limiter=self.model_max_budget_limiter, models=models
        )


async def proxy_budget_alert(
    token: UserAPIKeyAuth,
    *,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    litellm_proxy_admin_name: str,
) -> None:
    with tracer.trace("litellm.proxy.auth.get_global_proxy_spend"):
        spend: Final = await fetch_global_spend_with_event_coordination(
            cache_key=AuthObject.global_proxy_spend(),
            user_api_key_cache=user_api_key_cache,
            prisma_client=prisma_client,
        )
    if spend is None:
        return
    call_info: Final = CallInfo(
        token=token.token,
        spend=spend,
        max_budget=litellm.max_budget,
        user_id=litellm_proxy_admin_name,
        team_id=token.team_id,
        event_group=Litellm_EntityType.PROXY,
    )
    _ = asyncio.create_task(proxy_logging_obj.budget_alerts(type="proxy_budget", user_info=call_info))
