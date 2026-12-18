"""
Enforce the caller's budget against router fallback targets.

Budget is checked once, during auth, against the *requested* model group. A zero-cost group takes
`_is_model_cost_zero`'s bypass and waives every budget check; the router then picks a fallback
target after auth, through `router_rust.core._Driver.allow_fallback`, which must re-check budget on the group that
actually bills. So a free model with a paid fallback spends without a gate.

This predicate is injected into the router to re-check budget for each fallback target before it is
attempted, mirroring `fallback_model_access.py`. It deliberately leaves the primary attempt alone:
a zero-cost model is never blocked by budget, and only the paid fallback is refused. On by default;
set `general_settings.enforce_fallback_budget: false` to restore the unguarded behaviour.

Scope: the key's and the user's `max_budget`, the team member's overall budget (`max_budget_in_team`), plus
the team member's, organization's, project's, and tags' per-model caps. Not covered yet, and each needs
a read-only evaluation path before it can be: team overall, end-user, org, global and other per-model budgets,
whose auth-path functions enforce rather than report (they raise), so reusing them would fire threshold alerts
and take spend reservations for a target that is then skipped; and the key's rolling `budget_limits` windows,
whose accumulated spend lives only in per-window counters (`spend:key:{token}:window:{budget_duration}`), so
enforcing them means more counter reads on the fallback path rather than reusing state auth already loaded.

Two known limitations of that narrow scope, both shared with `fallback_model_access.py`:

* This reads the spend counter, it does not reserve against it. Requests already in flight all
  observe the same pre-billing figure, so a cap can be crossed by roughly the number of concurrent
  fallbacks times their cost. Auth-time enforcement avoids this by pre-filling the counter through
  `reserve_budget_for_request`, which the zero-cost bypass skips. Turning the soft cap into a hard
  one means reserving per fallback attempt and reconciling on completion.
* A request that reaches the router without `metadata["user_api_key_auth"]` is not restricted.
  Only `add_litellm_data_to_request` populates that key, so endpoints that assemble metadata by
  hand (for example `/queue/chat/completions`) fall through as unauthenticated.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (  # noqa: F401  # legacy module exports
    _is_model_cost_zero,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    is_model_cost_zero,  # pyright: ignore[reportPrivateUsage]  # the zero-cost predicate the auth-time budget checks use; no public equivalent
)
from litellm.redis.stores.spend_counters import (
    key_counter,
    team_member_counter,
    user_counter,
)
from litellm.router_api import RegistryReader, RoutingContext
from litellm.types.llms.base import LiteLLMBaseModel


class _RequestMetadata(LiteLLMBaseModel):
    user_api_key_auth: UserAPIKeyAuth | None = None


class _FallbackBudgetSettings(LiteLLMBaseModel):
    enforce_fallback_budget: bool = True


class _TeamMemberModelBudgetLimiter(Protocol):
    async def is_team_member_within_model_budget(
        self,
        user_id: str,
        team_id: str,
        team_member_model_max_budget: Mapping[str, object],
        model: str,
    ) -> bool: ...


class _ScopeModelBudgetLimiter(Protocol):
    async def is_organization_within_model_budget(
        self,
        organization_id: str,
        organization_model_max_budget: Mapping[str, object],
        model: str,
        team_id: str | None = None,
    ) -> bool: ...

    async def is_project_within_model_budget(
        self,
        project_id: str,
        project_model_max_budget: Mapping[str, object],
        model: str,
        team_id: str | None = None,
    ) -> bool: ...

    async def is_tag_within_model_budget(
        self,
        tag: str,
        tag_model_max_budget: Mapping[str, object],
        model: str,
        team_id: str | None = None,
    ) -> bool: ...


async def _scopes_within_model_budget(
    limiter: _ScopeModelBudgetLimiter, valid_token: UserAPIKeyAuth, model: str
) -> bool:
    try:
        for organization_id, organization_budget in (valid_token.organization_model_max_budgets or {}).items():
            await limiter.is_organization_within_model_budget(
                organization_id=organization_id,
                organization_model_max_budget=organization_budget,
                model=model,
                team_id=valid_token.team_id,
            )
        for project_id, project_budget in (valid_token.project_model_max_budgets or {}).items():
            await limiter.is_project_within_model_budget(
                project_id=project_id,
                project_model_max_budget=project_budget,
                model=model,
                team_id=valid_token.team_id,
            )
        for tag, tag_budget in (valid_token.tag_model_max_budgets or {}).items():
            await limiter.is_tag_within_model_budget(
                tag=tag, tag_model_max_budget=tag_budget, model=model, team_id=valid_token.team_id
            )
    except litellm.BudgetExceededError:
        return False
    return True


def _token_in_metadata(metadata: object) -> UserAPIKeyAuth | None:
    try:
        return _RequestMetadata.model_validate(metadata).user_api_key_auth
    except ValidationError:
        return None


def _user_api_key_auth_from_request(request_kwargs: Mapping[str, object]) -> UserAPIKeyAuth | None:
    return next(
        (
            token
            for field in ("metadata", "litellm_metadata")
            if (token := _token_in_metadata(request_kwargs.get(field))) is not None
        ),
        None,
    )


def _enforced_by_general_settings() -> bool:
    from litellm.proxy.proxy_server import general_settings

    return _FallbackBudgetSettings.model_validate(general_settings).enforce_fallback_budget


def _applies_user_budget_to_team_keys() -> bool:
    from litellm.proxy.proxy_server import general_settings

    return general_settings.get("apply_user_budget_to_team_keys") is True


async def _counter_spend(counter_key: str, fallback_spend: float, max_budget: float) -> float:
    """
    Read a spend counter the same way the auth-time budget checks do.

    `max_budget` is not advisory: it makes `get_current_spend` re-check the counter against the
    authoritative recorded spend before admitting. A counter restored from an older Redis snapshot
    reads as a hit rather than a clean miss, so without this the reseed path never runs and a
    stale-low counter would keep admitting paid fallbacks past the cap.
    """
    from litellm.proxy.proxy_server import get_current_spend

    return await get_current_spend(
        counter_key=counter_key,
        fallback_spend=fallback_spend,
        max_budget=max_budget,
    )


async def is_token_within_budget_for_model(
    *,
    model: str,
    valid_token: UserAPIKeyAuth,
    llm_router: RegistryReader,
    team_member_model_budget_limiter: _TeamMemberModelBudgetLimiter | None = None,
    scope_model_budget_limiter: _ScopeModelBudgetLimiter | None = None,
) -> bool:
    """
    True when the key and the user behind it can still pay for `model`.

    A zero-cost fallback target is always allowed: refusing it would deny a request on spend some
    other model accrued, which is the same reasoning behind the auth-time bypass.
    """
    if is_model_cost_zero(model=model, llm_router=llm_router):
        return True

    key_budget: Final = valid_token.max_budget
    if key_budget is not None and valid_token.token is not None:
        key_spend: Final = await _counter_spend(
            counter_key=key_counter(valid_token.token),
            fallback_spend=valid_token.spend or 0.0,
            max_budget=key_budget,
        )
        if key_spend >= key_budget:
            return False

    # Mirrors `_PROXY_MaxBudgetLimiter`: a team key does not carry the key owner's personal budget
    # unless the proxy opts in, so the personal cap must not gate the fallback either.
    user_budget: Final = valid_token.user_max_budget
    if (
        user_budget is not None
        and valid_token.user_id is not None
        and (valid_token.team_id is None or _applies_user_budget_to_team_keys())
    ):
        user_spend: Final = await _counter_spend(
            counter_key=user_counter(valid_token.user_id),
            fallback_spend=valid_token.user_spend or 0.0,
            max_budget=user_budget,
        )
        if user_spend >= user_budget:
            return False

    member_team_budget: Final = getattr(valid_token, "max_budget_in_team", None)
    team_member_budget: Final = (
        member_team_budget if member_team_budget is not None else getattr(valid_token, "team_member_max_budget", None)
    )
    if team_member_budget is not None and valid_token.user_id is not None and valid_token.team_id is not None:
        team_member_spend: Final = await _counter_spend(
            counter_key=team_member_counter(valid_token.user_id, valid_token.team_id),
            fallback_spend=valid_token.team_member_spend or 0.0,
            max_budget=team_member_budget,
        )
        if team_member_spend >= team_member_budget:
            return False

    team_member_model_max_budget: Final = valid_token.team_member_model_max_budget
    if (
        team_member_model_budget_limiter is not None
        and team_member_model_max_budget
        and isinstance(valid_token.user_id, str)
        and isinstance(valid_token.team_id, str)
    ):
        try:
            await team_member_model_budget_limiter.is_team_member_within_model_budget(
                user_id=valid_token.user_id,
                team_id=valid_token.team_id,
                team_member_model_max_budget=team_member_model_max_budget,
                model=model,
            )
        except litellm.BudgetExceededError:
            return False

    return scope_model_budget_limiter is None or await _scopes_within_model_budget(
        scope_model_budget_limiter, valid_token, model
    )


@dataclass(frozen=True, slots=True)
class RouterFallbackBudgetCheck:
    """
    `FallbackBudgetCheck` for the proxy's router: while `is_enforced()` is true, a paid fallback
    target is attempted only when the caller is still within budget. Requests that carry no key
    (for example internal health checks) are not restricted.
    """

    is_enforced: Callable[[], bool]
    team_member_model_budget_limiter: _TeamMemberModelBudgetLimiter | None = None
    scope_model_budget_limiter: _ScopeModelBudgetLimiter | None = None

    async def __call__(self, *, model: str, request_kwargs: Mapping[str, object], ctx: RoutingContext) -> bool:
        if not self.is_enforced():
            return True
        valid_token: Final = _user_api_key_auth_from_request(request_kwargs)
        if valid_token is None:
            return True
        budget_models: Final = tuple(dict.fromkeys((model, ctx.registry().resolve(model))))
        for budget_model in budget_models:
            try:
                if not await is_token_within_budget_for_model(
                    model=budget_model,
                    valid_token=valid_token,
                    llm_router=ctx,
                    team_member_model_budget_limiter=self.team_member_model_budget_limiter,
                    scope_model_budget_limiter=self.scope_model_budget_limiter,
                ):
                    return False
            except Exception as e:  # noqa: BLE001  # fail closed: a spend lookup failure must not bill the caller
                verbose_proxy_logger.warning("Skipping fallback to model=%s: budget lookup failed: %s", model, e)
                return False
        return True


router_fallback_budget_check: Final = RouterFallbackBudgetCheck(is_enforced=_enforced_by_general_settings)
