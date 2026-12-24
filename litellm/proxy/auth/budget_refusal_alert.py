from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth
from litellm.redis.stores.spend_counters import team_member_counter
from litellm.types.integrations.slack_alerting import CallInfo, Litellm_EntityType
from litellm.types.proxy.native_budgets import BudgetRefusal

if TYPE_CHECKING:
    from litellm.proxy.spend_tracking.budget_reservation import BudgetCounter
    from litellm.proxy.utils import ProxyLogging


_AlertType: TypeAlias = Literal["token_budget", "team_budget", "user_budget", "organization_budget", "project_budget"]
_alert_tasks: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: keep background deliveries alive until completion


def _policy(entity_type: str) -> tuple[_AlertType, Litellm_EntityType] | None:
    match entity_type:
        case "Key":
            return "token_budget", Litellm_EntityType.KEY
        case "Team":
            return "team_budget", Litellm_EntityType.TEAM
        case "User":
            return "user_budget", Litellm_EntityType.USER
        case "Organization":
            return "organization_budget", Litellm_EntityType.ORGANIZATION
        case "Project":
            return "project_budget", Litellm_EntityType.PROJECT
        case _:
            return None


def _alert_done(task: asyncio.Task[None]) -> None:
    _alert_tasks.discard(task)
    if task.cancelled():
        return
    error: Final = task.exception()
    if error is not None:
        verbose_proxy_logger.warning("Budget refusal alert delivery failed (%s)", type(error).__name__)


def _retain_alert(task: asyncio.Task[None] | None) -> None:
    if task is not None:
        _alert_tasks.add(task)
        task.add_done_callback(_alert_done)


async def _alert_key_refusal(
    valid_token: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
    call_info: CallInfo,
) -> None:
    from litellm.proxy.auth.auth_checks import virtual_key_max_budget_alert_check

    task: Final = await virtual_key_max_budget_alert_check(
        valid_token=valid_token,
        proxy_logging_obj=proxy_logging_obj,
        user_email=valid_token.user_email,
    )
    if task is not None:
        await task
        return
    await proxy_logging_obj.budget_alerts(type="token_budget", user_info=call_info)


def alert_budget_refusal(
    refusal: BudgetRefusal,
    *,
    counters: Sequence[BudgetCounter],
    valid_token: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
) -> None:
    counter: Final = next((counter for counter in counters if counter.counter_key == refusal.counter_key), None)
    if counter is None or counter.window_duration is not None:
        return
    if refusal.estimate_only:
        return
    # Rust's hard refusal includes epsilon-tolerant equality; normalize only alert spend for its exact classifier.
    alert_spend: Final = max(refusal.observed_spend, counter.max_budget)
    if counter.entity_type == "TeamMember":
        if (
            valid_token.team_id is None
            or valid_token.user_id is None
            or counter.counter_key != team_member_counter(valid_token.user_id, valid_token.team_id)
        ):
            return
        from litellm.proxy.auth.auth_checks import team_member_max_budget_alert_check

        _retain_alert(
            team_member_max_budget_alert_check(
                team_id=valid_token.team_id,
                team_alias=valid_token.team_alias,
                team_metadata=as_str_mapping(valid_token.team_metadata),
                organization_id=valid_token.org_id,
                user_id=valid_token.user_id,
                user_email=valid_token.user_email,
                proxy_logging_obj=proxy_logging_obj,
                spend=alert_spend,
                max_budget=counter.max_budget,
            )
        )
        return
    policy: Final = _policy(counter.entity_type)
    if policy is None:
        return
    alert_type, event_group = policy
    call_info: Final = CallInfo(
        spend=alert_spend,
        max_budget=counter.max_budget,
        token=counter.entity_id if event_group == Litellm_EntityType.KEY else valid_token.token,
        user_id=counter.entity_id if event_group == Litellm_EntityType.USER else valid_token.user_id,
        team_id=counter.entity_id if event_group == Litellm_EntityType.TEAM else valid_token.team_id,
        team_alias=valid_token.team_alias
        if event_group == Litellm_EntityType.TEAM and counter.entity_id == valid_token.team_id
        else None,
        organization_id=counter.entity_id if event_group == Litellm_EntityType.ORGANIZATION else valid_token.org_id,
        project_id=counter.entity_id if event_group == Litellm_EntityType.PROJECT else valid_token.project_id,
        user_email=valid_token.user_email if event_group in (Litellm_EntityType.KEY, Litellm_EntityType.USER) else None,
        key_alias=valid_token.key_alias,
        event_group=event_group,
    )
    if event_group == Litellm_EntityType.KEY and counter.entity_id == valid_token.token:
        _retain_alert(
            asyncio.create_task(
                _alert_key_refusal(
                    valid_token.model_copy(update={"spend": alert_spend, "max_budget": counter.max_budget}),
                    proxy_logging_obj,
                    call_info,
                )
            )
        )
        return
    if event_group == Litellm_EntityType.TEAM and counter.entity_id == valid_token.team_id:
        from litellm.proxy.auth.auth_checks import team_max_budget_alert_check

        _retain_alert(
            team_max_budget_alert_check(
                team_id=counter.entity_id,
                team_alias=valid_token.team_alias,
                team_metadata=as_str_mapping(valid_token.team_metadata),
                max_budget=counter.max_budget,
                proxy_logging_obj=proxy_logging_obj,
                spend=alert_spend,
            )
        )
    _retain_alert(asyncio.create_task(proxy_logging_obj.budget_alerts(type=alert_type, user_info=call_info)))
