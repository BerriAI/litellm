from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from typing import Final

import pytest

import litellm
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth import budget_refusal_alert
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.spend_tracking import budget_reservation
from litellm.proxy.spend_tracking.budget_reservation import BudgetCounter
from litellm.proxy.utils import ProxyLogging
from litellm.redis.stores.spend_counters import SpendCounterStore
from litellm.types.integrations.slack_alerting import CallInfo
from litellm.types.proxy.native_budgets import BudgetRefusal
from tests.unit.proxy.spend_tracking import test_native_budgets


@dataclass(frozen=True, slots=True)
class RecordingEmailer:
    calls: asyncio.Queue[tuple[str, CallInfo]] = field(default_factory=asyncio.Queue)
    release: asyncio.Event | None = None

    async def budget_alerts(self, type: str, user_info: CallInfo) -> None:
        self.calls.put_nowait((type, user_info))
        if self.release is not None:
            await self.release.wait()
            raise RuntimeError("delivery failed")


def _tasks() -> tuple[asyncio.Task[None], ...]:
    return tuple(budget_refusal_alert._alert_tasks)  # pyright: ignore[reportPrivateUsage]  # assert background lifetime


def _logger(emailer: RecordingEmailer) -> ProxyLogging:
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    logger.alerting = ["email"]
    logger.email_logging_instance = emailer
    return logger


store: Final = test_native_budgets.store
CONFIG: Final = {"100": ["finance@example.test"]}
CALLER: Final = UserAPIKeyAuth(
    token="key",
    user_id="user",
    team_id="team",
    org_id="org",
    project_id="project",
    user_email="owner@example.test",
    spend=0,
    max_budget=500,
    metadata={"max_budget_alert_emails": CONFIG},
    team_metadata={"max_budget_alert_emails": CONFIG, "team_member_max_budget_alert_emails": CONFIG},
)


async def _reserve(
    counters: tuple[BudgetCounter, ...],
    caller: UserAPIKeyAuth,
    emailer: RecordingEmailer,
    *,
    strict: bool = False,
) -> None:
    await budget_reservation._native_budget_plan(  # pyright: ignore[reportPrivateUsage]  # drives Rust admission
        counters=counters,
        valid_token=caller,
        reservation_cost=2,
        input_token_counts={},
        input_cost=0,
        fail_closed_budget_enforcement=strict,
        proxy_logging_obj=_logger(emailer),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("hard", "unconfigured", "other_owner", "window", "estimate", "tiny"))
@pytest.mark.parametrize(
    "scope,entity_id,identity_field,alerts",
    [
        ("Key", "key", "token", ("max_budget_alert",)),
        ("Team", "team", "team_id", ("max_budget_alert", "team_budget")),
        ("User", "user", "user_id", ("user_budget",)),
        ("Organization", "org", "organization_id", ("organization_budget",)),
        ("Project", "project", "project_id", ("project_budget",)),
        ("TeamMember", "user:team", "user_id", ("max_budget_alert",)),
        ("Tag", "tag", "tag", ()),
        ("EndUser", "end-user", "user_id", ()),
        ("Model access group", "group", "model_access_group", ()),
        ("customer_org", "customer", "organization_id", ()),
        ("Unknown", "unknown", "token", ()),
    ],
)
async def test_refusal_uses_exact_counter_and_existing_recipient_policy(
    store: SpendCounterStore,
    mode: str,
    scope: str,
    entity_id: str,
    identity_field: str,
    alerts: tuple[str, ...],
) -> None:
    cap: Final = 1e-7 if mode == "tiny" else 10.0
    spend: Final = cap - (5e-13 if mode == "tiny" else 0.5 if mode == "estimate" else 0)
    other_id: Final = "other:team" if scope == "TeamMember" else "other"
    refused_id: Final = other_id if mode == "other_owner" else entity_id
    prefix: Final = {"Organization": "org", "TeamMember": "team_member"}.get(scope, scope.lower()) if alerts else "key"
    key: Final = f"spend:{prefix}:{refused_id}"
    overall: Final = BudgetCounter(key, cap, 0, scope, refused_id)
    window: Final = replace(overall, counter_key=f"{key}:window:1d", window_duration="1d")
    store.set_local(overall.counter_key, 0 if mode == "window" else spend)
    store.set_local(window.counter_key, spend if mode == "window" else 0)
    caller: Final = (
        CALLER.model_copy(update={"metadata": {}, "team_metadata": {}}) if mode == "unconfigured" else CALLER
    )
    emailer: Final = RecordingEmailer()
    with pytest.raises(litellm.BudgetExceededError) as denial:
        await _reserve((overall, window), caller, emailer, strict=mode == "estimate")
    await asyncio.gather(*_tasks())
    unconfigured: Final = {"Key": ("token_budget",), "Team": ("team_budget",), "TeamMember": ()}
    expected: Final = {
        "window": (),
        "estimate": (),
        "unconfigured": unconfigured.get(scope, alerts),
        "other_owner": unconfigured.get(scope, alerts),
    }.get(mode, alerts)
    receipts: Final = tuple(emailer.calls.get_nowait() for _ in range(emailer.calls.qsize()))
    assert tuple(sorted(kind for kind, _ in receipts)) == expected
    for kind, info in receipts:
        assert (info.spend, info.max_budget, getattr(info, identity_field)) == (
            cap,
            cap,
            "user" if scope == "TeamMember" else refused_id,
        )
        assert info.max_budget_alert_emails == (CONFIG if kind == "max_budget_alert" else None)
        assert info.event_group is not None and info.event_group.value == (
            "team_member" if scope == "TeamMember" else scope.lower()
        )
        assert info.user_email == (CALLER.user_email if scope in ("Key", "User", "TeamMember") else None)
    assert denial.value.max_budget == cap
    assert store.get_local(overall.counter_key) == pytest.approx(0 if mode == "window" else spend)
    assert (caller.spend, caller.max_budget) == (0, 500)
    assert not _tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope,key,entity",
    [
        ("Key", "spend:key:key", "key"),
        ("Team", "spend:team:team", "team"),
        ("TeamMember", "spend:team_member:user:team", "user:team"),
    ],
)
async def test_background_alert_failure_preserves_denial_and_releases_task(
    store: SpendCounterStore,
    caplog: pytest.LogCaptureFixture,
    scope: str,
    key: str,
    entity: str,
) -> None:
    store.set_local(key, 10)
    release: Final = asyncio.Event()
    emailer: Final = RecordingEmailer(release=release)
    with pytest.raises(litellm.BudgetExceededError):
        await _reserve((BudgetCounter(key, 10, 0, scope, entity),), CALLER, emailer)
    pending: Final = _tasks()
    await asyncio.wait_for(emailer.calls.get(), timeout=5)
    assert pending and not any(task.done() for task in pending)
    release.set()
    await asyncio.gather(*pending, return_exceptions=True)
    assert "Budget alert dispatch failed (RuntimeError)" in caplog.text
    assert not _tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize("refused_key", ("missing", "spend:team_member:other:team", "spend:team_member:user:other"))
async def test_refusal_does_not_guess_the_counter_or_team_member_context(refused_key: str) -> None:
    emailer: Final = RecordingEmailer()
    budget_refusal_alert.alert_budget_refusal(
        BudgetRefusal(counter_key=refused_key, observed_spend=10, estimate_only=False),
        counters=(BudgetCounter("spend:team_member:other:team", 10, 0, "TeamMember", "other:team"),),
        valid_token=CALLER,
        proxy_logging_obj=_logger(emailer),
    )
    await asyncio.gather(*_tasks())
    assert emailer.calls.empty()
