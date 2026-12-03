from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import httpx
import pytest

import litellm
from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy import proxy_server
from litellm.proxy._types import AlertType, UserAPIKeyAuth
from litellm.proxy.auth import auth_checks, budget_refusal_alert
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.spend_tracking import budget_reservation, native_budgets
from litellm.proxy.spend_tracking.budget_reservation import BudgetCounter
from litellm.proxy.utils import ProxyLogging
from litellm.redis.stores.connection import connect
from litellm.redis.stores.spend_counters import SpendCounterStore, team_member_counter
from litellm.types.integrations.slack_alerting import CallInfo, Litellm_EntityType, WebhookEvent
from litellm.types.proxy.native_budgets import BudgetRefusal


@dataclass(frozen=True, slots=True)
class RecordingEmailer:
    calls: asyncio.Queue[tuple[str, CallInfo]] = field(default_factory=asyncio.Queue)
    release: asyncio.Event | None = None
    failure: RuntimeError | None = None

    async def budget_alerts(self, type: str, user_info: CallInfo) -> None:
        self.calls.put_nowait((type, user_info))
        if self.release is not None:
            await self.release.wait()
        if self.failure is not None:
            raise self.failure


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Iterator[SpendCounterStore]:
    spend: Final = SpendCounterStore(connect(None).spend_counters())
    monkeypatch.setattr(proxy_server, "spend_counter_store", spend)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    yield spend
    native_budgets._engine.clear()  # pyright: ignore[reportPrivateUsage]  # each case owns its in-process store


@pytest.fixture
def caller() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        token="caller-token",
        user_id="caller-user",
        user_email="owner@example.test",
        team_id="caller-team",
        team_alias="Caller team",
        org_id="caller-org",
        project_id="caller-project",
        key_alias="Caller key",
    )


def _logger(emailer: RecordingEmailer) -> ProxyLogging:
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    logger.alerting = ["email"]
    logger.email_logging_instance = emailer
    return logger


def _tasks() -> tuple[asyncio.Task[None], ...]:
    return tuple(budget_refusal_alert._alert_tasks)  # pyright: ignore[reportPrivateUsage]  # verify delivery lifetime


async def _reserve(
    counters: Sequence[BudgetCounter],
    caller: UserAPIKeyAuth,
    logger: ProxyLogging,
    *,
    fail_closed: bool = False,
    reservation_cost: float = 2.0,
) -> None:
    await budget_reservation._native_budget_plan(  # pyright: ignore[reportPrivateUsage]  # exercise the reservation-to-Rust boundary
        counters=counters,
        valid_token=caller,
        reservation_cost=reservation_cost,
        input_token_counts={},
        input_cost=0.0,
        fail_closed_budget_enforcement=fail_closed,
        proxy_logging_obj=logger,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entity_type,counter_key,alert_type,event_group",
    (
        ("Key", "spend:key:refused", "token_budget", Litellm_EntityType.KEY),
        ("Team", "spend:team:refused", "team_budget", Litellm_EntityType.TEAM),
        ("User", "spend:user:refused", "user_budget", Litellm_EntityType.USER),
        ("Organization", "spend:org:refused", "organization_budget", Litellm_EntityType.ORGANIZATION),
        ("Project", "spend:project:refused", "project_budget", Litellm_EntityType.PROJECT),
    ),
)
async def test_reservation_refusal_alerts_the_exact_scope_with_observed_spend(
    store: SpendCounterStore,
    caller: UserAPIKeyAuth,
    entity_type: str,
    counter_key: str,
    alert_type: str,
    event_group: Litellm_EntityType,
) -> None:
    store.set_local(counter_key, 10.0)
    emailer: Final = RecordingEmailer()
    counter: Final = BudgetCounter(counter_key, 10.0, 0.0, entity_type, "refused")

    with pytest.raises(litellm.BudgetExceededError) as denial:
        await _reserve((counter,), caller, _logger(emailer))
    await asyncio.gather(*_tasks())

    expected: Final = CallInfo(
        spend=10.0,
        max_budget=10.0,
        token="refused" if event_group == Litellm_EntityType.KEY else caller.token,
        user_id="refused" if event_group == Litellm_EntityType.USER else caller.user_id,
        team_id="refused" if event_group == Litellm_EntityType.TEAM else caller.team_id,
        organization_id="refused" if event_group == Litellm_EntityType.ORGANIZATION else caller.org_id,
        project_id="refused" if event_group == Litellm_EntityType.PROJECT else caller.project_id,
        user_email=caller.user_email if event_group in (Litellm_EntityType.KEY, Litellm_EntityType.USER) else None,
        key_alias=caller.key_alias,
        event_group=event_group,
    )
    assert emailer.calls.get_nowait() == (alert_type, expected)
    assert emailer.calls.empty()
    assert not _tasks()
    assert denial.value.current_cost == 12.0
    assert store.get_local(counter_key) == 10.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spend,strict,expected_count",
    ((1e-7, False, 1), (1e-7 - 5e-13, False, 1), (9e-8, True, 0)),
    ids=("roundoff_at_cap", "within_native_tolerance", "estimate_only"),
)
async def test_tiny_native_hard_refusal_delivers_budget_crossed_instead_of_a_threshold_alert(
    store: SpendCounterStore,
    caller: UserAPIKeyAuth,
    monkeypatch: pytest.MonkeyPatch,
    spend: float,
    strict: bool,
    expected_count: int,
) -> None:
    counter: Final = BudgetCounter("spend:team:caller-team", 1e-7, 0.0, "Team", "caller-team")
    store.set_local(counter.counter_key, spend)
    receipts: Final[asyncio.Queue[WebhookEvent]] = asyncio.Queue()
    monkeypatch.setenv("WEBHOOK_URL", "https://alerts.example.test/budget")

    def receive(request: httpx.Request) -> httpx.Response:
        receipts.put_nowait(WebhookEvent.model_validate_json(request.content))
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as client:
        sender: Final = SlackAlerting(
            alerting=["webhook"],
            alert_types=[AlertType.budget_alerts],
            async_http_handler=AsyncHTTPHandler(client=client),
        )
        logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
        logger.alerting = ["webhook"]
        logger.slack_alerting_instance = sender
        try:
            with pytest.raises(litellm.BudgetExceededError) as denial:
                await _reserve((counter,), caller, logger, fail_closed=strict, reservation_cost=6.9e-6)
            await asyncio.gather(*_tasks())
        finally:
            flush_task: Final = sender._periodic_flush_task  # pyright: ignore[reportPrivateUsage]  # stop the test sender's periodic worker
            if flush_task is not None:
                flush_task.cancel()
                await asyncio.gather(flush_task, return_exceptions=True)

    expected: Final = WebhookEvent(
        event="budget_crossed",
        event_message="Team Budget: Budget Crossed\n Total Budget:`1e-07`",
        spend=counter.max_budget,
        max_budget=counter.max_budget,
        token=caller.token,
        user_id=caller.user_id,
        team_id=caller.team_id,
        team_alias=caller.team_alias,
        organization_id=caller.org_id,
        project_id=caller.project_id,
        key_alias=caller.key_alias,
        event_group=Litellm_EntityType.TEAM,
    )
    assert tuple(receipts.get_nowait() for _ in range(receipts.qsize())) == (expected,) * expected_count
    assert type(denial.value) is litellm.BudgetExceededError
    assert denial.value.max_budget == counter.max_budget
    assert not _tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overall_spend,window_spend,fail_closed,expected_count",
    ((10.0, 1.0, False, 1), (1.0, 10.0, False, 0), (9.5, 1.0, True, 0)),
    ids=("overall", "window", "estimate_only"),
)
async def test_equal_caps_do_not_turn_a_window_or_estimate_refusal_into_an_overall_alert(
    store: SpendCounterStore,
    caller: UserAPIKeyAuth,
    overall_spend: float,
    window_spend: float,
    fail_closed: bool,
    expected_count: int,
) -> None:
    key: Final = caller.model_copy(update={"metadata": {"max_budget_alert_emails": {"100": ["finance@example.test"]}}})
    overall: Final = BudgetCounter("spend:key:caller-token", 10.0, 0.0, "Key", "caller-token")
    window: Final = BudgetCounter(
        "spend:key:caller-token:window:1d",
        10.0,
        0.0,
        "Key",
        "caller-token:1d",
        spend_log_entity_id="caller-token",
        window_duration="1d",
    )
    store.set_local(overall.counter_key, overall_spend)
    store.set_local(window.counter_key, window_spend)
    emailer: Final = RecordingEmailer()

    with pytest.raises(litellm.BudgetExceededError) as denial:
        await _reserve((overall, window), key, _logger(emailer), fail_closed=fail_closed)
    await asyncio.gather(*_tasks())

    assert emailer.calls.qsize() == expected_count
    assert denial.value.entity_type == "key"
    assert denial.value.entity_id == "caller-token"
    assert denial.value.max_budget == 10.0
    assert store.get_local(overall.counter_key) == overall_spend
    assert store.get_local(window.counter_key) == window_spend


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("EndUser", "Tag", "Model access group", "customer_org", "Unknown"))
async def test_unsupported_refusal_scopes_keep_the_denial_without_dispatching(
    store: SpendCounterStore, caller: UserAPIKeyAuth, scope: str
) -> None:
    counter: Final = BudgetCounter("spend:key:unsupported", 10.0, 0.0, scope, "refused")
    store.set_local(counter.counter_key, 10.0)
    emailer: Final = RecordingEmailer()

    with pytest.raises(litellm.BudgetExceededError):
        await _reserve((counter,), caller, _logger(emailer))
    await asyncio.gather(*_tasks())

    assert emailer.calls.empty()
    assert store.get_local(counter.counter_key) == 10.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    (
        BudgetRefusal(counter_key="spend:team:missing", observed_spend=10.0, estimate_only=False),
        BudgetRefusal(counter_key="spend:team:caller-team", observed_spend=9.0, estimate_only=True),
    ),
    ids=("unknown_counter", "estimate_only"),
)
async def test_refusal_metadata_never_falls_back_to_entity_or_cap_matching(
    caller: UserAPIKeyAuth, refusal: BudgetRefusal
) -> None:
    counter: Final = BudgetCounter("spend:team:caller-team", 10.0, 0.0, "Team", "caller-team")
    emailer: Final = RecordingEmailer()

    budget_refusal_alert.alert_budget_refusal(
        refusal, counters=(counter,), valid_token=caller, proxy_logging_obj=_logger(emailer)
    )
    await asyncio.gather(*_tasks())

    assert emailer.calls.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "global_config,key_config,expected_config",
    (
        (
            {"100": ["global@example.test"]},
            {"100": ["key@example.test", "global@example.test"]},
            {"100": ["global@example.test", "key@example.test"]},
        ),
        (None, {"100": ["key@example.test"]}, {"100": ["key@example.test"]}),
        (None, None, None),
    ),
    ids=("merged_global_and_key", "key_only", "unconfigured_hard_fallback"),
)
async def test_key_refusal_uses_matched_spend_and_cap_for_one_existing_alert_producer(
    store: SpendCounterStore,
    caller: UserAPIKeyAuth,
    monkeypatch: pytest.MonkeyPatch,
    global_config: dict[str, list[str]] | None,
    key_config: dict[str, list[str]] | None,
    expected_config: dict[str, list[str]] | None,
) -> None:
    monkeypatch.setattr(litellm, "default_key_max_budget_alert_emails", global_config)
    key: Final = caller.model_copy(
        update={"spend": 99.0, "max_budget": 500.0, "metadata": {"max_budget_alert_emails": key_config}}
    )
    counter: Final = BudgetCounter("spend:key:caller-token", 100.0, 99.0, "Key", "caller-token")
    store.set_local(counter.counter_key, 100.0)
    emailer: Final = RecordingEmailer()

    with pytest.raises(litellm.BudgetExceededError) as denial:
        await _reserve((counter,), key, _logger(emailer))
    await asyncio.gather(*_tasks())

    expected: Final = CallInfo(
        spend=100.0,
        max_budget=100.0,
        token=key.token,
        user_id=key.user_id,
        team_id=key.team_id,
        team_alias=key.team_alias if expected_config is not None else None,
        organization_id=key.org_id,
        project_id=key.project_id if expected_config is None else None,
        user_email=key.user_email,
        key_alias=key.key_alias,
        event_group=Litellm_EntityType.KEY,
        max_budget_alert_emails=expected_config,
    )
    assert emailer.calls.get_nowait() == (
        "max_budget_alert" if expected_config is not None else "token_budget",
        expected,
    )
    assert emailer.calls.empty()
    assert (key.spend, key.max_budget) == (99.0, 500.0)
    assert (denial.value.current_cost, denial.value.max_budget) == (102.0, 100.0)
    assert not _tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_id,configured",
    (("caller-team", True), ("caller-team", False), ("other-team", True)),
    ids=("configured", "unconfigured", "different_team"),
)
async def test_team_refusal_keeps_generic_hard_alert_and_only_its_configured_percentage_alert(
    store: SpendCounterStore,
    caller: UserAPIKeyAuth,
    team_id: str,
    configured: bool,
) -> None:
    member: Final = caller.model_copy(
        update={"team_metadata": {"max_budget_alert_emails": {"100": ["finance@example.test"]}} if configured else {}}
    )
    counter: Final = BudgetCounter(f"spend:team:{team_id}", 100.0, 99.0, "Team", team_id)
    store.set_local(counter.counter_key, 100.0)
    emailer: Final = RecordingEmailer()

    with pytest.raises(litellm.BudgetExceededError) as denial:
        await _reserve((counter,), member, _logger(emailer))
    await asyncio.gather(*_tasks())

    hard: Final = CallInfo(
        spend=100.0,
        max_budget=100.0,
        token=member.token,
        user_id=member.user_id,
        team_id=team_id,
        team_alias=member.team_alias if team_id == member.team_id else None,
        organization_id=member.org_id,
        project_id=member.project_id,
        key_alias=member.key_alias,
        event_group=Litellm_EntityType.TEAM,
    )
    percentage: Final = CallInfo(
        spend=100.0,
        max_budget=100.0,
        team_id=team_id,
        team_alias=member.team_alias,
        event_group=Litellm_EntityType.TEAM,
        max_budget_alert_emails={"100": ["finance@example.test"]},
    )
    expected: Final = (("max_budget_alert", percentage),) * int(configured and team_id == member.team_id) + (
        ("team_budget", hard),
    )
    assert (
        tuple(sorted((emailer.calls.get_nowait() for _ in range(emailer.calls.qsize())), key=lambda alert: alert[0]))
        == expected
    )
    assert (denial.value.current_cost, denial.value.max_budget) == (102.0, 100.0)
    assert not _tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata,expected_count",
    (
        ({"team_member_max_budget_alert_emails": {"100": ["finance@example.test"]}}, 1),
        ({}, 0),
        ({"team_member_max_budget_alert_emails": {"101": ["finance@example.test"]}}, 0),
    ),
    ids=("configured", "unconfigured", "invalid_threshold"),
)
async def test_member_reservation_refusal_reuses_configured_alert_after_an_under_budget_read(
    store: SpendCounterStore,
    caller: UserAPIKeyAuth,
    metadata: Mapping[str, object],
    expected_count: int,
) -> None:
    member: Final = caller.model_copy(update={"team_metadata": metadata})
    counter: Final = BudgetCounter(
        team_member_counter("caller-user", "caller-team"), 100.0, 99.0, "TeamMember", "caller-user:caller-team"
    )
    emailer: Final = RecordingEmailer()
    logger: Final = _logger(emailer)
    read_alert: Final = auth_checks.team_member_max_budget_alert_check(
        team_id="caller-team",
        team_alias=member.team_alias,
        team_metadata=metadata,
        organization_id=member.org_id,
        user_id="caller-user",
        user_email=member.user_email,
        proxy_logging_obj=logger,
        spend=99.0,
        max_budget=100.0,
    )
    if read_alert is not None:
        await read_alert
    assert emailer.calls.empty()
    store.set_local(counter.counter_key, 100.0)

    with pytest.raises(litellm.BudgetExceededError) as denial:
        await _reserve((counter,), member, logger)
    await asyncio.gather(*_tasks())

    expected: Final = CallInfo(
        spend=100.0,
        max_budget=100.0,
        user_id="caller-user",
        team_id="caller-team",
        team_alias=member.team_alias,
        organization_id=member.org_id,
        user_email=member.user_email,
        event_group=Litellm_EntityType.TEAM_MEMBER,
        max_budget_alert_emails={"100": ["finance@example.test"]},
    )
    assert (
        tuple(emailer.calls.get_nowait() for _ in range(emailer.calls.qsize()))
        == (("max_budget_alert", expected),) * expected_count
    )
    assert type(denial.value) is litellm.BudgetExceededError
    assert denial.value.current_cost == 102.0
    assert store.get_local(counter.counter_key) == 100.0
    assert not _tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "counter_key,window_duration,spend,strict",
    (
        ("spend:team_member:caller-user:other-team", None, 100.0, False),
        ("spend:team_member:other-user:caller-team", None, 100.0, False),
        ("spend:team_member:caller-user:caller-team", "1d", 100.0, False),
        ("spend:team_member:caller-user:caller-team", None, 99.0, True),
    ),
    ids=("other_team", "other_user", "window", "estimate_only"),
)
async def test_member_refusal_requires_matching_caller_context_and_an_overall_hard_counter(
    store: SpendCounterStore,
    caller: UserAPIKeyAuth,
    counter_key: str,
    window_duration: str | None,
    spend: float,
    strict: bool,
) -> None:
    member: Final = caller.model_copy(
        update={"team_metadata": {"team_member_max_budget_alert_emails": {"100": ["finance@example.test"]}}}
    )
    counter: Final = BudgetCounter(
        counter_key, 100.0, 99.0, "TeamMember", "caller-user:caller-team", window_duration=window_duration
    )
    store.set_local(counter_key, spend)
    emailer: Final = RecordingEmailer()

    with pytest.raises(litellm.BudgetExceededError):
        await _reserve((counter,), member, _logger(emailer), fail_closed=strict)
    await asyncio.gather(*_tasks())

    assert emailer.calls.empty()
    assert not _tasks()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope,counter_key,entity_id,alert_type",
    (
        ("Team", "spend:team:caller-team", "caller-team", "team_budget"),
        ("TeamMember", "spend:team_member:caller-user:caller-team", "caller-user:caller-team", "max_budget_alert"),
        ("Key", "spend:key:caller-token", "caller-token", "max_budget_alert"),
    ),
)
async def test_async_alert_failure_is_consumed_after_the_denial_and_releases_its_task(
    store: SpendCounterStore,
    caller: UserAPIKeyAuth,
    caplog: pytest.LogCaptureFixture,
    scope: str,
    counter_key: str,
    entity_id: str,
    alert_type: str,
) -> None:
    member: Final = caller.model_copy(
        update={
            "team_metadata": {"team_member_max_budget_alert_emails": {"100": ["finance@example.test"]}},
            "metadata": {"max_budget_alert_emails": {"100": ["finance@example.test"]}},
        }
    )
    counter: Final = BudgetCounter(counter_key, 10.0, 0.0, scope, entity_id)
    store.set_local(counter.counter_key, 10.0)
    release: Final = asyncio.Event()
    emailer: Final = RecordingEmailer(release=release, failure=RuntimeError("delivery failed"))

    with pytest.raises(litellm.BudgetExceededError) as denial:
        await _reserve((counter,), member, _logger(emailer))
    pending: Final = _tasks()
    assert len(pending) == 1
    dispatched_type, info = await asyncio.wait_for(emailer.calls.get(), timeout=5)
    assert not pending[0].done()
    release.set()
    await asyncio.gather(*pending, return_exceptions=True)

    assert dispatched_type == alert_type
    assert info.team_alias == caller.team_alias
    assert info.user_email == (None if scope == "Team" else caller.user_email)
    assert type(denial.value) is litellm.BudgetExceededError
    assert denial.value.current_cost == 12.0
    assert "Budget refusal alert delivery failed (RuntimeError)" in caplog.text
    assert not _tasks()
