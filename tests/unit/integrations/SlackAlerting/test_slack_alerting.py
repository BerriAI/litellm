import asyncio
import functools
from datetime import datetime
import io
import json
import os
import time
import unittest
from typing import Final, Literal
from collections.abc import AsyncIterator, Mapping
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio
from time_machine import TimeMachineFixture, travel
from openai import APIError
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._internal_context import current_service_target
from litellm.caching.caching import DualCache
from litellm.integrations.SlackAlerting.budget_alert_types import get_budget_alert_type
from litellm.integrations.SlackAlerting.slack_alerting import DeploymentMetrics, SlackAlerting
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.gemini.empty_image_response import ImageRefusalError, UnservedImageError
from litellm.proxy._types import CallInfo, Litellm_EntityType
from litellm.router import Router
from litellm.types.router import ModelInfo as RouterModelInfo
from litellm.types.integrations.slack_alerting import AlertQueueItem, AlertType, AlertTypeConfig, SlackAlertingCacheKeys
from litellm.utils import get_api_base
from datetime import timedelta
from typing import Optional
from litellm.proxy._types import WebhookEvent
from litellm.integrations.lens.proxy.model_gateway import key_request
from litellm.types.integrations.slack_alerting import VirtualKeyEvent
from litellm.litellm_core_utils.core_helpers import attribute_or_none


class _BudgetIO:
    def __init__(self) -> None:
        self.requests: Final[list[httpx.Request]] = []  # mutable-ok: HTTP transport receipts
        self.posts: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
        self.slack_started: Final[asyncio.Queue[None]] = asyncio.Queue()
        self.lookups: Final[asyncio.Queue[str | None]] = asyncio.Queue()
        self.release: Final = asyncio.Event()
        self.blocked: str | None = None
        self.status: int = 200
        self.response_headers: dict[str, str] = {}
        self.status_by_path: dict[str, int] = {}
        self.recipients: Final = AsyncMock(return_value=())
        self.handler: Final = AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(self.receive)))

    async def receive(self, request: httpx.Request) -> httpx.Response:
        if self.blocked == "slack" and request.url.path == "/slack":
            self.slack_started.put_nowait(None)
            await self.release.wait()
        self.requests.append(request)
        self.posts.put_nowait(request)
        return httpx.Response(self.status_by_path.get(request.url.path, self.status), headers=self.response_headers)

    async def resolve(self, event: WebhookEvent) -> tuple[str, ...]:
        self.lookups.put_nowait(event.team_id)
        if self.blocked == "email":
            await self.release.wait()
        return await self.recipients(event)

    def alerts(
        self, transports: list[str], cache: DualCache | None = None, capacity: int | None = None
    ) -> SlackAlerting:
        alerts: Final = SlackAlerting(
            alerting=transports,
            internal_usage_cache=cache,
            max_queue_size=capacity,
            async_http_handler=self.handler,
            budget_email_recipient_resolver=self.resolve,
            budget_recipient_cache_timer=time.time,
        )
        alerts.periodic_started = True
        return alerts


@pytest_asyncio.fixture
async def budget_io(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_BudgetIO]:
    for env, path in (("SLACK_WEBHOOK_URL", "slack"), ("WEBHOOK_URL", "webhook"), ("MS_TEAMS_WEBHOOK_URL", "teams")):
        monkeypatch.setenv(env, f"https://alerts.example.test/{path}")
    io: Final = _BudgetIO()
    yield io
    await io.handler.client.aclose()


_TEAM: Final = CallInfo(team_id="team-0", spend=2, max_budget=1, event_group=Litellm_EntityType.TEAM)


@pytest.mark.parametrize(
    "blocked,active,concurrent",
    [("email", 1, 1), ("email", 32, 4), ("slack", 8, 8)],
)
async def test_slow_destinations_coalesce_retries_and_keep_other_transports_available(
    budget_io: _BudgetIO,
    blocked: str,
    active: int,
    concurrent: int,
) -> None:
    budget_io.blocked = blocked
    alerts: Final = budget_io.alerts([blocked, "webhook"] if blocked == "email" else [blocked])
    dispatch: Final = functools.partial(alerts.budget_alerts, "team_budget")
    pending: Final = tuple(
        asyncio.create_task(dispatch(_TEAM.model_copy(update={"team_id": f"slow-{i}"}))) for i in range(active)
    )
    entered: Final = budget_io.lookups if blocked == "email" else budget_io.slack_started
    await asyncio.wait_for(asyncio.gather(*(entered.get() for _ in range(concurrent))), 2)
    if blocked == "email":
        original: Final = await asyncio.wait_for(asyncio.gather(*(budget_io.posts.get() for _ in pending)), 2)
        assert {json.loads(post.content)["team_id"] for post in original} == {f"slow-{i}" for i in range(active)}
    await dispatch(_TEAM.model_copy(update={"team_id": "slow-0", "spend": 3}))
    assert budget_io.lookups.empty()
    assert budget_io.posts.empty()
    alerts.alerting = [blocked, "webhook", "ms_teams"]
    probe: Final = asyncio.create_task(dispatch(_TEAM))
    try:
        healthy: Final = await asyncio.wait_for(asyncio.gather(budget_io.posts.get(), budget_io.posts.get()), 2)
        assert {post.url.path for post in healthy} == {"/webhook", "/teams"}
        assert all(_TEAM.team_id in post.content.decode() for post in healthy)
        assert all(not task.done() for task in pending)
        assert budget_io.lookups.qsize() == (1 if active == 1 else 0)
    finally:
        budget_io.release.set()
        await asyncio.gather(*pending, probe)
    total: Final = active + (3 if blocked == "slack" else 2)
    assert len(budget_io.requests) == total
    await dispatch(_TEAM)
    assert len(budget_io.requests) == total
    assert sum(call.args[0].team_id == _TEAM.team_id for call in budget_io.recipients.await_args_list) == (
        0 if blocked == "slack" else 1
    )


@pytest.mark.parametrize("digest", [False, True])
async def test_budget_delivery_preserves_endpoint_entity_and_event_identity(budget_io: _BudgetIO, digest: bool) -> None:
    alerts: Final = budget_io.alerts(["slack", "webhook"])
    alerts.alert_type_config[AlertType.budget_alerts.value] = AlertTypeConfig(digest=digest, digest_interval=0)

    team: Final = _TEAM.model_copy(update={"team_id": "first", "spend": 100, "max_budget": 100})
    tag: Final = CallInfo(tag="shared", spend=2, soft_budget=1, event_group=Litellm_EntityType.TAG)
    group: Final = CallInfo(
        model_access_group="shared", spend=2, soft_budget=1, event_group=Litellm_EntityType.MODEL_ACCESS_GROUP
    )
    events: Final = (
        team.model_copy(update={"spend": 85}),
        team,
        team.model_copy(update={"team_id": "second"}),
        tag,
        tag.model_copy(update={"tag": "other"}),
        group,
        group.model_copy(update={"model_access_group": "other"}),
    )
    expected: Final = ("threshold_crossed", "budget_crossed", "budget_crossed") + ("soft_budget_crossed",) * 4
    messages: Final = ("15% or less of budget remaining", "Budget Crossed", "Budget Crossed") + (
        "Total Soft Budget",
    ) * 4
    endpoints: Final = ["https://alerts.example.test/first", "https://alerts.example.test/second"]
    for info in events:
        policy: Final = "team_budget" if info.event_group == Litellm_EntityType.TEAM else "soft_budget"
        alerts.alert_to_webhook_url = {AlertType.budget_alerts: endpoints[:1]}
        await alerts.budget_alerts(policy, info)
        alerts.alert_to_webhook_url = {AlertType.budget_alerts: endpoints}
        await alerts.budget_alerts(policy, info.model_copy(update={"token": "another-caller"}))
    if digest:
        assert all(post.url.path == "/webhook" for post in budget_io.requests)
        await alerts.flush_queue()
    webhooks: Final = tuple(
        WebhookEvent.model_validate_json(post.content) for post in budget_io.requests if post.url.path == "/webhook"
    )
    assert tuple(event.model_dump(exclude={"event", "event_message"}) for event in webhooks) == tuple(
        info.model_dump() for info in events
    )
    assert tuple(event.event for event in webhooks) == expected
    for endpoint in endpoints:
        texts: Final = tuple(
            json.loads(post.content)["text"] for post in budget_io.requests if str(post.url) == endpoint
        )
        assert len(texts) == len(events)
        assert all(("Count: `1`" in text) == digest for text in texts)
        for info, message in zip(events, messages, strict=True):
            identity: Final = next(
                (field, value)
                for field, value in info.model_dump().items()
                if field in ("team_id", "tag", "model_access_group") and value
            )
            field, name = identity
            assert sum(f"*{field}:* `{name}`" in text and message in text for text in texts) == 1


@pytest.mark.parametrize("flush,posts", [("accepted", 1), ("rejected", 3), ("restart", 1)])
async def test_a_digest_is_receipted_only_when_slack_accepts_it_and_is_retried_until_then(
    budget_io: _BudgetIO, time_machine: TimeMachineFixture, flush: str, posts: int
) -> None:
    time_machine.move_to("2026-12-01T12:00:00Z", tick=False)
    cache: Final = DualCache()
    budget_io.status = 500 if flush == "rejected" else 200
    alerts = budget_io.alerts(["slack"], cache)
    alerts.alert_type_config[AlertType.budget_alerts.value] = AlertTypeConfig(digest=True, digest_interval=0)
    for attempt in range(2):
        await alerts.budget_alerts("team_budget", _TEAM)
        await alerts.budget_alerts("team_budget", _TEAM.model_copy(update={"spend": 3}))
        if flush == "restart" and attempt == 0:
            alerts = budget_io.alerts(["slack"], cache)
            alerts.alert_type_config[AlertType.budget_alerts.value] = AlertTypeConfig(digest=True, digest_interval=0)
        await alerts.flush_queue()
        time_machine.shift(12)
    budget_io.status = 200
    await alerts.flush_queue()
    await alerts.flush_queue()
    assert [json.loads(post.content)["text"].count("Count: `1`") for post in budget_io.requests] == [1] * posts
    assert not alerts.log_queue


@pytest.mark.parametrize("interval,posted", [(0, [0, 24, 48, 72]), (3600, [1, 25, 49]), (86400, [24, 49])])
async def test_a_key_refused_every_hour_gets_one_digest_per_reminder_window(
    budget_io: _BudgetIO, time_machine: TimeMachineFixture, interval: int, posted: list[int]
) -> None:
    time_machine.move_to("2026-12-01T12:00:00Z", tick=False)
    alerts: Final = budget_io.alerts(["slack"])
    alerts.alert_type_config[AlertType.budget_alerts.value] = AlertTypeConfig(digest=True, digest_interval=interval)
    hours: Final[list[int]] = []  # mutable-ok: the hour each digest was posted
    for hour in range(73):
        await alerts.budget_alerts("team_budget", _TEAM.model_copy(update={"spend": 2 + hour}))
        await alerts._flush_digest_buckets()
        await alerts.flush_queue()
        hours.extend([hour] * (len(budget_io.requests) - len(hours)))
        time_machine.shift(3600)
    assert hours == posted


async def test_digests_beyond_the_delivery_bound_wait_for_the_next_flush(budget_io: _BudgetIO) -> None:
    budget_io.blocked = "slack"
    alerts: Final = budget_io.alerts(["slack"])
    alerts.alert_type_config[AlertType.budget_alerts.value] = AlertTypeConfig(digest=True, digest_interval=0)
    for index in range(130):
        await alerts.budget_alerts("team_budget", _TEAM.model_copy(update={"team_id": f"team-{index}"}))
    await alerts._flush_digest_buckets()
    for delivered in (128, 130):
        sending = asyncio.create_task(alerts.flush_queue())
        await budget_io.slack_started.get()
        budget_io.release.set()
        await sending
        assert len({post.content for post in budget_io.requests}) == delivered
    assert not alerts.log_queue


async def test_an_alert_queued_while_rejected_digests_are_retried_is_still_posted(
    budget_io: _BudgetIO, time_machine: TimeMachineFixture
) -> None:
    time_machine.move_to("2026-12-01T12:00:00Z", tick=False)
    budget_io.status = 500
    budget_io.blocked = "slack"
    alerts: Final = budget_io.alerts(["slack"], capacity=1)
    alerts.alert_type_config[AlertType.budget_alerts.value] = AlertTypeConfig(digest=True, digest_interval=0)
    await alerts.budget_alerts("team_budget", _TEAM)
    await alerts._flush_digest_buckets()
    retrying: Final = asyncio.create_task(alerts.flush_queue())
    await budget_io.slack_started.get()
    await alerts.send_alert("outage", "High", AlertType.outage_alerts, alerting_metadata={})
    budget_io.release.set()
    await retrying
    budget_io.status = 200
    time_machine.shift(12)
    await alerts.flush_queue()
    assert sorted("outage" in post.content.decode() for post in budget_io.requests) == [False, False, True]
    assert not alerts.log_queue


@pytest.mark.parametrize("status", [400, 403, 404, 410])
async def test_permanent_slack_rejection_finishes_only_that_destination(
    budget_io: _BudgetIO, status: int, time_machine: TimeMachineFixture
) -> None:
    time_machine.move_to("2026-12-01T12:00:00Z", tick=False)
    alerts: Final = budget_io.alerts(["slack"])
    alerts.alert_type_config["budget_alerts"] = AlertTypeConfig(digest=True, digest_interval=0)
    alerts.alert_to_webhook_url = {
        AlertType.budget_alerts: ["https://alerts.example.test/old", "https://alerts.example.test/new"]
    }
    budget_io.status_by_path["/old"] = status
    await alerts.budget_alerts("team_budget", _TEAM)
    await alerts.flush_queue()
    time_machine.shift(600)
    await alerts.flush_queue()
    assert sorted(request.url.path for request in budget_io.requests) == ["/new", "/old"]


async def test_slack_retry_after_applies_to_new_digests_sharing_the_destination(
    budget_io: _BudgetIO, time_machine: TimeMachineFixture
) -> None:
    time_machine.move_to("2026-12-01T12:00:00Z", tick=False)
    cache: Final = DualCache()
    first, peer = tuple(budget_io.alerts(["slack"], cache) for _ in range(2))
    for alerts in (first, peer):
        alerts.alert_type_config["budget_alerts"] = AlertTypeConfig(digest=True, digest_interval=0)
    budget_io.status = 429
    budget_io.response_headers = {"Retry-After": "90"}
    await first.budget_alerts("team_budget", _TEAM)
    await first.flush_queue()
    await peer.budget_alerts("team_budget", _TEAM.model_copy(update={"team_id": "another-team"}))
    budget_io.status = 200
    time_machine.shift(89)
    await asyncio.gather(first.flush_queue(), peer.flush_queue())
    assert len(budget_io.requests) == 1
    time_machine.shift(1)
    await asyncio.gather(first.flush_queue(), peer.flush_queue())
    assert len(budget_io.requests) == 3


async def test_a_removed_webhook_never_receives_the_pending_retry(
    budget_io: _BudgetIO, time_machine: TimeMachineFixture
) -> None:
    time_machine.move_to("2026-12-01T12:00:00Z", tick=False)
    alerts: Final = budget_io.alerts(["slack"])
    alerts.alert_type_config["budget_alerts"] = AlertTypeConfig(digest=True, digest_interval=0)
    budget_io.status = 500
    await alerts.budget_alerts("team_budget", _TEAM)
    await alerts.flush_queue()
    alerts.alert_to_webhook_url = {AlertType.budget_alerts: "https://alerts.example.test/new"}
    budget_io.status = 200
    time_machine.shift(600)
    await alerts.budget_alerts("team_budget", _TEAM)
    await alerts.flush_queue()
    assert [request.url.path for request in budget_io.requests] == ["/slack", "/new"]


async def test_pending_digests_keep_only_the_newest_when_the_destination_is_over_capacity(budget_io: _BudgetIO) -> None:
    alerts: Final = budget_io.alerts(["slack"], capacity=2)
    alerts.alert_type_config["budget_alerts"] = AlertTypeConfig(digest=True, digest_interval=0)
    for name in ("oldest", "middle", "newest"):
        await alerts.budget_alerts("team_budget", _TEAM.model_copy(update={"team_id": name}))
    await alerts.flush_queue()
    assert len(budget_io.requests) == 2
    assert b"middle" in budget_io.requests[0].content and b"newest" in budget_io.requests[1].content


@pytest.mark.parametrize(
    "group,failure",
    [
        (Litellm_EntityType.TEAM, "recipient_rejection"),
        (Litellm_EntityType.TEAM, "missing_sender"),
        (Litellm_EntityType.TEAM, "recipient_lookup"),
        (Litellm_EntityType.KEY, "none"),
        (Litellm_EntityType.USER, "none"),
        (Litellm_EntityType.TEAM_MEMBER, "none"),
        (Litellm_EntityType.ORGANIZATION, "none"),
    ],
)
async def test_email_retries_and_membership_snapshots_follow_recipient_scope(
    budget_io: _BudgetIO,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    group: Litellm_EntityType,
) -> None:
    import smtplib

    accepted: Final[list[str]] = []  # mutable-ok: SMTP transport receipts
    ids: Final[set[tuple[str, str]]] = set()  # mutable-ok: Message-ID of every SMTP attempt
    rejecting: Final = asyncio.Event()
    rejecting.set()

    def accept(msg: Mapping[str, str], from_addr: str, to_addrs: str) -> None:
        ids.add((to_addrs, msg["Message-ID"]))
        if failure == "recipient_rejection" and rejecting.is_set() and to_addrs == "second@example.test":
            raise smtplib.SMTPRecipientsRefused({to_addrs: (451, b"retry")})
        accepted.append(to_addrs)

    connection: Final = MagicMock()
    connection.__enter__.return_value.send_message.side_effect = accept
    monkeypatch.setattr(smtplib, "SMTP", MagicMock(return_value=connection))
    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SMTP_TLS", "False")
    monkeypatch.setenv("SMTP_SENDER_EMAIL", "alerts@example.test")
    if failure == "missing_sender":
        monkeypatch.delenv("SMTP_SENDER_EMAIL")
    if failure == "recipient_lookup":
        budget_io.recipients.side_effect = RuntimeError("Recipient store unavailable")
    budget_io.recipients.return_value = ("first@example.test", "second@example.test", "first@example.test")
    alerts: Final = budget_io.alerts(["webhook", "email"])
    info: Final = _TEAM.model_copy(update={"event_group": group, "token": "key-1"})
    team: Final = group == Litellm_EntityType.TEAM
    with travel("2026-12-03T23:59:59Z", tick=False) as clock:
        await alerts.budget_alerts("team_budget", info)
        assert sorted(accepted) == {
            "recipient_rejection": ["first@example.test"],
            "none": ["first@example.test", "second@example.test"],
        }.get(failure, [])
        assert (len(budget_io.requests), budget_io.lookups.qsize()) == (1, 1)
        if failure == "recipient_rejection":
            clock.shift(2)
        rejecting.clear()
        monkeypatch.setenv("SMTP_SENDER_EMAIL", "alerts@example.test")
        budget_io.recipients.side_effect = None
        for _ in range(2):
            await alerts.budget_alerts("team_budget", info)
        recovered: Final = (2 if failure == "recipient_lookup" else 1) if team else 3
        assert (budget_io.lookups.qsize(), sorted(accepted)) == (
            recovered,
            ["first@example.test", "second@example.test"],
        )
        assert len({message_id for _, message_id in ids}) == len(ids) == 2
        budget_io.recipients.return_value = ("first@example.test", "new@example.test")
        for shift, expected_lookups, expected_emails in (
            (
                4,
                recovered if team else 4,
                ["first@example.test", "second@example.test"]
                if team
                else ["first@example.test", "new@example.test", "second@example.test"],
            ),
            (2, recovered + 1 if team else 5, ["first@example.test", "new@example.test", "second@example.test"]),
        ):
            clock.shift(shift - 2 if shift == 4 and failure == "recipient_rejection" else shift)
            await alerts.budget_alerts("team_budget", info)
            assert (budget_io.lookups.qsize(), sorted(accepted)) == (expected_lookups, expected_emails)
        assert len(budget_io.requests) == 1
        budget_io.recipients.return_value = ()
        for index in range(1, 129):
            await alerts.budget_alerts("team_budget", info.model_copy(update={"team_id": f"team-{index}"}))
        before: Final = budget_io.lookups.qsize()
        await alerts.budget_alerts("team_budget", info.model_copy(update={"team_id": "team-128"}))
        assert budget_io.lookups.qsize() == before + (0 if team else 1)
        await alerts.budget_alerts("team_budget", info)
        assert budget_io.lookups.qsize() == before + (1 if team else 2)
        await budget_io.alerts(["email"]).budget_alerts("team_budget", info)
        assert budget_io.lookups.qsize() == before + (2 if team else 3)
        budget_io.recipients.return_value = ("first@example.test",)
        clock.shift(alerts.alerting_args.budget_alert_ttl)
        await alerts.budget_alerts("team_budget", info)
        assert len({message_id for address, message_id in ids if address == "first@example.test"}) == 2


@pytest.mark.asyncio
async def test_key_creation_alert_redacts_the_credential_and_preserves_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/T0/B0/X0")
    alerts: Final = SlackAlerting(
        alerting=["slack"], alert_types=[AlertType.new_virtual_key_created], internal_usage_cache=DualCache()
    )
    alerts.periodic_started = True
    secret: Final = "sk-lens-" + "a" * 64
    request: Final = key_request(secret)
    await alerts.send_virtual_key_event_slack(
        VirtualKeyEvent(
            created_by_user_id="gateway-admin",
            created_by_user_role="proxy_admin",
            created_by_key_alias=None,
            request_kwargs={"data": request},
        ),
        AlertType.new_virtual_key_created,
        "New Virtual Key Created",
    )
    queue: Final = TypeAdapter(list[AlertQueueItem]).validate_python(attribute_or_none(alerts, "log_queue"))
    message: Final = queue[0]["payload"]["text"]
    assert secret not in message
    assert request.key_alias is not None and request.key_alias in message
    assert "gateway-admin" in message
    assert request.key == secret


class TestSlackAlerting(unittest.TestCase):
    def setUp(self):
        self.slack_alerting = SlackAlerting()

    def test_get_percent_of_max_budget_left(self):
        # Test case 1: When max_budget is None
        user_info = CallInfo(max_budget=None, spend=50.0, event_group=Litellm_EntityType.KEY)
        result = self.slack_alerting._get_percent_of_max_budget_left(user_info)
        self.assertEqual(result, 0.0)

        # Test case 2: When max_budget is 0
        user_info = CallInfo(max_budget=0.0, spend=50.0, event_group=Litellm_EntityType.KEY)
        result = self.slack_alerting._get_percent_of_max_budget_left(user_info)
        self.assertEqual(result, 0.0)

        # Test case 3: When spend is less than max_budget
        user_info = CallInfo(max_budget=100.0, spend=75.0, event_group=Litellm_EntityType.KEY)
        result = self.slack_alerting._get_percent_of_max_budget_left(user_info)
        self.assertEqual(result, 0.25)

        # Test case 4: When spend equals max_budget
        user_info = CallInfo(max_budget=100.0, spend=100.0, event_group=Litellm_EntityType.KEY)
        result = self.slack_alerting._get_percent_of_max_budget_left(user_info)
        self.assertEqual(result, 0.0)

        # Test case 5: When spend exceeds max_budget
        user_info = CallInfo(max_budget=100.0, spend=120.0, event_group=Litellm_EntityType.KEY)
        result = self.slack_alerting._get_percent_of_max_budget_left(user_info)
        self.assertEqual(result, -0.2)

    def test_get_user_info_str_omits_absent_token_for_user_alert(self):
        user_info = CallInfo(
            spend=85.0,
            max_budget=100.0,
            user_id="user-1",
            user_email="person@example.com",
            event_group=Litellm_EntityType.USER,
        )

        result = self.slack_alerting._get_user_info_str(user_info)

        self.assertIn("*user_id:* `user-1`", result)
        self.assertIn("*user_email:* `person@example.com`", result)
        self.assertNotIn("*token:*", result)

    def test_get_event_and_event_message_max_budget(self):
        event = None
        event_message = get_budget_alert_type("user_budget").get_event_message()

        # Test case 1: When spend exceeds max_budget
        user_info = CallInfo(
            max_budget=100.0,
            spend=120.0,
            soft_budget=None,
            event_group=Litellm_EntityType.KEY,
        )
        event, event_message = self.slack_alerting._get_event_and_event_message(
            user_info=user_info, event=event, event_message=event_message
        )
        self.assertEqual(event, "budget_crossed")
        self.assertTrue("Budget Crossed" in event_message)

        event_message = get_budget_alert_type("user_budget").get_event_message()
        user_info = CallInfo(
            max_budget=100.0,
            spend=95.0,
            soft_budget=None,
            event_group=Litellm_EntityType.KEY,
        )
        event, event_message = self.slack_alerting._get_event_and_event_message(
            user_info=user_info, event=event, event_message=event_message
        )
        self.assertEqual(event, "threshold_crossed")
        self.assertEqual(event_message, "User Budget: 5% or less of budget remaining")

        event_message = get_budget_alert_type("user_budget").get_event_message()
        user_info = CallInfo(
            max_budget=100.0,
            spend=85.0,
            soft_budget=None,
            event_group=Litellm_EntityType.KEY,
        )
        event, event_message = self.slack_alerting._get_event_and_event_message(
            user_info=user_info, event=event, event_message=event_message
        )
        self.assertEqual(event, "threshold_crossed")
        self.assertEqual(event_message, "User Budget: 15% or less of budget remaining")

    def test_get_event_and_event_message_soft_budget(self):
        # Initial setup with no event
        event = None
        event_message = "Test Message: "

        # Test case 1: When spend exceeds soft_budget
        user_info = CallInfo(
            max_budget=None,
            spend=120.0,
            soft_budget=100.0,
            event_group=Litellm_EntityType.KEY,
        )
        event, event_message = self.slack_alerting._get_event_and_event_message(
            user_info=user_info, event=event, event_message=event_message
        )
        self.assertEqual(event, "soft_budget_crossed")
        self.assertTrue("Total Soft Budget" in event_message)

        # Test case 2: When spend is less than soft_budget
        user_info = CallInfo(
            max_budget=None,
            spend=90.0,
            soft_budget=100.0,
            event_group=Litellm_EntityType.KEY,
        )
        event, event_message = self.slack_alerting._get_event_and_event_message(
            user_info=user_info, event=None, event_message=event_message
        )
        print("got event", event)
        print("got event_message", event_message)
        self.assertEqual(event, None)  # No event should be triggered

    def test_get_event_and_event_message_both_budgets(self):
        # Initial setup with no event
        event = None
        event_message = "Test Message: "

        # Test case 1: When spend exceeds both max_budget and soft_budget
        user_info = CallInfo(
            max_budget=150.0,
            spend=160.0,
            soft_budget=100.0,
            event_group=Litellm_EntityType.KEY,
        )
        event, event_message = self.slack_alerting._get_event_and_event_message(
            user_info=user_info, event=event, event_message=event_message
        )
        # budget_crossed has higher priority
        self.assertEqual(event, "budget_crossed")
        self.assertTrue("Budget Crossed" in event_message)

        # Test case 2: When spend exceeds soft_budget but not max_budget
        user_info = CallInfo(
            max_budget=150.0,
            spend=120.0,
            soft_budget=100.0,
            event_group=Litellm_EntityType.KEY,
        )
        event, event_message = self.slack_alerting._get_event_and_event_message(
            user_info=user_info, event=event, event_message=event_message
        )
        self.assertEqual(event, "soft_budget_crossed")
        self.assertTrue("Total Soft Budget" in event_message)

    # Calling update_values with alerting args should try to start the periodic task
    @patch("asyncio.create_task")
    def test_update_values_starts_periodic_task(self, mock_create_task):
        # Make it do nothing (or return a dummy future)
        mock_create_task.return_value = AsyncMock()  # prevents awaiting errors

        assert self.slack_alerting.periodic_started == False

        self.slack_alerting.update_values(alerting_args={"slack_alerting": "True"})
        assert self.slack_alerting.periodic_started == True

    @patch("litellm.integrations.SlackAlerting.slack_alerting.datetime")
    def test_alert_type_in_formatted_message(self, mock_datetime):
        # Setup mocks
        mock_datetime.now.return_value.strftime.return_value = "12:34:56"

        # Import required types
        from litellm.types.integrations.slack_alerting import AlertType

        # Create a simple test message to check formatting
        alert_type = AlertType.llm_exceptions
        level = "Medium"
        message = "Test alert message"
        current_time = "12:34:56"

        # Test the specific formatting logic we're interested in
        alert_type_formatted = f"Alert type: `{alert_type.name}`\n"
        formatted_message = (
            f"{alert_type_formatted}\n Level: `{level}`\nTimestamp: `{current_time}`\n\nMessage: {message}"
        )

        # Verify alert_type is in the formatted message as expected
        self.assertIn("Alert type: `llm_exceptions`", formatted_message)
        self.assertIn("Level: `Medium`", formatted_message)
        self.assertIn("Timestamp: `12:34:56`", formatted_message)
        self.assertIn("Message: Test alert message", formatted_message)

    def test_original_redis_error_reproduction(self):
        """Test that reproduces the original Redis serialization error."""
        # This test verifies that the original error would occur without our fix
        outage_value = {
            "alerts": [408],
            "deployment_ids": {"zapier-multi-provider-gemini-2.5-flash-1ite-vertex"},
            "last_updated_at": 1760601633.6620142,
            "major_alert_sent": False,
            "minor_alert_sent": False,
            "provider_region_id": "vertex_aius-east1",
        }

        # This should raise a TypeError due to set not being JSON serializable
        with self.assertRaises(TypeError) as context:
            json.dumps(outage_value)

        # Verify the specific error message
        self.assertIn("Object of type set is not JSON serializable", str(context.exception))

    def test_fixed_redis_serialization(self):
        """Test that our fix resolves the Redis serialization error."""
        # Same data that caused the original error
        outage_value = {
            "alerts": [408],
            "deployment_ids": {"zapier-multi-provider-gemini-2.5-flash-1ite-vertex"},
            "last_updated_at": 1760601633.6620142,
            "major_alert_sent": False,
            "minor_alert_sent": False,
            "provider_region_id": "vertex_aius-east1",
        }

        # Apply our fix
        cache_value = self.slack_alerting._prepare_outage_value_for_cache(outage_value)

        # This should now work without errors
        json_str = json.dumps(cache_value)
        self.assertIsInstance(json_str, str)

        # Verify the data is correct
        parsed_data = json.loads(json_str)
        self.assertEqual(
            parsed_data["deployment_ids"],
            ["zapier-multi-provider-gemini-2.5-flash-1ite-vertex"],
        )
        self.assertEqual(parsed_data["alerts"], [408])
        self.assertEqual(parsed_data["provider_region_id"], "vertex_aius-east1")


_REPORT_SENT_KEY: Final = SlackAlertingCacheKeys.report_sent_key.value
_DAILY_REPORT_FREQUENCY: Final = 900


async def _slack_alerting_with_due_daily_report() -> SlackAlerting:
    slack_alerting: Final = SlackAlerting(
        internal_usage_cache=DualCache(),
        alerting_args={"daily_report_frequency": _DAILY_REPORT_FREQUENCY},
    )
    await slack_alerting.internal_usage_cache.async_set_cache(
        key=_REPORT_SENT_KEY,
        value=time.time() - _DAILY_REPORT_FREQUENCY - 1,
    )
    slack_alerting.send_daily_reports = AsyncMock()
    return slack_alerting


async def _read_report_sent(slack_alerting: SlackAlerting) -> float:
    return await slack_alerting.internal_usage_cache.async_get_cache(
        key=_REPORT_SENT_KEY,
        parent_otel_span=None,
    )


@pytest.mark.asyncio
async def test_daily_report_skipped_when_another_pod_holds_the_lock():
    """regression: issue #14809 - every pod sent its own copy of the daily report.

    The losing pod must also leave report_sent untouched so the winner's window still counts.
    """
    slack_alerting: Final = await _slack_alerting_with_due_daily_report()
    report_sent_before: Final = await _read_report_sent(slack_alerting)
    pod_lock_manager: Final = AsyncMock()
    pod_lock_manager.acquire_lock.return_value = False

    result: Final = await slack_alerting._run_scheduler_helper(
        llm_router=MagicMock(),
        pod_lock_manager=pod_lock_manager,
    )

    assert result is False
    slack_alerting.send_daily_reports.assert_not_awaited()
    assert await _read_report_sent(slack_alerting) == report_sent_before
    pod_lock_manager.acquire_lock.assert_awaited_once_with(
        cronjob_id="slack_daily_report",
        ttl=_DAILY_REPORT_FREQUENCY,
        allow_reentrant=False,
    )


@pytest.mark.asyncio
async def test_daily_report_sent_by_the_pod_that_wins_the_lock():
    slack_alerting: Final = await _slack_alerting_with_due_daily_report()
    report_sent_before: Final = await _read_report_sent(slack_alerting)
    llm_router: Final = MagicMock()
    pod_lock_manager: Final = AsyncMock()
    pod_lock_manager.acquire_lock.return_value = True

    result: Final = await slack_alerting._run_scheduler_helper(
        llm_router=llm_router,
        pod_lock_manager=pod_lock_manager,
    )

    assert result is True
    slack_alerting.send_daily_reports.assert_awaited_once_with(router=llm_router)
    assert await _read_report_sent(slack_alerting) > report_sent_before
    pod_lock_manager.acquire_lock.assert_awaited_once_with(
        cronjob_id="slack_daily_report",
        ttl=_DAILY_REPORT_FREQUENCY,
        allow_reentrant=False,
    )


@pytest.mark.parametrize("lock_state", ["no_pod_lock_manager", "no_redis_configured"])
@pytest.mark.asyncio
async def test_daily_report_still_sent_without_a_working_lock(lock_state: str):
    """Single-pod parity: a missing lock manager, or one whose acquire_lock returns None
    because redis isn't configured, must not suppress the report."""
    slack_alerting: Final = await _slack_alerting_with_due_daily_report()
    report_sent_before: Final = await _read_report_sent(slack_alerting)
    llm_router: Final = MagicMock()
    pod_lock_manager: Final = (
        None if lock_state == "no_pod_lock_manager" else AsyncMock(acquire_lock=AsyncMock(return_value=None))
    )

    result: Final = await slack_alerting._run_scheduler_helper(
        llm_router=llm_router,
        pod_lock_manager=pod_lock_manager,
    )

    assert result is True
    slack_alerting.send_daily_reports.assert_awaited_once_with(router=llm_router)
    assert await _read_report_sent(slack_alerting) > report_sent_before


@pytest.mark.asyncio
async def test_daily_report_lock_not_attempted_before_the_interval_elapses():
    """The lock is a per-window marker, so a pod must not burn it on a check that isn't due yet."""
    slack_alerting: Final = await _slack_alerting_with_due_daily_report()
    await slack_alerting.internal_usage_cache.async_set_cache(key=_REPORT_SENT_KEY, value=time.time())
    pod_lock_manager: Final = AsyncMock()
    pod_lock_manager.acquire_lock.return_value = True

    result: Final = await slack_alerting._run_scheduler_helper(
        llm_router=MagicMock(),
        pod_lock_manager=pod_lock_manager,
    )

    assert result is False
    pod_lock_manager.acquire_lock.assert_not_awaited()
    slack_alerting.send_daily_reports.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduled_daily_report_threads_the_pod_lock_manager_through():
    """The loop in _run_scheduled_daily_report is where the lock manager reaches the gate."""
    slack_alerting: Final = SlackAlerting(alert_types=["daily_reports"])
    pod_lock_manager: Final = AsyncMock()
    slack_alerting._run_scheduler_helper = AsyncMock(side_effect=asyncio.CancelledError)

    with pytest.raises(asyncio.CancelledError):
        await slack_alerting._run_scheduled_daily_report(
            llm_router=MagicMock(),
            pod_lock_manager=pod_lock_manager,
        )

    _, kwargs = slack_alerting._run_scheduler_helper.await_args
    assert kwargs["pod_lock_manager"] is pod_lock_manager


def _slack_alerting_with_env_resolution() -> SlackAlerting:
    slack_alerting: Final = SlackAlerting(alerting=["slack"], internal_usage_cache=DualCache())
    slack_alerting.periodic_started = True
    return slack_alerting


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_group, expected_prefix",
    [
        (Litellm_EntityType.TEAM_MEMBER, "Team Member Budget: Budget Crossed"),
        (Litellm_EntityType.KEY, "Key Budget: Budget Crossed"),
    ],
)
async def test_max_budget_alert_labels_team_member_budget(event_group, expected_prefix):
    slack_alerting: Final = _slack_alerting_with_env_resolution()
    slack_alerting.send_alert = AsyncMock()

    await slack_alerting.budget_alerts(
        type="max_budget_alert",
        user_info=CallInfo(
            spend=10.5,
            max_budget=10.0,
            token="hashed_key",
            user_id="member_1",
            team_id="team_a",
            event_group=event_group,
        ),
    )

    assert slack_alerting.send_alert.await_args.kwargs["message"].startswith(expected_prefix)


@pytest.mark.asyncio
async def test_send_alert_falls_back_to_alerting_webhook_url_env(monkeypatch):
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("ALERTING_WEBHOOK_URL", "https://chat.example.com/hooks/abc")
    slack_alerting: Final = _slack_alerting_with_env_resolution()

    await slack_alerting.send_alert(
        message="budget crossed",
        level="High",
        alert_type=AlertType.budget_alerts,
        alerting_metadata={},
    )

    assert slack_alerting.log_queue[0]["url"] == "https://chat.example.com/hooks/abc"


@pytest.mark.asyncio
async def test_send_alert_prefers_slack_webhook_url_over_fallback(monkeypatch):
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/T0/B0/X0")
    monkeypatch.setenv("ALERTING_WEBHOOK_URL", "https://chat.example.com/hooks/abc")
    slack_alerting: Final = _slack_alerting_with_env_resolution()

    await slack_alerting.send_alert(
        message="budget crossed",
        level="High",
        alert_type=AlertType.budget_alerts,
        alerting_metadata={},
    )

    assert slack_alerting.log_queue[0]["url"] == "https://hooks.slack.com/services/T0/B0/X0"


@pytest.mark.asyncio
async def test_send_alert_raises_when_no_webhook_url_configured(monkeypatch):
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("ALERTING_WEBHOOK_URL", raising=False)
    slack_alerting: Final = _slack_alerting_with_env_resolution()

    with pytest.raises(ValueError, match="SLACK_WEBHOOK_URL / ALERTING_WEBHOOK_URL"):
        await slack_alerting.send_alert(
            message="budget crossed",
            level="High",
            alert_type=AlertType.budget_alerts,
            alerting_metadata={},
        )


SLACK_WEBHOOK_URL: Final = "https://hooks.slack.com/services/test"
THRESHOLD_ALERT: Final = "User Budget: 15% or less of budget remaining\n\n*user_id:* `user-a`"
CROSSED_ALERT: Final = "User Budget: Budget Crossed\n\n*user_id:* `user-b`"


class _SlackWebhookBody(TypedDict):
    text: ReadOnly[str]


_SLACK_WEBHOOK_BODY: Final = TypeAdapter(_SlackWebhookBody)


def _webhook_accepting_posts() -> AsyncMock:
    response: Final = MagicMock(spec=httpx.Response)
    response.status_code = 200
    http_handler: Final = AsyncMock(spec=AsyncHTTPHandler)
    http_handler.post.return_value = response
    return http_handler


def _slack_alerting_flushing_to(http_handler: AsyncHTTPHandler) -> SlackAlerting:
    slack_alerting: Final = SlackAlerting(alerting=["slack"], async_http_handler=http_handler)
    slack_alerting.periodic_started = True
    return slack_alerting


def _queued_slack_alert(text: str) -> AlertQueueItem:
    return {
        "url": SLACK_WEBHOOK_URL,
        "headers": {"Content-type": "application/json"},
        "payload": {"text": text},
        "alert_type": AlertType.budget_alerts,
    }


def _posted_slack_bodies(http_handler: AsyncMock) -> tuple[_SlackWebhookBody, ...]:
    return tuple(_SLACK_WEBHOOK_BODY.validate_json(call.kwargs["data"]) for call in http_handler.post.call_args_list)


async def _send_budget_alert(slack_alerting: SlackAlerting, message: str) -> None:
    await slack_alerting.send_alert(
        message=message,
        level="High",
        alert_type=AlertType.budget_alerts,
        alerting_metadata={},
    )


@pytest.mark.asyncio
async def test_async_send_batch_delivers_every_distinct_alert_queued_in_one_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLACK_WEBHOOK_URL", SLACK_WEBHOOK_URL)
    http_handler: Final = _webhook_accepting_posts()
    slack_alerting: Final = _slack_alerting_flushing_to(http_handler)
    await _send_budget_alert(slack_alerting, THRESHOLD_ALERT)
    await _send_budget_alert(slack_alerting, CROSSED_ALERT)

    await slack_alerting.flush_queue()

    posted_texts: Final = tuple(body["text"] for body in _posted_slack_bodies(http_handler))
    assert len(posted_texts) == 2
    assert THRESHOLD_ALERT in posted_texts[0]
    assert CROSSED_ALERT in posted_texts[1]
    assert not any(text.startswith("[Num Alerts") for text in posted_texts)
    assert slack_alerting.log_queue == []


@pytest.mark.asyncio
async def test_async_send_batch_collapses_only_identical_alerts() -> None:
    http_handler: Final = _webhook_accepting_posts()
    slack_alerting: Final = _slack_alerting_flushing_to(http_handler)
    slack_alerting.log_queue.extend(
        (
            _queued_slack_alert(THRESHOLD_ALERT),
            _queued_slack_alert(CROSSED_ALERT),
            _queued_slack_alert(THRESHOLD_ALERT),
        )
    )

    await slack_alerting.async_send_batch()

    assert _posted_slack_bodies(http_handler) == (
        {"text": f"[Num Alerts: 2]\n\n{THRESHOLD_ALERT}"},
        {"text": CROSSED_ALERT},
    )


def _periodic_flush_tasks() -> list[asyncio.Task[object]]:
    return [
        t
        for t in asyncio.all_tasks()
        if t.get_coro() is not None and t.get_coro().__qualname__ == "SlackAlerting.periodic_flush"
    ]


@pytest.mark.asyncio
async def test_update_values_repeated_alerting_reload_keeps_single_periodic_flush_task() -> None:
    slack_alerting: Final = SlackAlerting(alerting=["slack"])
    try:
        for _ in range(5):
            slack_alerting.update_values(alerting=["slack"])
        await asyncio.sleep(0)
        flush_tasks: Final = _periodic_flush_tasks()
        assert len(flush_tasks) == 1, f"expected 1 periodic_flush task, found {len(flush_tasks)}"
    finally:
        for t in _periodic_flush_tasks():
            t.cancel()
            try:
                await t
            except asyncio.CancelledError:
                pass


@pytest.mark.asyncio
async def test_daily_report_schedule_cache_calls_declare_their_key_family():
    """The report_sent read and write run inside ``service_target("daily_report_schedule")``
    so the background spans read ``redis.get daily_report_schedule`` rather than a bare
    ``redis.get`` with no owner."""
    slack_alerting: Final = await _slack_alerting_with_due_daily_report()
    cache: Final = slack_alerting.internal_usage_cache
    seen: list[tuple[str, str | None]] = []
    real_get, real_set = cache.async_get_cache, cache.async_set_cache

    async def _get(*args, **kwargs):
        seen.append(("get", current_service_target()))
        return await real_get(*args, **kwargs)

    async def _set(*args, **kwargs):
        seen.append(("set", current_service_target()))
        return await real_set(*args, **kwargs)

    with (
        patch.object(cache, "async_get_cache", side_effect=_get),
        patch.object(cache, "async_set_cache", side_effect=_set),
    ):
        result: Final = await slack_alerting._run_scheduler_helper(llm_router=MagicMock(), pod_lock_manager=None)

    assert result is True
    assert seen == [("get", "daily_report_schedule"), ("set", "daily_report_schedule")]
    assert current_service_target() is None


@pytest.fixture
def slack_alerting() -> SlackAlerting:
    return SlackAlerting(
        alerting_threshold=1, internal_usage_cache=DualCache(), alerting=["slack"]
    )

key_info: Final = CallInfo(
    token="test_token",
    spend=81,
    soft_budget=80,
    max_budget=100,
    user_id="test@test.com",
    user_email="test@test.com",
    key_alias="test-key",
    event_group=Litellm_EntityType.KEY,
)

team_info: Final = CallInfo(
    token="test_token",
    spend=160,
    soft_budget=150,
    max_budget=200,
    team_id="team-123",
    team_alias="engineering-team",
    event_group=Litellm_EntityType.TEAM,
)

user_info: Final = CallInfo(
    token="test_token",
    spend=45,
    soft_budget=40,
    max_budget=50,
    user_id="user123",
    event_group=Litellm_EntityType.USER,
)

key_no_max_budget_info: Final = CallInfo(
    token="test_token",
    spend=90,
    soft_budget=85,
    user_id="dev@test.com",
    user_email="dev@test.com",
    key_alias="dev-key",
    event_group=Litellm_EntityType.KEY,
)

@pytest.mark.parametrize(
    "model, optional_params, expected_api_base",
    [
        ("openai/my-fake-model", {"api_base": "my-fake-api-base"}, "my-fake-api-base"),
        ("gpt-5-mini", {}, "https://api.openai.com"),
    ],
)
def test_get_api_base_unit_test(model, optional_params, expected_api_base):
    api_base = get_api_base(model=model, optional_params=optional_params)

    assert api_base == expected_api_base


def test_init():
    slack_alerting = SlackAlerting(
        alerting_threshold=32,
        alerting=["slack"],
        alert_types=[AlertType.llm_exceptions],
        internal_usage_cache=DualCache(),
    )
    assert slack_alerting.alerting_threshold == 32
    assert slack_alerting.alerting == ["slack"]
    assert slack_alerting.alert_types == ["llm_exceptions"]

    slack_no_alerting = SlackAlerting()
    assert slack_no_alerting.alerting == []

    print("passed testing slack alerting init")


@pytest.mark.asyncio
async def test_response_taking_too_long_callback(slack_alerting):
    start_time = datetime.now()
    end_time = start_time + timedelta(seconds=301)
    kwargs = {"model": "test_model", "messages": "test_messages", "litellm_params": {}}
    with patch.object(slack_alerting, "send_alert", new=AsyncMock()) as mock_send_alert:
        await slack_alerting.response_taking_too_long_callback(
            kwargs, None, start_time, end_time
        )
        mock_send_alert.assert_awaited_once()

@pytest.mark.asyncio
async def test_alerting_metadata(slack_alerting):
    """
    Test alerting_metadata is propogated correctly for response taking too long
    """
    start_time = datetime.now()
    end_time = start_time + timedelta(seconds=301)
    kwargs = {
        "model": "test_model",
        "messages": "test_messages",
        "litellm_params": {"metadata": {"alerting_metadata": {"hello": "world"}}},
    }
    with patch.object(slack_alerting, "send_alert", new=AsyncMock()) as mock_send_alert:

        ## RESPONSE TAKING TOO LONG
        await slack_alerting.response_taking_too_long_callback(
            kwargs, None, start_time, end_time
        )
        mock_send_alert.assert_awaited_once()

        assert "hello" in mock_send_alert.call_args[1]["alerting_metadata"]

@pytest.mark.asyncio
async def test_budget_alerts_crossed(slack_alerting):
    user_max_budget = 100
    user_current_spend = 101
    with patch.object(slack_alerting, "send_alert", new=AsyncMock()) as mock_send_alert:
        await slack_alerting.budget_alerts(
            "user_budget",
            user_info=CallInfo(
                token="",
                spend=user_current_spend,
                max_budget=user_max_budget,
                event_group=Litellm_EntityType.USER,
            ),
        )
        mock_send_alert.assert_awaited_once()

@pytest.mark.asyncio
async def test_daily_reports_unit_test(slack_alerting):
    with patch.object(slack_alerting, "send_alert", new=AsyncMock()) as mock_send_alert:
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "test-gpt",
                    "litellm_params": {"model": "gpt-5-mini"},
                    "model_info": {"id": "1234"},
                }
            ]
        )
        deployment_metrics = DeploymentMetrics(
            id="1234",
            failed_request=False,
            latency_per_output_token=20.3,
            updated_at=litellm.utils.get_utc_datetime(),
        )

        updated_val = await slack_alerting.async_update_daily_reports(
            deployment_metrics=deployment_metrics
        )

        assert updated_val == 1

        await slack_alerting.send_daily_reports(router=router)

        mock_send_alert.assert_awaited_once()

_GEMINI_ANSWER: Final = httpx.Response(400, request=httpx.Request("POST", "https://gemini.invalid"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exception", "failed_requests"),
    [
        pytest.param(
            ImageRefusalError(
                message="Gemini refused to return an image, finishReason=IMAGE_SAFETY",
                model="gemini-3.1-flash-image",
                llm_provider="gemini",
                response=_GEMINI_ANSWER,
                provider_specific_fields={"finish_reason": "IMAGE_SAFETY"},
                billed_answer=None,
            ),
            None,
            id="refusal",
        ),
        pytest.param(
            UnservedImageError(
                message="Gemini returned no image, finishReason=STOP",
                model="gemini-3.1-flash-image",
                llm_provider="gemini",
                response=_GEMINI_ANSWER,
                billed_answer=litellm.ImageResponse(data=[]),
            ),
            None,
            id="answer-without-an-image",
        ),
        pytest.param(
            litellm.InternalServerError(message="boom", llm_provider="gemini", model="gemini-3.1-flash-image"),
            1,
            id="server-error",
        ),
    ],
)
async def test_daily_reports_count_no_failed_request_for_an_image_answer_without_an_image(
    exception: Exception, failed_requests: int | None
):
    cache: Final = DualCache()
    slack_alerting: Final = SlackAlerting(alert_types=["daily_reports"], internal_usage_cache=cache, alerting=["slack"])

    await slack_alerting.async_log_failure_event(
        {"litellm_params": {"model_info": {"id": "dep-1"}}, "exception": exception}, None, None, None
    )

    assert await cache.async_get_cache(f"dep-1:{SlackAlertingCacheKeys.failed_requests_key.value}") == failed_requests


@pytest.mark.asyncio
async def test_send_daily_reports_ignores_zero_values():
    router = MagicMock()
    router.registry.return_value.names.return_value = ["model1", "model2", "model3"]

    slack_alerting = SlackAlerting(internal_usage_cache=MagicMock())
    # model1:failed=None, model2:failed=0, model3:failed=10, model1:latency=0; model2:latency=0; model3:latency=None
    slack_alerting.internal_usage_cache.async_batch_get_cache = AsyncMock(
        return_value=[None, 0, 10, 0, 0, None]
    )
    slack_alerting.internal_usage_cache.async_set_cache_pipeline = AsyncMock()

    router.registry.return_value.deployment_dict.side_effect = lambda x: {"litellm_params": {"model": x}}

    with patch.object(slack_alerting, "send_alert", new=AsyncMock()) as mock_send_alert:
        result = await slack_alerting.send_daily_reports(router)

        # Check that the send_alert method was called
        mock_send_alert.assert_called_once()
        message = mock_send_alert.call_args[1]["message"]

        # Ensure the message includes only the non-zero, non-None metrics
        assert "model3" in message
        assert "model2" not in message
        assert "model1" not in message

    assert result == True

@pytest.mark.asyncio
async def test_send_daily_reports_all_zero_or_none():
    router = MagicMock()
    router.registry.return_value.names.return_value = ["model1", "model2", "model3"]

    slack_alerting = SlackAlerting(internal_usage_cache=MagicMock())
    slack_alerting.internal_usage_cache.async_batch_get_cache = AsyncMock(
        return_value=[None, 0, None, 0, None, 0]
    )

    with patch.object(slack_alerting, "send_alert", new=AsyncMock()) as mock_send_alert:
        result = await slack_alerting.send_daily_reports(router)

        # Check that the send_alert method was not called
        mock_send_alert.assert_not_called()

    assert result == False

@pytest.mark.parametrize(
    "alerting_type",
    [
        "token_budget",
        "user_budget",
        "team_budget",
        "organization_budget",
        "proxy_budget",
        "projected_limit_exceeded",
    ],
)
@pytest.mark.parametrize(
    "transport,spend,group,email",
    [
        ("slack", 86, Litellm_EntityType.KEY, "owner@example.test"),
        ("webhook", 101, Litellm_EntityType.KEY, None),
        ("slack", 101, Litellm_EntityType.USER, None),
        ("slack", 101, Litellm_EntityType.KEY, None),
        ("ms_teams", 101, Litellm_EntityType.KEY, None),
    ],
)
async def test_send_token_budget_crossed_alerts(
    alerting_type: str,
    budget_io: _BudgetIO,
    transport: str,
    spend: int,
    group: Litellm_EntityType,
    email: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    slack_alerting: Final = budget_io.alerts([transport] if email else [transport, "email"])
    slack_alerting.alerting_args.log_to_console = True
    requests: Final = budget_io.requests
    user_info: Final = CallInfo(
        token="budget-key",
        spend=spend,
        max_budget=100,
        user_id="budget-owner",
        user_email=email,
        key_alias="Budget key",
        projected_exceeded_date="10/20/2024",
        projected_spend=200,
        event_group=group,
    )
    for _ in range(50):
        await slack_alerting.budget_alerts(type=alerting_type, user_info=user_info)
    assert len(requests) == 1
    assert "Budget key" in requests[0].content.decode()
    assert caplog.text.count("{'text': ") == (transport != "webhook")
    if transport == "webhook":
        assert json.loads(requests[0].content)["event"] == "budget_crossed"
    if alerting_type == "user_budget" and spend == 101:
        assert "User Budget: Budget Crossed" in requests[0].content.decode()


@pytest.mark.parametrize(
    "model, api_base, llm_provider, vertex_project, vertex_location",
    [
        ("gpt-5-mini", None, "openai", None, None),
        (
            "azure/gpt-5-mini",
            "https://openai-gpt-4-test-v-1.openai.azure.com",
            "azure",
            None,
            None,
        ),
        ("gemini-3.8-flash", None, "vertex_ai", "hardy-device-38811", "us-central1"),
    ],
)
@pytest.mark.parametrize("error_code", [500, 408, 400])
@pytest.mark.asyncio
async def test_outage_alerting_called(
    model, api_base, llm_provider, vertex_project, vertex_location, error_code
):
    """
    If call fails, outage alert is called

    If multiple calls fail, outage alert is sent
    """
    slack_alerting = SlackAlerting(alerting=["webhook"])

    litellm.callbacks = [slack_alerting]

    error_to_raise: Optional[APIError] = None

    if error_code == 400:
        print("RAISING 400 ERROR CODE")
        error_to_raise = litellm.BadRequestError(
            message="this is a bad request",
            model=model,
            llm_provider=llm_provider,
        )
    elif error_code == 408:
        print("RAISING 408 ERROR CODE")
        error_to_raise = litellm.Timeout(
            message="A timeout occurred", model=model, llm_provider=llm_provider
        )
    elif error_code == 500:
        print("RAISING 500 ERROR CODE")
        error_to_raise = litellm.ServiceUnavailableError(
            message="API is unavailable",
            model=model,
            llm_provider=llm_provider,
            response=httpx.Response(
                status_code=503,
                request=httpx.Request(
                    method="completion",
                    url="https://github.com/BerriAI/litellm",
                ),
            ),
        )

    router = Router(
        model_list=[
            {
                "model_name": model,
                "litellm_params": {
                    "model": model,
                    "api_key": os.getenv("AZURE_AI_API_KEY"),
                    "api_base": api_base,
                    "vertex_location": vertex_location,
                    "vertex_project": vertex_project,
                },
            }
        ],
        num_retries=0,
        allowed_fails=100,
    )

    slack_alerting.update_values(llm_router=router)
    with patch.object(
        slack_alerting, "outage_alerts", new=AsyncMock()
    ) as mock_outage_alert:
        try:
            await router.acompletion(
                model=model,
                messages=[{"role": "user", "content": "Hey!"}],
                mock_response=error_to_raise,
            )
        except Exception as e:
            pass

        mock_outage_alert.assert_called_once()

    with patch.object(slack_alerting, "send_alert", new=AsyncMock()) as mock_send_alert:
        for _ in range(6):
            try:
                await router.acompletion(
                    model=model,
                    messages=[{"role": "user", "content": "Hey!"}],
                    mock_response=error_to_raise,
                )
            except Exception as e:
                pass
        await asyncio.sleep(3)
        if error_code == 500 or error_code == 408:
            mock_send_alert.assert_called_once()
        else:
            mock_send_alert.assert_not_called()

@pytest.mark.parametrize(
    "model, api_base, llm_provider, vertex_project, vertex_location",
    [
        ("gpt-5-mini", None, "openai", None, None),
        (
            "azure/gpt-5-mini",
            "https://openai-gpt-4-test-v-1.openai.azure.com",
            "azure",
            None,
            None,
        ),
        ("gemini-3.8-flash", None, "vertex_ai", "hardy-device-38811", "us-central1"),
    ],
)
@pytest.mark.parametrize("error_code", [500, 408, 400])
@pytest.mark.asyncio
async def test_region_outage_alerting_called(
    model, api_base, llm_provider, vertex_project, vertex_location, error_code
):
    """
    If call fails, outage alert is called

    If multiple calls fail, outage alert is sent
    """
    slack_alerting = SlackAlerting(
        alerting=["webhook"], alert_types=[AlertType.region_outage_alerts]
    )

    litellm.callbacks = [slack_alerting]

    error_to_raise: Optional[APIError] = None

    if error_code == 400:
        print("RAISING 400 ERROR CODE")
        error_to_raise = litellm.BadRequestError(
            message="this is a bad request",
            model=model,
            llm_provider=llm_provider,
        )
    elif error_code == 408:
        print("RAISING 408 ERROR CODE")
        error_to_raise = litellm.Timeout(
            message="A timeout occurred", model=model, llm_provider=llm_provider
        )
    elif error_code == 500:
        print("RAISING 500 ERROR CODE")
        error_to_raise = litellm.ServiceUnavailableError(
            message="API is unavailable",
            model=model,
            llm_provider=llm_provider,
            response=httpx.Response(
                status_code=503,
                request=httpx.Request(
                    method="completion",
                    url="https://github.com/BerriAI/litellm",
                ),
            ),
        )

    router = Router(
        model_list=[
            {
                "model_name": model,
                "litellm_params": {
                    "model": model,
                    "api_key": os.getenv("AZURE_AI_API_KEY"),
                    "api_base": api_base,
                    "vertex_location": vertex_location,
                    "vertex_project": vertex_project,
                },
                "model_info": {"id": "1"},
            },
            {
                "model_name": model,
                "litellm_params": {
                    "model": model,
                    "api_key": os.getenv("AZURE_AI_API_KEY"),
                    "api_base": api_base,
                    "vertex_location": vertex_location,
                    "vertex_project": "vertex_project-2",
                },
                "model_info": {"id": "2"},
            },
        ],
        num_retries=0,
        allowed_fails=100,
    )

    slack_alerting.update_values(llm_router=router)
    with patch.object(slack_alerting, "send_alert", new=AsyncMock()) as mock_send_alert:
        for idx in range(6):
            if idx % 2 == 0:
                deployment_id = "1"
            else:
                deployment_id = "2"
            await slack_alerting.region_outage_alerts(
                exception=error_to_raise, deployment_id=deployment_id  # type: ignore
            )
        if model == "gemini-3.8-flash" and (error_code == 500 or error_code == 408):
            mock_send_alert.assert_called_once()
        else:
            mock_send_alert.assert_not_called()

@pytest.mark.asyncio
async def test_print_alerting_payload_warning():
    """
    Test if alerts are printed to verbose logger when log_to_console=True
    """
    litellm.set_verbose = True
    import logging

    from litellm._logging import verbose_proxy_logger
    from litellm.integrations.SlackAlerting.batching_handler import send_to_webhook

    # Create a string buffer to capture log output
    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    verbose_proxy_logger.addHandler(handler)
    verbose_proxy_logger.setLevel(logging.WARNING)

    # Create SlackAlerting instance with log_to_console=True
    slack_alerting = SlackAlerting(
        alerting_threshold=0.0000001,
        alerting=["slack"],
        alert_types=[AlertType.llm_exceptions],
        internal_usage_cache=DualCache(),
    )
    slack_alerting.alerting_args.log_to_console = True

    test_payload = {"text": "Test alert message"}

    # Send an alert
    with patch.object(
        slack_alerting.async_http_handler, "post", new=AsyncMock()
    ) as mock_post:
        await send_to_webhook(
            slackAlertingInstance=slack_alerting,
            item={
                "url": "https://example.com",
                "headers": {"Content-Type": "application/json"},
                "payload": {"text": "Test alert message"},
            },
            count=1,
        )

    # Check if the payload was logged
    log_output = log_stream.getvalue()
    print(log_output)
    assert "Test alert message" in log_output

    # Clean up
    verbose_proxy_logger.removeHandler(handler)
    log_stream.close()

@pytest.mark.asyncio
async def test_soft_budget_alerts():
    """
    Test if soft budget alerts (warnings when approaching budget limit) work correctly
    - Test alert is sent when spend reaches 80% of budget
    """
    slack_alerting = SlackAlerting(alerting=["webhook"])

    with patch.object(slack_alerting, "send_alert", new=AsyncMock()) as mock_send_alert:
        # Test 80% threshold
        user_info = CallInfo(
            token="test_token",
            spend=80,  # $80 spent
            soft_budget=80,
            user_id="test@test.com",
            user_email="test@test.com",
            key_alias="test-key",
            event_group=Litellm_EntityType.KEY,
        )

        await slack_alerting.budget_alerts(
            type="soft_budget",
            user_info=user_info,
        )
        mock_send_alert.assert_called_once()

        # Verify alert message contains correct percentage
        alert_message = mock_send_alert.call_args[1]["message"]

        print("GOT MESSAGE\n\n", alert_message)

        expected_message = (
            "Soft Budget Crossed: Total Soft Budget:`80.0`\n"
            "\n"
            "*spend:* `80.0`\n"
            "*soft_budget:* `80.0`\n"
            "*user_id:* `test@test.com`\n"
            "*user_email:* `test@test.com`\n"
            "*key_alias:* `test-key`\n"
            "*event_group:* `key`\n"
        )
        assert alert_message == expected_message

@pytest.mark.parametrize(
    "entity_info",
    [
        key_info,
        team_info,
        user_info,
        key_no_max_budget_info,
    ],
)
@pytest.mark.asyncio
async def test_soft_budget_alerts_webhook(entity_info):
    """
    Tests that soft budget alerts are triggered for different entity types.

    Tests:
    - Key with max budget
    - Team
    - User
    - Key without max budget
    """
    slack_alerting = SlackAlerting(alerting=["webhook"])

    with patch.object(slack_alerting, "send_alert", new=AsyncMock()) as mock_send_alert:
        # Test entity hit soft budget limit
        await slack_alerting.budget_alerts(
            type="soft_budget",
            user_info=entity_info,
        )
        mock_send_alert.assert_called_once()

        # Verify the webhook event
        call_args = mock_send_alert.call_args[1]
        logged_webhook_event: WebhookEvent = call_args["user_info"]

        # Validate the webhook event has all expected fields
        assert logged_webhook_event.spend == entity_info.spend
        assert logged_webhook_event.soft_budget == entity_info.soft_budget
        assert logged_webhook_event.max_budget == entity_info.max_budget
        assert logged_webhook_event.user_id == entity_info.user_id
        assert logged_webhook_event.user_email == entity_info.user_email
        assert logged_webhook_event.key_alias == entity_info.key_alias
        assert logged_webhook_event.event_group == entity_info.event_group


@pytest.mark.asyncio
@pytest.mark.parametrize("profile_row", ({"litellm_provider": "bedrock"}, None), ids=("unpriced_row", "no_row"))
async def test_model_added_alert_shows_served_prices_for_an_unpriced_bedrock_arn_base_model(
    monkeypatch: pytest.MonkeyPatch, profile_row: dict[str, str] | None
) -> None:
    served: Final = "bedrock/anthropic.slack-alert-served-test"
    profile: Final = "bedrock/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/slack-alert-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            served: {"litellm_provider": "bedrock", "mode": "chat", "input_cost_per_token": 0.03},
            **({profile: profile_row} if profile_row is not None else {}),
        },
    )
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/T0/B0/X0")
    slack_alerting: Final = _slack_alerting_with_env_resolution()
    await slack_alerting.model_added_alert("by-model-id", served, RouterModelInfo(base_model=profile))
    message: Final = slack_alerting.log_queue[0]["payload"]["text"]
    assert f"Base Model: `{profile}`" in message
    assert "input_cost_per_token: 0.03000000" in message


@pytest.mark.asyncio
async def test_key_created_email_reports_failure_when_the_smtp_server_refuses(monkeypatch):
    def refuse_connection(*args, **kwargs):
        raise ConnectionRefusedError("smtp server is down")

    monkeypatch.setenv("SMTP_HOST", "smtp.invalid")
    monkeypatch.setenv("SMTP_SENDER_EMAIL", "proxy@example.com")
    monkeypatch.setattr("smtplib.SMTP", refuse_connection)
    monkeypatch.setattr("smtplib.SMTP_SSL", refuse_connection)

    delivered = await SlackAlerting(alerting=["email"]).send_key_created_or_user_invited_email(
        webhook_event=WebhookEvent(
            event="key_created",
            event_group=Litellm_EntityType.KEY,
            event_message="API Key Created",
            token="hashed-token",
            spend=0.0,
            max_budget=None,
            user_id="alice",
            user_email="alice@example.com",
        )
    )

    assert delivered is False


@pytest.mark.asyncio
async def test_key_created_email_carries_the_usable_key_instead_of_its_hash(monkeypatch):
    sent_html: Final[list[str]] = []

    async def capture_email(receiver_email, subject, html):
        sent_html.append(html)
        return True

    monkeypatch.setattr("litellm.proxy.utils.send_email", capture_email)

    delivered = await SlackAlerting(alerting=["email"]).send_key_created_or_user_invited_email(
        webhook_event=WebhookEvent(
            event="key_created",
            event_group=Litellm_EntityType.KEY,
            event_message="API Key Created",
            token="hashed-token",
            spend=0.0,
            max_budget=None,
            user_id="alice",
            user_email="alice@example.com",
        ),
        virtual_key="usable-virtual-key",
    )

    assert delivered is True
    assert "usable-virtual-key" in sent_html[0]
    assert "hashed-token" not in sent_html[0]


@pytest.mark.asyncio
async def test_key_created_email_shows_a_custom_key_with_markup_characters_as_typed(monkeypatch):
    sent_html: Final[list[str]] = []

    async def capture_email(receiver_email, subject, html):
        sent_html.append(html)
        return True

    monkeypatch.setattr("litellm.proxy.utils.send_email", capture_email)

    await SlackAlerting(alerting=["email"]).send_key_created_or_user_invited_email(
        webhook_event=WebhookEvent(
            event="key_created",
            event_group=Litellm_EntityType.KEY,
            event_message="API Key Created",
            token="hashed-token",
            spend=0.0,
            max_budget=None,
            user_id="alice",
            user_email="alice@example.com",
        ),
        virtual_key="custom<b>&key",
    )

    assert "custom&lt;b&gt;&amp;key" in sent_html[0]
    assert "custom<b>&key" not in sent_html[0]


@pytest.mark.asyncio
async def test_key_created_email_leaves_the_key_out_when_the_operator_turns_it_off(monkeypatch):
    sent_html: Final[list[str]] = []

    async def capture_email(receiver_email, subject, html):
        sent_html.append(html)
        return True

    monkeypatch.setattr("litellm.proxy.utils.send_email", capture_email)
    monkeypatch.setenv("EMAIL_INCLUDE_API_KEY", "false")

    await SlackAlerting(alerting=["email"]).send_key_created_or_user_invited_email(
        webhook_event=WebhookEvent(
            event="key_created",
            event_group=Litellm_EntityType.KEY,
            event_message="API Key Created",
            token="hashed-token",
            spend=0.0,
            max_budget=None,
            user_id="alice",
            user_email="alice@example.com",
        ),
        virtual_key="usable-virtual-key",
    )

    assert "usable-virtual-key" not in sent_html[0]
    assert "hashed-token" not in sent_html[0]
    assert "retrieve from dashboard" in sent_html[0]


# The model-outage key format the writer must use now. A bare deployment_id can collide with the
# model-cooldown store on shared Redis when a deployment is configured with an ID equal to a
# cooldown key, so model-outage reads and writes carry this prefix. The provider-region key format
# stays `provider + region_name`.
_SLACK_MODEL_OUTAGE_KEY_PREFIX: Final = "slack-outage:"


def _model_outage_alerting(router: Router | None = None) -> SlackAlerting:
    alerting: Final = SlackAlerting(
        alerting=["webhook"],
        alert_types=[AlertType.outage_alerts],
        internal_usage_cache=DualCache(),
        alerting_args={
            "minor_outage_alert_threshold": 1,
            "major_outage_alert_threshold": 2,
            "max_outage_alert_list_size": 10,
        },
    )
    if router is None:
        router = MagicMock()
        router.registry.return_value.deployment.return_value = MagicMock(
            litellm_params=MagicMock(model="anthropic/claude-a", custom_llm_provider="anthropic")
        )
    alerting.llm_router = router
    return alerting


async def _trigger_model_outage(alerting: SlackAlerting, deployment_id: str) -> None:
    exception: Final = litellm.ServiceUnavailableError(
        message="server down",
        model="anthropic/claude-a",
        llm_provider="anthropic",
        response=httpx.Response(
            status_code=503,
            request=httpx.Request("completion", "https://example.invalid"),
        ),
    )
    with patch.object(alerting, "send_alert", new=AsyncMock()):
        await alerting.outage_alerts(exception=exception, deployment_id=deployment_id)


@pytest.mark.asyncio
async def test_model_outage_writer_leaves_a_colliding_cooldown_key_alone() -> None:
    """A deployment configured with ID equal to a model-cooldown store key must not have its
    cooldown record overwritten by the outage writer: the writer uses ``slack-outage:<id>``, so a
    pre-existing value under the raw ID stays whatever it was."""
    collider: Final = 'model-cooldown:["w1","openai/x"]'
    cooldown_value: Final = {"timestamp": 1_730_000_000.0, "cooldown_time": 60.0}
    alerting: Final = _model_outage_alerting()
    await alerting.internal_usage_cache.async_set_cache(key=collider, value=cooldown_value)

    await _trigger_model_outage(alerting, deployment_id=collider)

    assert await alerting.internal_usage_cache.async_get_cache(key=collider) == cooldown_value
    outage: Final = await alerting.internal_usage_cache.async_get_cache(key=_SLACK_MODEL_OUTAGE_KEY_PREFIX + collider)
    assert outage is not None
    assert outage["model_id"] == collider
    assert outage["alerts"] == [503]


@pytest.mark.asyncio
async def test_model_outage_alerts_count_up_and_set_their_sent_flags_under_the_namespaced_key() -> None:
    """A normal deployment's outage state advances under ``slack-outage:<id>`` the same way it did
    under the bare id: errors accumulate, the minor alert goes once, then the major alert goes
    once, and the raw id is never written."""
    deployment_id: Final = "dep-normal"
    alerting: Final = _model_outage_alerting()

    async def read_state() -> dict[str, object]:
        state = await alerting.internal_usage_cache.async_get_cache(
            key=_SLACK_MODEL_OUTAGE_KEY_PREFIX + deployment_id
        )
        return {key: list(value) if isinstance(value, list) else value for key, value in state.items()}

    await _trigger_model_outage(alerting, deployment_id=deployment_id)
    initial_state: Final = await read_state()
    await _trigger_model_outage(alerting, deployment_id=deployment_id)
    minor_state: Final = await read_state()
    await _trigger_model_outage(alerting, deployment_id=deployment_id)
    major_state: Final = await read_state()

    assert initial_state["alerts"] == [503]
    assert initial_state["minor_alert_sent"] is False
    assert minor_state["alerts"] == [503, 503]
    assert minor_state["minor_alert_sent"] is True
    assert minor_state["major_alert_sent"] is False
    assert major_state["alerts"] == [503, 503, 503]
    assert major_state["minor_alert_sent"] is True
    assert major_state["major_alert_sent"] is True
    assert await alerting.internal_usage_cache.async_get_cache(key=deployment_id) is None


@pytest.mark.asyncio
async def test_provider_region_outage_key_is_not_changed_by_the_model_outage_namespace() -> None:
    """The provider-region writer keeps its own key format, ``provider + region_name``. The model
    namespace prefix applies to the per-model path only."""
    deployment_id: Final = "dep-region"
    router: Final = MagicMock()
    router.registry.return_value.deployment.return_value = MagicMock(
        litellm_params=MagicMock(
            model="openai/gpt-5", custom_llm_provider="openai", region_name="us-east"
        )
    )
    alerting: Final = _model_outage_alerting(router=router)

    exception: Final = litellm.ServiceUnavailableError(
        message="server down",
        model="openai/gpt-5",
        llm_provider="openai",
        response=httpx.Response(
            status_code=503,
            request=httpx.Request("completion", "https://example.invalid"),
        ),
    )
    await alerting.region_outage_alerts(exception=exception, deployment_id=deployment_id)

    assert await alerting.internal_usage_cache.async_get_cache(key="openaius-east") is not None
    assert (
        await alerting.internal_usage_cache.async_get_cache(key=_SLACK_MODEL_OUTAGE_KEY_PREFIX + "openaius-east")
    ) is None
    assert (
        await alerting.internal_usage_cache.async_get_cache(key=_SLACK_MODEL_OUTAGE_KEY_PREFIX + deployment_id)
    ) is None


@pytest.mark.asyncio
async def test_model_outage_state_does_not_inherit_or_delete_the_old_raw_key() -> None:
    """Clean cutover: an old state left under the raw deployment_id, which could be a cooldown
    record on shared Redis, stays as it was, and the outage count starts fresh under the
    namespaced key instead of continuing from it."""
    deployment_id: Final = "dep-clean-cutover"
    alerting: Final = _model_outage_alerting()
    pre_existing: Final = {
        "model_id": deployment_id,
        "alerts": [503, 503, 503, 503, 503, 503, 503, 503, 503],
        "minor_alert_sent": True,
        "major_alert_sent": True,
        "last_updated_at": 1.0,
    }
    await alerting.internal_usage_cache.async_set_cache(key=deployment_id, value=pre_existing)

    await _trigger_model_outage(alerting, deployment_id=deployment_id)

    assert await alerting.internal_usage_cache.async_get_cache(key=deployment_id) == pre_existing
    fresh_state: Final = await alerting.internal_usage_cache.async_get_cache(
        key=_SLACK_MODEL_OUTAGE_KEY_PREFIX + deployment_id
    )
    assert (list(fresh_state["alerts"]), fresh_state["minor_alert_sent"], fresh_state["major_alert_sent"]) == (
        [503],
        False,
        False,
    )

