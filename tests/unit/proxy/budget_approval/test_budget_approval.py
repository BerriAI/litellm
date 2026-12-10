import hashlib
import hmac
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.budget_approval.models import DailySpendPoint, ModelSpendSlice, UsageChartData
from litellm.proxy.budget_approval.service import (
    KeyBudgetApprovalService,
    SlackInteractionPayload,
    verify_slack_signature,
)
from litellm.proxy.budget_approval.slack_blocks import SlackBudgetApprovalBlocks
from litellm.proxy.budget_approval.usage_chart import BudgetUsageChartGenerator


class _FakeTable:
    def __init__(self, rows: dict[str, SimpleNamespace] | None = None, id_field: str = "request_id") -> None:
        self.rows: dict[str, SimpleNamespace] = rows if rows is not None else {}  # mutable-ok: in-memory test double
        self._id_field = id_field

    async def create(self, *, data: dict[str, object]) -> SimpleNamespace:
        row = SimpleNamespace(**data)
        self.rows[str(data[self._id_field])] = row
        return row

    async def find_unique(self, *, where: dict[str, object]) -> SimpleNamespace | None:
        key = str(where[self._id_field])
        return self.rows.get(key)

    async def find_many(
        self, *, where: dict[str, object], order: object = None, take: int = 50
    ) -> list[SimpleNamespace]:
        matched = [
            row
            for row in self.rows.values()
            if all(getattr(row, k, None) == v for k, v in where.items() if not isinstance(v, dict))
        ]
        return matched[:take]

    async def count(self, *, where: dict[str, object]) -> int:
        return len(await self.find_many(where=where, take=1000))

    async def update(self, *, where: dict[str, object], data: dict[str, object]) -> SimpleNamespace:
        key = str(where[self._id_field])
        row = self.rows[key]
        for k, v in data.items():
            setattr(row, k, v)
        return row

    async def update_many(self, *, where: dict[str, object], data: dict[str, object]) -> int:
        updated = 0
        for row in self.rows.values():
            if all(getattr(row, k, None) == v for k, v in where.items()):
                for k, v in data.items():
                    setattr(row, k, v)
                updated += 1
        return updated


class _FakePrismaClient:
    def __init__(self, *, token: str, max_budget: float, spend: float) -> None:
        self.requests = _FakeTable(id_field="request_id")
        self.tokens = _FakeTable(
            rows={
                token: SimpleNamespace(
                    token=token,
                    max_budget=max_budget,
                    spend=spend,
                    key_alias="eks-agent-prod",
                    team_id="team-platform",
                )
            },
            id_field="token",
        )
        self.daily_spend = _FakeTable(
            rows={
                "d1": SimpleNamespace(
                    id="d1",
                    api_key=token,
                    date="2026-12-07",
                    model="claude-sonnet-4-6",
                    model_group="claude-sonnet-4-6",
                    spend=max_budget * 0.30,
                    api_requests=140,
                ),
                "d2": SimpleNamespace(
                    id="d2",
                    api_key=token,
                    date="2026-12-08",
                    model="claude-sonnet-4-6",
                    model_group="claude-sonnet-4-6",
                    spend=max_budget * 0.35,
                    api_requests=175,
                ),
                "d3": SimpleNamespace(
                    id="d3",
                    api_key=token,
                    date="2026-12-09",
                    model="gpt-5-mini",
                    model_group="gpt-5-mini",
                    spend=max_budget * 0.27,
                    api_requests=95,
                ),
            },
            id_field="id",
        )
        self.audit_logs = _FakeTable(id_field="id")
        self.db = SimpleNamespace(
            litellm_keybudgetincreaserequest=self.requests,
            litellm_verificationtoken=self.tokens,
            litellm_dailyuserspend=self.daily_spend,
            litellm_auditlog=self.audit_logs,
        )


def test_chart_generator_renders_valid_png() -> None:
    generator = BudgetUsageChartGenerator()
    png = generator.render_png(
        UsageChartData(
            key_label="eks-agent-prod",
            team_label="Platform Engineering",
            current_spend=92.0,
            current_max_budget=100.0,
            threshold_pct=90,
            daily_points=(
                DailySpendPoint(date="2026-12-07", spend=30.0, requests=100),
                DailySpendPoint(date="2026-12-08", spend=35.0, requests=120),
                DailySpendPoint(date="2026-12-09", spend=27.0, requests=90),
            ),
            model_slices=(
                ModelSpendSlice(model="claude-sonnet-4-6", spend=65.0),
                ModelSpendSlice(model="gpt-5-mini", spend=27.0),
            ),
        )
    )
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 100


def test_verify_slack_signature_accepts_valid_and_rejects_tampered() -> None:
    secret = "test-signing-secret"
    ts = str(int(time.time()))
    body = b"payload=%7B%7D"
    digest = hmac.new(secret.encode(), f"v0:{ts}:".encode() + body, hashlib.sha256).hexdigest()
    sig = f"v0={digest}"

    assert verify_slack_signature(signing_secret=secret, timestamp=ts, raw_body=body, signature=sig) is True
    assert verify_slack_signature(signing_secret=secret, timestamp=ts, raw_body=body + b"x", signature=sig) is False
    assert (
        verify_slack_signature(
            signing_secret=secret,
            timestamp=str(int(time.time()) - 900),
            raw_body=body,
            signature=sig,
        )
        is False
    )


@pytest.mark.asyncio
async def test_e2e_threshold_trigger_dedup_and_slack_approval_records_audit_log() -> None:
    token_hash = "hashed-key-agent-001"
    prisma = _FakePrismaClient(token=token_hash, max_budget=100.0, spend=92.0)
    cache = SimpleNamespace(async_delete_cache=AsyncMock())
    posted: list[dict[str, object]] = []  # mutable-ok: test capture

    def _handler(request: httpx.Request) -> httpx.Response:
        posted.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True, "channel": "C_TEAM_LEADS", "ts": "1796855000.000100"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        service = KeyBudgetApprovalService(
            prisma_client=prisma,
            user_api_key_cache=cache,  # pyright: ignore[reportArgumentType]  # test double
            http_client=client,
        )

        # Below 90% does not trigger
        below = UserAPIKeyAuth(
            token=token_hash,
            key_alias="eks-agent-prod",
            team_id="team-platform",
            team_alias="Platform Engineering",
            spend=85.0,
            max_budget=100.0,
            team_metadata={
                "budget_approval_slack_webhook_url": "https://hooks.slack.test/services/T/B/X",
                "team_lead_slack_id": "@sarah.chen",
            },
        )
        assert await service.maybe_trigger_for_key(below) is None
        assert len(posted) == 0

        # At 92% (>= 90%), triggers request + chart + Slack Block Kit card
        above = below.model_copy(update={"spend": 92.0})
        created = await service.maybe_trigger_for_key(above)
        assert created is not None
        assert created.status == "pending_review"
        assert created.requested_max_budget == 200.0
        assert created.approver_slack_target == "@sarah.chen"
        assert len(posted) == 1
        assert any(b.get("type") == "image" for b in posted[0]["blocks"])  # type: ignore[index]  # test JSON
        assert any(b.get("type") == "actions" for b in posted[0]["blocks"])  # type: ignore[index]  # test JSON

        # Duplicate call at same budget cap does not re-notify
        assert await service.maybe_trigger_for_key(above) is None
        assert len(posted) == 1

        # Chart PNG is persisted and retrievable
        png_bytes = await service.get_chart_png(created.request_id)
        assert png_bytes is not None and png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

        # Team lead clicks "Approve 2x" in Slack
        interaction = SlackInteractionPayload.model_validate(
            {
                "user": {"id": "U_SARAH_LEAD", "name": "Sarah Chen"},
                "actions": [
                    {
                        "action_id": SlackBudgetApprovalBlocks.APPROVE_DOUBLE_ACTION_ID,
                        "value": json.dumps({"request_id": created.request_id, "new_max_budget": 200.0}),
                    }
                ],
                "response_url": "https://hooks.slack.test/actions/resp/1",
            }
        )
        resolved_payload = await service.handle_slack_interaction(interaction)
        assert resolved_payload["replace_original"] is True
        assert "Approved" in str(resolved_payload["text"])

        # Token max_budget updated, cache evicted, and LiteLLM_AuditLog written
        assert prisma.tokens.rows[token_hash].max_budget == 200.0
        cache.async_delete_cache.assert_awaited_once_with(token_hash)
        assert len(prisma.audit_logs.rows) == 1
        audit_row = next(iter(prisma.audit_logs.rows.values()))
        assert audit_row.changed_by == "Sarah Chen (slack:U_SARAH_LEAD)"
        assert audit_row.before_value.data["max_budget"] == 100.0
        assert audit_row.updated_values.data["max_budget"] == 200.0

        # Second click on already-approved request fails cleanly
        with pytest.raises(RuntimeError, match="no longer pending"):
            await service.handle_slack_interaction(interaction)


@pytest.mark.asyncio
async def test_oss_quota_enforces_ten_all_time_requests_and_enterprise_is_unlimited() -> None:
    prisma = _FakePrismaClient(token="tok-0", max_budget=100.0, spend=95.0)
    cache = SimpleNamespace(async_delete_cache=AsyncMock())

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "channel": "C_TEAM", "ts": "1796855000.000200"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        oss_service = KeyBudgetApprovalService(
            prisma_client=prisma,
            user_api_key_cache=cache,  # pyright: ignore[reportArgumentType]  # test double
            http_client=client,
            is_enterprise=False,
        )

        for idx in range(10):
            key = UserAPIKeyAuth(
                token=f"tok-{idx}",
                key_alias=f"agent-key-{idx}",
                spend=95.0,
                max_budget=100.0,
                team_metadata={"budget_approval_slack_webhook_url": "https://hooks.slack.test/services/T/B/X"},
            )
            created = await oss_service.maybe_trigger_for_key(key)
            assert created is not None

        oss_quota = await oss_service.get_quota()
        assert oss_quota.is_enterprise is False
        assert oss_quota.used_all_time == 10
        assert oss_quota.limit_all_time == 10
        assert oss_quota.remaining == 0

        eleventh = UserAPIKeyAuth(
            token="tok-10",
            key_alias="agent-key-10",
            spend=95.0,
            max_budget=100.0,
            team_metadata={"budget_approval_slack_webhook_url": "https://hooks.slack.test/services/T/B/X"},
        )
        assert await oss_service.maybe_trigger_for_key(eleventh) is None

        enterprise_service = KeyBudgetApprovalService(
            prisma_client=prisma,
            user_api_key_cache=cache,  # pyright: ignore[reportArgumentType]  # test double
            http_client=client,
            is_enterprise=True,
        )
        ent_quota = await enterprise_service.get_quota()
        assert ent_quota.is_enterprise is True
        assert ent_quota.limit_all_time is None
        assert ent_quota.remaining is None
        assert await enterprise_service.maybe_trigger_for_key(eleventh) is not None


@pytest.mark.asyncio
async def test_lens_insights_client_consumes_lens_spend_insights_api() -> None:
    from litellm.integrations.lens.remote import LensConnection
    from litellm.proxy.budget_approval.lens_insights import (
        BudgetApprovalLensInsightsClient,
        format_lens_slack_line,
    )

    seen_urls: list[str] = []  # mutable-ok: test capture
    seen_auth: list[str] = []  # mutable-ok: test capture

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_auth.append(request.headers.get("authorization", ""))
        return httpx.Response(
            200,
            json={
                "entity_type": "key",
                "entity_id": "tok-hash-123",
                "scope": "key:tok-hash-123",
                "total_spend_usd": 92.5,
                "sessions": 148,
                "ai_utilization_score": 79,
                "avoidable_waste_usd": 16.65,
                "avoidable_waste_pct": 18,
                "cache_hit_pct": 42,
                "avg_difficulty": 6.4,
                "work_mix": [{"label": "Coding", "pct": 72, "spend_usd": 66.6}],
                "model_mix": [{"model": "claude-sonnet-4-5", "pct": 59, "spend_usd": 54.6}],
                "waste_drivers": [],
                "spike_session": None,
                "recommendation": "approve",
                "recommendation_reason": "Low avoidable waste (18%) and 42% prompt cache efficiency across 148 sessions.",
            },
        )

    service_token = "t" * 32
    conn = LensConnection(url="https://lens.internal", token=service_token)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        insights_client = BudgetApprovalLensInsightsClient(connection=conn, http_client=client)
        insights = await insights_client.fetch_key_insights(key_id="tok-hash-123")

    assert insights is not None
    assert seen_urls == ["https://lens.internal/lens/insights/keys/tok-hash-123"]
    assert seen_auth == [f"Bearer {service_token}"]
    assert insights.ai_utilization_score == 79
    assert insights.recommendation == "approve"
    line = format_lens_slack_line(insights)
    assert "Lens AI Utilization: 79/100" in line
    assert "Approve increase" in line
    assert "claude-sonnet-4-5 (59%)" in line
