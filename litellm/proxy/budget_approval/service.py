import base64
import hashlib
import hmac
import os
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Final
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LitellmTableNames, UserAPIKeyAuth
from litellm.proxy.budget_approval.lens_insights import BudgetApprovalLensInsightsService
from litellm.proxy.budget_approval.models import (
    ApprovalSource,
    BudgetApprovalAuditRecord,
    BudgetApprovalQuota,
    DailySpendPoint,
    KeyBudgetApprovalConfig,
    KeyBudgetApprovalRequest,
    ModelSpendSlice,
    UsageChartData,
)
from litellm.proxy.budget_approval.slack_blocks import SlackBudgetApprovalBlocks
from litellm.proxy.budget_approval.usage_chart import BudgetUsageChartGenerator
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

OSS_MAX_ALL_TIME_BUDGET_APPROVAL_REQUESTS: Final = 10

_REQUEST_ADAPTER: Final = TypeAdapter(KeyBudgetApprovalRequest)
_REQUESTS_ADAPTER: Final = TypeAdapter(tuple[KeyBudgetApprovalRequest, ...])
_AUDIT_ADAPTER: Final = TypeAdapter(tuple[BudgetApprovalAuditRecord, ...])


class _DailySpendRow(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True, extra="ignore")

    date: str
    model: str | None = None
    model_group: str | None = None
    spend: float = 0.0
    api_requests: int = 0


class _TokenRow(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True, extra="ignore")

    token: str
    max_budget: float | None = None
    spend: float = 0.0
    key_alias: str | None = None
    team_id: str | None = None


class _SlackInteractionAction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    action_id: str
    value: str = "{}"


class _SlackInteractionUser(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str
    username: str | None = None
    name: str | None = None


class SlackInteractionPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    user: _SlackInteractionUser
    actions: tuple[_SlackInteractionAction, ...] = ()
    response_url: str | None = None


class _ActionValue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    request_id: str
    new_max_budget: float | None = None


def verify_slack_signature(
    *,
    signing_secret: str,
    timestamp: str,
    raw_body: bytes,
    signature: str,
    max_age_seconds: int = 300,
) -> bool:
    if not timestamp.isdigit():
        return False
    if abs(time.time() - int(timestamp)) > max_age_seconds:
        return False
    base: Final = b"v0:" + timestamp.encode("utf-8") + b":" + raw_body
    expected: Final = "v0=" + hmac.new(signing_secret.encode("utf-8"), base, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def _safe_int(raw: object, default: int) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    if isinstance(raw, str) and raw.isdigit():
        return int(raw)
    return default


def _safe_float(raw: object, default: float) -> float:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw)
        except ValueError:
            return default
    return default


def _safe_str(raw: object) -> str | None:
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


class KeyBudgetApprovalService:
    """Coordinates 90% budget-approval triggers, chart generation, Slack routing, and audited updates."""

    def __init__(
        self,
        *,
        prisma_client: object,
        user_api_key_cache: UserApiKeyCache | None = None,
        chart_generator: BudgetUsageChartGenerator | None = None,
        slack_blocks: SlackBudgetApprovalBlocks | None = None,
        http_client: httpx.AsyncClient | None = None,
        is_enterprise: bool | None = None,
    ) -> None:
        self._prisma_client: Final = prisma_client
        self._user_api_key_cache: Final = user_api_key_cache
        self._chart_generator: Final = chart_generator or BudgetUsageChartGenerator()
        self._slack_blocks: Final = slack_blocks or SlackBudgetApprovalBlocks()
        self._lens_insights: Final = BudgetApprovalLensInsightsService(prisma_client=prisma_client)
        self._http_client: Final = http_client
        self._is_enterprise_override: Final = is_enterprise

    def resolve_config(
        self,
        *,
        key_metadata: Mapping[str, object] | None,
        team_metadata: Mapping[str, object] | None,
    ) -> KeyBudgetApprovalConfig:
        key_meta: Final = key_metadata or {}
        team_meta: Final = team_metadata or {}
        webhook_url: Final = (
            _safe_str(key_meta.get("budget_approval_slack_webhook_url"))
            or _safe_str(team_meta.get("budget_approval_slack_webhook_url"))
            or _safe_str(os.getenv("SLACK_WEBHOOK_URL"))
            or _safe_str(os.getenv("ALERTING_WEBHOOK_URL"))
        )
        bot_token: Final = _safe_str(os.getenv("SLACK_BOT_TOKEN"))
        approver_target: Final = (
            _safe_str(key_meta.get("budget_approval_slack_target"))
            or _safe_str(team_meta.get("budget_approval_slack_target"))
            or _safe_str(team_meta.get("team_lead_slack_id"))
            or _safe_str(os.getenv("SLACK_BUDGET_APPROVAL_TARGET"))
        )
        threshold_raw: Final = (
            key_meta.get("budget_approval_threshold_pct")
            or team_meta.get("budget_approval_threshold_pct")
            or os.getenv("BUDGET_APPROVAL_THRESHOLD_PCT")
        )
        multiplier_raw: Final = (
            key_meta.get("budget_approval_multiplier")
            or team_meta.get("budget_approval_multiplier")
            or os.getenv("BUDGET_APPROVAL_MULTIPLIER")
        )
        enabled_flag: Final = (
            key_meta.get("budget_approval_enabled")
            if "budget_approval_enabled" in key_meta
            else team_meta.get("budget_approval_enabled")
        )
        liteadmin_ready: Final = bool(
            _safe_str(os.getenv("LITELLM_ADMIN_AGENT_URL"))
            and _safe_str(os.getenv("ADMIN_AGENT_SERVICE_TOKEN"))
            and approver_target
        )
        is_enabled: Final = (
            bool(enabled_flag)
            if isinstance(enabled_flag, bool)
            else bool(liteadmin_ready or webhook_url or (bot_token and approver_target))
        )
        public_base_url: Final = (
            _safe_str(os.getenv("LITELLM_PUBLIC_BASE_URL"))
            or _safe_str(os.getenv("PROXY_BASE_URL"))
            or "http://localhost:4000"
        ).rstrip("/")
        return KeyBudgetApprovalConfig(
            enabled=is_enabled,
            threshold_pct=max(1, min(100, _safe_int(threshold_raw, 90))),
            default_multiplier=max(1.1, min(10.0, _safe_float(multiplier_raw, 2.0))),
            approver_slack_target=approver_target,
            slack_webhook_url=webhook_url,
            slack_bot_token=bot_token,
            slack_signing_secret=_safe_str(os.getenv("SLACK_SIGNING_SECRET")),
            public_base_url=public_base_url,
        )

    async def get_quota(self) -> BudgetApprovalQuota:
        is_enterprise: Final = (
            self._is_enterprise_override if self._is_enterprise_override is not None else self._is_enterprise_license()
        )
        used_all_time: Final = await self._count_all_time_requests()
        if is_enterprise:
            return BudgetApprovalQuota(
                is_enterprise=True,
                enterprise_required_for_unlimited=True,
                used_all_time=used_all_time,
                limit_all_time=None,
                remaining=None,
                upgrade_message=None,
            )
        remaining: Final = max(0, OSS_MAX_ALL_TIME_BUDGET_APPROVAL_REQUESTS - used_all_time)
        upgrade_message: Final = (
            f"LiteLLM OSS includes {OSS_MAX_ALL_TIME_BUDGET_APPROVAL_REQUESTS} free all-time budget approval requests "
            f"({remaining} remaining). Upgrade to LiteLLM Enterprise for unlimited approvals."
        )
        return BudgetApprovalQuota(
            is_enterprise=False,
            enterprise_required_for_unlimited=True,
            used_all_time=used_all_time,
            limit_all_time=OSS_MAX_ALL_TIME_BUDGET_APPROVAL_REQUESTS,
            remaining=remaining,
            upgrade_message=upgrade_message,
        )

    @staticmethod
    def _is_enterprise_license() -> bool:
        try:
            from litellm.proxy.proxy_server import premium_user

            if bool(premium_user):
                return True
        except Exception:  # noqa: BLE001  # standalone unit test without proxy_server booted
            verbose_proxy_logger.debug("proxy_server.premium_user unavailable; falling back to LITELLM_LICENSE")
        return bool(_safe_str(os.getenv("LITELLM_LICENSE")))

    async def _count_all_time_requests(self) -> int:
        table: Final = self._request_table()
        count_fn: Final = getattr(table, "count", None)
        if callable(count_fn):
            return int(await count_fn(where={}))
        rows: Final = await table.find_many(take=OSS_MAX_ALL_TIME_BUDGET_APPROVAL_REQUESTS + 1)
        return len(rows)

    async def maybe_trigger_for_key(self, valid_token: UserAPIKeyAuth) -> KeyBudgetApprovalRequest | None:
        if valid_token.max_budget is None or valid_token.max_budget <= 0 or valid_token.spend is None:
            return None
        config: Final = self.resolve_config(
            key_metadata=valid_token.metadata if isinstance(valid_token.metadata, Mapping) else None,
            team_metadata=valid_token.team_metadata if isinstance(valid_token.team_metadata, Mapping) else None,
        )
        if not config.enabled:
            return None
        threshold_spend: Final = valid_token.max_budget * (config.threshold_pct / 100.0)
        if valid_token.spend < threshold_spend:
            return None
        if await self._has_open_request(token=valid_token.token, current_max_budget=valid_token.max_budget):
            return None
        quota: Final = await self.get_quota()
        if not quota.is_enterprise and quota.remaining == 0:
            verbose_proxy_logger.warning(
                "OSS budget approval quota reached (%s/%s all-time requests). Upgrade to Enterprise for unlimited.",
                quota.used_all_time,
                quota.limit_all_time,
            )
            return None

        usage_data: Final = await self._load_usage_chart_data(
            valid_token=valid_token,
            threshold_pct=config.threshold_pct,
        )
        chart_b64: Final = self._chart_generator.render_base64(usage_data)
        request_id: Final = str(uuid4())
        requested_max_budget: Final = round(valid_token.max_budget * config.default_multiplier, 6)

        row: Final = await self._request_table().create(
            data={
                "request_id": request_id,
                "token": valid_token.token,
                "key_alias": valid_token.key_alias,
                "team_id": valid_token.team_id,
                "team_alias": valid_token.team_alias,
                "user_id": valid_token.user_id,
                "current_spend": float(valid_token.spend),
                "current_max_budget": float(valid_token.max_budget),
                "requested_max_budget": requested_max_budget,
                "threshold_pct": config.threshold_pct,
                "status": "pending_review",
                "approver_slack_target": config.approver_slack_target,
                "chart_png_base64": chart_b64,
                "requested_by": f"system:threshold_{config.threshold_pct}pct",
                "requested_at": datetime.now(timezone.utc),
            }
        )
        created_raw: Final = _REQUEST_ADAPTER.validate_python(row)
        insights: Final = await self._lens_insights.get_insights_for_key(
            token=created_raw.token,
            current_spend=created_raw.current_spend,
            current_max_budget=created_raw.current_max_budget,
            public_base_url=config.public_base_url,
        )
        created: Final = created_raw.model_copy(update={"lens_insights": insights})
        chart_url: Final = f"{config.public_base_url}/budget_approval/requests/{created.request_id}/chart.png"
        slack_meta: Final = await self._deliver_slack_approval_card(
            request=created,
            config=config,
            chart_url=chart_url,
            chart_png_base64=chart_b64,
        )
        if slack_meta is not None:
            updated_row: Final = await self._request_table().update(
                where={"request_id": created.request_id},
                data={"slack_channel": slack_meta[0], "slack_message_ts": slack_meta[1]},
            )
            return _REQUEST_ADAPTER.validate_python(updated_row).model_copy(update={"lens_insights": insights})
        return created

    async def _attach_lens_insights(self, req: KeyBudgetApprovalRequest) -> KeyBudgetApprovalRequest:
        public_base_url: Final = (
            _safe_str(os.getenv("LITELLM_PUBLIC_BASE_URL"))
            or _safe_str(os.getenv("PROXY_BASE_URL"))
            or "http://localhost:4000"
        ).rstrip("/")
        insights: Final = await self._lens_insights.get_insights_for_key(
            token=req.token,
            current_spend=req.current_spend,
            current_max_budget=req.current_max_budget,
            public_base_url=public_base_url,
        )
        return req.model_copy(update={"lens_insights": insights})

    async def list_requests(
        self,
        *,
        status: str | None = None,
        team_id: str | None = None,
        token: str | None = None,
        limit: int = 50,
    ) -> tuple[KeyBudgetApprovalRequest, ...]:
        where: Final = {
            **({"status": status} if status else {}),
            **({"team_id": team_id} if team_id else {}),
            **({"token": token} if token else {}),
        }
        rows: Final = await self._request_table().find_many(
            where=where,
            order={"requested_at": "desc"},
            take=limit,
        )
        parsed: Final = _REQUESTS_ADAPTER.validate_python(rows)
        return tuple([await self._attach_lens_insights(item) for item in parsed])

    async def get_request(self, request_id: str) -> KeyBudgetApprovalRequest | None:
        row: Final = await self._request_table().find_unique(where={"request_id": request_id})
        if row is None:
            return None
        return await self._attach_lens_insights(_REQUEST_ADAPTER.validate_python(row))

    async def get_chart_png(self, request_id: str) -> bytes | None:
        row: Final = await self._request_table().find_unique(where={"request_id": request_id})
        if row is None:
            return None
        chart_b64: Final = getattr(row, "chart_png_base64", None)
        if not isinstance(chart_b64, str) or not chart_b64:
            return None
        return base64.b64decode(chart_b64)

    async def approve_request(
        self,
        *,
        request_id: str,
        reviewed_by: str,
        new_max_budget: float | None = None,
        source: ApprovalSource = "api",
        review_notes: str | None = None,
    ) -> tuple[KeyBudgetApprovalRequest, str]:
        existing: Final = await self.get_request(request_id)
        if existing is None:
            raise LookupError(f"Budget approval request {request_id} not found")
        approved_budget: Final = new_max_budget if new_max_budget is not None else existing.requested_max_budget
        if approved_budget <= 0:
            raise ValueError("approved_max_budget must be positive")

        now: Final = datetime.now(timezone.utc)
        claimed: Final = await self._request_table().update_many(
            where={"request_id": request_id, "status": "pending_review"},
            data={
                "status": "approved",
                "approved_max_budget": approved_budget,
                "reviewed_by": reviewed_by,
                "reviewed_by_source": source,
                "reviewed_at": now,
                "review_notes": review_notes,
            },
        )
        if claimed != 1:
            raise RuntimeError(f"Budget approval request {request_id} is no longer pending")

        before_token: Final = await self._update_token_budget(token=existing.token, new_max_budget=approved_budget)
        audit_id: Final = await self._record_audit_log(
            token=existing.token,
            key_alias=existing.key_alias,
            request_id=request_id,
            reviewed_by=reviewed_by,
            source=source,
            old_max_budget=before_token.max_budget if before_token else existing.current_max_budget,
            new_max_budget=approved_budget,
        )
        updated: Final = await self.get_request(request_id)
        if updated is None:
            raise LookupError(f"Budget approval request {request_id} disappeared after update")
        return updated, audit_id

    async def reject_request(
        self,
        *,
        request_id: str,
        reviewed_by: str,
        source: ApprovalSource = "api",
        review_notes: str | None = None,
    ) -> KeyBudgetApprovalRequest:
        existing: Final = await self.get_request(request_id)
        if existing is None:
            raise LookupError(f"Budget approval request {request_id} not found")
        now: Final = datetime.now(timezone.utc)
        claimed: Final = await self._request_table().update_many(
            where={"request_id": request_id, "status": "pending_review"},
            data={
                "status": "rejected",
                "reviewed_by": reviewed_by,
                "reviewed_by_source": source,
                "reviewed_at": now,
                "review_notes": review_notes,
            },
        )
        if claimed != 1:
            raise RuntimeError(f"Budget approval request {request_id} is no longer pending")
        updated: Final = await self.get_request(request_id)
        if updated is None:
            raise LookupError(f"Budget approval request {request_id} disappeared after update")
        return updated

    async def handle_slack_interaction(self, payload: SlackInteractionPayload) -> Mapping[str, object]:
        if not payload.actions:
            raise ValueError("Slack interaction payload contained no actions")
        action: Final = payload.actions[0]
        action_value: Final = _ActionValue.model_validate_json(action.value)
        reviewer_name: Final = payload.user.name or payload.user.username or payload.user.id
        reviewed_by: Final = f"{reviewer_name} (slack:{payload.user.id})"
        public_base_url: Final = (
            _safe_str(os.getenv("LITELLM_PUBLIC_BASE_URL"))
            or _safe_str(os.getenv("PROXY_BASE_URL"))
            or "http://localhost:4000"
        ).rstrip("/")
        chart_url: Final = f"{public_base_url}/budget_approval/requests/{action_value.request_id}/chart.png"

        if action.action_id == self._slack_blocks.REJECT_ACTION_ID:
            rejected: Final = await self.reject_request(
                request_id=action_value.request_id,
                reviewed_by=reviewed_by,
                source="slack",
            )
            response_body: Final = self._slack_blocks.build_resolved_payload(rejected, chart_url=chart_url)
        else:
            approved, audit_id = await self.approve_request(
                request_id=action_value.request_id,
                reviewed_by=reviewed_by,
                new_max_budget=action_value.new_max_budget,
                source="slack",
            )
            response_body = self._slack_blocks.build_resolved_payload(
                approved,
                chart_url=chart_url,
                audit_log_id=audit_id,
            )

        if payload.response_url:
            await self._post_json(url=payload.response_url, payload=response_body)
        return response_body

    async def list_budget_audit_logs(
        self, *, token: str | None = None, limit: int = 25
    ) -> tuple[BudgetApprovalAuditRecord, ...]:
        where: Final = {
            "table_name": LitellmTableNames.KEY_TABLE_NAME.value,
            **({"object_id": token} if token else {}),
        }
        rows: Final = await self._db().litellm_auditlog.find_many(
            where=where,
            order={"updated_at": "desc"},
            take=limit,
        )
        return _AUDIT_ADAPTER.validate_python(rows)

    def _db(self) -> object:
        return self._prisma_client.db  # pyright: ignore[reportAttributeAccessIssue]  # PrismaClient exposes .db

    def _request_table(self) -> object:
        return self._db().litellm_keybudgetincreaserequest  # pyright: ignore[reportAttributeAccessIssue]  # Prisma model table

    async def _has_open_request(self, *, token: str, current_max_budget: float) -> bool:
        count: Final[int] = await self._request_table().count(
            where={
                "token": token,
                "status": "pending_review",
                "current_max_budget": float(current_max_budget),
            }
        )
        return count > 0

    async def _fetch_daily_spend_rows(self, *, token: str, start_date: str) -> Sequence[object]:
        try:
            return await self._db().litellm_dailyuserspend.find_many(
                where={"api_key": token, "date": {"gte": start_date}},
                order={"date": "asc"},
            )
        except Exception as exc:  # noqa: BLE001  # fallback to current spend if daily rollup table is unavailable
            verbose_proxy_logger.warning("Failed to query LiteLLM_DailyUserSpend for chart: %s", exc)
            return ()

    async def _load_usage_chart_data(
        self,
        *,
        valid_token: UserAPIKeyAuth,
        threshold_pct: int,
    ) -> UsageChartData:
        start_date: Final = (datetime.now(timezone.utc) - timedelta(days=6)).strftime("%Y-%m-%d")
        rows: Final = await self._fetch_daily_spend_rows(token=valid_token.token, start_date=start_date)

        parsed_rows: Final = tuple(_DailySpendRow.model_validate(r) for r in rows)
        daily_totals: Final[dict[str, tuple[float, int]]] = {}  # mutable-ok: aggregating rows by date
        model_totals: Final[dict[str, float]] = {}  # mutable-ok: aggregating rows by model
        for row in parsed_rows:
            prev_spend, prev_reqs = daily_totals.get(row.date, (0.0, 0))
            daily_totals[row.date] = (prev_spend + row.spend, prev_reqs + row.api_requests)
            model_name: Final = row.model_group or row.model or "unknown"
            model_totals[model_name] = model_totals.get(model_name, 0.0) + row.spend

        daily_points: Final = tuple(
            DailySpendPoint(date=d, spend=vals[0], requests=vals[1]) for d, vals in sorted(daily_totals.items())
        )
        model_slices: Final = tuple(
            ModelSpendSlice(model=m, spend=s)
            for m, s in sorted(model_totals.items(), key=lambda item: item[1], reverse=True)
            if s > 0
        )
        return UsageChartData(
            key_label=valid_token.key_alias or f"{valid_token.token[:10]}...",
            team_label=valid_token.team_alias or valid_token.team_id or "Default Team",
            current_spend=float(valid_token.spend or 0.0),
            current_max_budget=float(valid_token.max_budget or 0.0),
            threshold_pct=threshold_pct,
            daily_points=daily_points,
            model_slices=model_slices,
        )

    async def _update_token_budget(self, *, token: str, new_max_budget: float) -> _TokenRow | None:
        existing_row: Final = await self._db().litellm_verificationtoken.find_unique(where={"token": token})
        before: Final = _TokenRow.model_validate(existing_row) if existing_row is not None else None
        await self._db().litellm_verificationtoken.update(
            where={"token": token},
            data={"max_budget": float(new_max_budget)},
        )
        if self._user_api_key_cache is not None:
            await self._user_api_key_cache.async_delete_cache(token)
        return before

    async def _record_audit_log(
        self,
        *,
        token: str,
        key_alias: str | None,
        request_id: str,
        reviewed_by: str,
        source: ApprovalSource,
        old_max_budget: float | None,
        new_max_budget: float,
    ) -> str:
        from prisma import Json  # noqa: PLC0415  # local import: prisma may be ungenerated at module load in some tools

        audit_id: Final = str(uuid4())
        before_payload: Final[Mapping[str, object]] = {"max_budget": old_max_budget, "key_alias": key_alias}
        updated_payload: Final[Mapping[str, object]] = {
            "max_budget": new_max_budget,
            "key_alias": key_alias,
            "budget_approval_request_id": request_id,
            "approved_via": source,
        }
        await self._db().litellm_auditlog.create(
            data={
                "id": audit_id,
                "updated_at": datetime.now(timezone.utc),
                "changed_by": reviewed_by,
                "changed_by_api_key": f"budget_approval:{source}",
                "action": "update",
                "table_name": LitellmTableNames.KEY_TABLE_NAME.value,
                "object_id": token,
                "before_value": Json(before_payload),
                "updated_values": Json(updated_payload),
            }
        )
        return audit_id

    async def _deliver_slack_approval_card(
        self,
        *,
        request: KeyBudgetApprovalRequest,
        config: KeyBudgetApprovalConfig,
        chart_url: str,
        chart_png_base64: str | None = None,
    ) -> tuple[str | None, str | None] | None:
        payload: Final = self._slack_blocks.build_pending_payload(request, chart_url=chart_url)
        liteadmin_url: Final = _safe_str(os.getenv("LITELLM_ADMIN_AGENT_URL"))
        liteadmin_token: Final = _safe_str(os.getenv("ADMIN_AGENT_SERVICE_TOKEN"))
        if liteadmin_url and liteadmin_token and config.approver_slack_target:
            liteadmin_result: Final = await self._post_json(
                url=f"{liteadmin_url.rstrip('/')}/internal/liteadmin/budget-approvals",
                payload={
                    "channel": config.approver_slack_target,
                    "request_id": request.request_id,
                    "chart_png_base64": chart_png_base64,
                    "payload": payload,
                },
                headers={"X-LiteLLM-Admin-Agent-Token": liteadmin_token},
            )
            if isinstance(liteadmin_result, dict):
                return (_safe_str(liteadmin_result.get("channel")), _safe_str(liteadmin_result.get("ts")))
        if config.slack_bot_token and config.approver_slack_target:
            bot_payload: Final = {**payload, "channel": config.approver_slack_target}
            bot_result: Final = await self._post_json(
                url="https://slack.com/api/chat.postMessage",
                payload=bot_payload,
                headers={"Authorization": f"Bearer {config.slack_bot_token}"},
            )
            if isinstance(bot_result, dict):
                return (_safe_str(bot_result.get("channel")), _safe_str(bot_result.get("ts")))
            return None
        if config.slack_webhook_url:
            webhook_result: Final = await self._post_json(url=config.slack_webhook_url, payload=payload)
            if isinstance(webhook_result, dict):
                return (_safe_str(webhook_result.get("channel")), _safe_str(webhook_result.get("ts")))
            return (config.approver_slack_target, None)
        return None

    async def _send_http_post(
        self,
        *,
        url: str,
        payload: Mapping[str, object],
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        if self._http_client is not None:
            return await self._http_client.post(url, json=dict(payload), headers=headers)
        async with httpx.AsyncClient(timeout=10.0) as client:
            return await client.post(url, json=dict(payload), headers=headers)

    async def _post_json(
        self,
        *,
        url: str,
        payload: Mapping[str, object],
        headers: Mapping[str, str] | None = None,
    ) -> object:
        try:
            response: Final = await self._send_http_post(url=url, payload=payload, headers=headers)
            response.raise_for_status()
        except Exception as exc:  # noqa: BLE001  # Slack delivery failure must not break proxy request path
            verbose_proxy_logger.warning("Budget approval Slack delivery failed: %s", exc)
            return None
        else:
            if response.headers.get("content-type", "").startswith("application/json"):
                return response.json()
            return None
