from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Sequence
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

LensVerdict = Literal["healthy_growth", "optimize_available", "anomaly_detected"]


class LensInsightFinding(BaseModel):
    model_config = ConfigDict(frozen=True)

    severity: Literal["info", "warning", "alert"]
    title: str
    detail: str


class BudgetApprovalLensInsights(BaseModel):
    model_config = ConfigDict(frozen=True)

    verdict: LensVerdict
    verdict_label: str
    recommendation: str
    top_model: str | None = None
    top_model_share_pct: float = 0.0
    total_requests: int = 0
    error_rate_pct: float = 0.0
    cache_hit_rate_pct: float = 0.0
    avg_tokens_per_request: int = 0
    daily_burn_rate_usd: float = 0.0
    findings: tuple[LensInsightFinding, ...] = ()
    lens_url: str = "/lens"
    source: Literal["lens_remote", "gateway_telemetry"] = "gateway_telemetry"


def _to_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def _to_int(value: object) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    return 0


class BudgetApprovalLensInsightsService:
    """Computes Lens trace & spend insights to guide budget increase approvals."""

    def __init__(self, *, prisma_client: object) -> None:
        self._prisma_client: Final = prisma_client

    def _db(self) -> object:
        db: Final = getattr(self._prisma_client, "db", None)
        if db is None:
            raise RuntimeError("Prisma client is not connected.")
        return db

    async def get_insights_for_key(
        self,
        *,
        token: str,
        current_spend: float,
        current_max_budget: float,
        public_base_url: str = "http://localhost:4000",
    ) -> BudgetApprovalLensInsights:
        daily_rows: Final = await self._fetch_daily_rows(token)
        return self.summarize_from_rows(
            daily_rows=daily_rows,
            current_spend=current_spend,
            current_max_budget=current_max_budget,
            public_base_url=public_base_url,
        )

    async def _fetch_daily_rows(self, token: str) -> tuple[object, ...]:
        db: Final = self._db()
        table: Final = getattr(db, "litellm_dailyuserspend", None)
        if table is None:
            return ()
        try:
            rows: Final = await table.find_many(
                where={"api_key": token},
                order={"date": "asc"},
                take=30,
            )
            return tuple(rows)
        except Exception:  # noqa: BLE001  # telemetry query failure should not block budget approval
            return ()

    def summarize_from_rows(
        self,
        *,
        daily_rows: Sequence[object],
        current_spend: float,
        current_max_budget: float,
        public_base_url: str = "http://localhost:4000",
    ) -> BudgetApprovalLensInsights:
        model_totals: Final[dict[str, float]] = defaultdict(float)  # mutable-ok: local aggregation
        day_totals: Final[dict[str, float]] = defaultdict(float)  # mutable-ok: local aggregation
        total_requests = 0
        failed_requests = 0
        prompt_tokens = 0
        completion_tokens = 0
        cache_read_tokens = 0

        for row in daily_rows:
            model: Final = str(getattr(row, "model", None) or getattr(row, "model_group", None) or "unknown")
            day: Final = str(getattr(row, "date", ""))
            spend: Final = _to_float(getattr(row, "spend", 0.0))
            model_totals[model] += spend
            if day:
                day_totals[day] += spend
            total_requests += _to_int(getattr(row, "api_requests", 0))
            failed_requests += _to_int(getattr(row, "failed_requests", 0))
            prompt_tokens += _to_int(getattr(row, "prompt_tokens", 0))
            completion_tokens += _to_int(getattr(row, "completion_tokens", 0))
            cache_read_tokens += _to_int(getattr(row, "cache_read_input_tokens", 0))

        total_model_spend: Final = sum(model_totals.values())
        top_model: Final = max(model_totals.items(), key=lambda item: item[1])[0] if model_totals else None
        top_model_share_pct: Final = (
            round((model_totals[top_model] / total_model_spend) * 100.0, 1)
            if top_model is not None and total_model_spend > 0
            else 0.0
        )
        error_rate_pct: Final = round((failed_requests / total_requests) * 100.0, 1) if total_requests > 0 else 0.0
        cache_hit_rate_pct: Final = (
            round((cache_read_tokens / prompt_tokens) * 100.0, 1) if prompt_tokens > 0 else 0.0
        )
        avg_tokens: Final = int(round((prompt_tokens + completion_tokens) / total_requests)) if total_requests > 0 else 0
        active_days: Final = max(1, len(day_totals))
        daily_burn: Final = round((total_model_spend or current_spend) / active_days, 6)

        findings_list: Final[list[LensInsightFinding]] = []  # mutable-ok: built locally then frozen to tuple

        if top_model is not None:
            findings_list.append(
                LensInsightFinding(
                    severity="info",
                    title="Top Cost Driver",
                    detail=f"{top_model} accounts for {top_model_share_pct:.0f}% of spend across {total_requests or 1} requests",
                )
            )

        if error_rate_pct >= 10.0:
            findings_list.append(
                LensInsightFinding(
                    severity="alert",
                    title="High Error / Retry Rate",
                    detail=f"{error_rate_pct:.1f}% of requests failed — inspect Lens traces for retry loops before a 2x bump",
                )
            )
        elif cache_hit_rate_pct < 15.0 and prompt_tokens >= 200:
            findings_list.append(
                LensInsightFinding(
                    severity="warning",
                    title="Prompt Caching Opportunity",
                    detail=f"Cache hit rate is {cache_hit_rate_pct:.0f}% (avg {avg_tokens} tok/req) — caching repeated prompts can cut spend ~25-35%",
                )
            )

        if daily_burn > 0 and current_max_budget > 0:
            ratio: Final = current_spend / current_max_budget
            findings_list.append(
                LensInsightFinding(
                    severity="info" if ratio < 1.0 else "warning",
                    title="Burn Velocity",
                    detail=f"${daily_burn:.5f}/day avg burn across {active_days}d · key at {ratio * 100:.1f}% of cap",
                )
            )

        verdict: LensVerdict
        verdict_label: str
        recommendation: str
        if error_rate_pct >= 10.0:
            verdict = "anomaly_detected"
            verdict_label = "Anomaly Detected"
            recommendation = "Review error/retry traces in Lens before approving 2x; prefer +50% or Deny"
        elif cache_hit_rate_pct < 15.0 and prompt_tokens >= 200:
            verdict = "optimize_available"
            verdict_label = "Optimization Available"
            recommendation = "Approve +50% now and enable prompt caching to reduce burn"
        else:
            verdict = "healthy_growth"
            verdict_label = "Healthy Growth"
            recommendation = "Steady traffic with low error rate — safe to approve +50% or 2x"

        lens_enabled: Final = bool(os.getenv("LITELLM_LENS_URL"))
        base: Final = public_base_url.rstrip("/")
        lens_url: Final = f"{base}/ui/lens" if base else "/lens"

        return BudgetApprovalLensInsights(
            verdict=verdict,
            verdict_label=verdict_label,
            recommendation=recommendation,
            top_model=top_model,
            top_model_share_pct=top_model_share_pct,
            total_requests=total_requests,
            error_rate_pct=error_rate_pct,
            cache_hit_rate_pct=cache_hit_rate_pct,
            avg_tokens_per_request=avg_tokens,
            daily_burn_rate_usd=daily_burn,
            findings=tuple(findings_list),
            lens_url=lens_url,
            source="lens_remote" if lens_enabled else "gateway_telemetry",
        )


def format_lens_slack_line(insights: BudgetApprovalLensInsights) -> str:
    driver: Final = (
        f"{insights.top_model} ({insights.top_model_share_pct:.0f}%)"
        if insights.top_model
        else "active traffic"
    )
    return (
        f"*Lens Insight ({insights.verdict_label}):* {insights.recommendation}\n"
        f"Driver: `{driver}` · Errors: `{insights.error_rate_pct:.1f}%` · Cache: `{insights.cache_hit_rate_pct:.0f}%`"
    )
