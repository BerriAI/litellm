from collections.abc import Mapping
from typing import Final, Literal, TypeAlias
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict

from litellm._logging import verbose_proxy_logger
from litellm.integrations.lens.remote import LensConnection

LensRecommendationAction: TypeAlias = Literal["approve", "assign_autorouter"]
LensEntityType: TypeAlias = Literal["user", "team", "organization", "key", "company"]


class LensWorkMixEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    label: str
    pct: int = 0
    spend_usd: float = 0.0


class LensModelMixEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    model: str
    pct: int = 0
    spend_usd: float = 0.0


class LensWasteDriver(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    label: str
    amount_usd: float = 0.0
    traces: int = 0


class LensSpikeSession(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    trace_id: str
    trace_ref: str = ""
    title: str = ""
    work: str = ""
    model: str = ""
    cost_usd: float = 0.0
    calls: int = 0


class BudgetApprovalLensInsights(BaseModel):
    """Read-only SpendInsights payload consumed from Lens `GET /lens/insights/keys/{key_id}`."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    entity_type: LensEntityType = "key"
    entity_id: str | None = None
    scope: str = ""
    total_spend_usd: float = 0.0
    sessions: int = 0
    ai_utilization_score: int = 0
    avoidable_waste_usd: float = 0.0
    avoidable_waste_pct: int = 0
    cache_hit_pct: int = 0
    avg_difficulty: float | None = None
    work_mix: tuple[LensWorkMixEntry, ...] = ()
    model_mix: tuple[LensModelMixEntry, ...] = ()
    waste_drivers: tuple[LensWasteDriver, ...] = ()
    spike_session: LensSpikeSession | None = None
    recommendation: LensRecommendationAction = "approve"
    recommendation_reason: str = ""


class BudgetApprovalLensInsightsClient:
    """Thin remote-only HTTP consumer for Lens `GET /lens/insights/{entity}/{id}`."""

    def __init__(
        self,
        *,
        connection: LensConnection | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._connection: Final = connection
        self._http_client: Final = http_client

    def _resolve_connection(self) -> LensConnection | None:
        if self._connection is not None:
            return self._connection
        try:
            return LensConnection.from_env()
        except ValueError:
            return None

    async def fetch_key_insights(
        self,
        *,
        key_id: str,
        extra_headers: Mapping[str, str] | None = None,
    ) -> BudgetApprovalLensInsights | None:
        connection: Final = self._resolve_connection()
        if connection is None or not key_id.strip():
            return None
        url: Final = connection.endpoint(f"/lens/insights/keys/{quote(key_id.strip(), safe='')}")
        headers: Final[dict[str, str]] = dict(connection.headers)  # mutable-ok: merge optional headers
        if extra_headers:
            headers.update(extra_headers)
        client: Final = self._http_client or connection.control_client()
        try:
            resp: Final = await client.get(url, headers=headers)
            if resp.status_code != 200:
                verbose_proxy_logger.debug(
                    "budget_approval: Lens insights endpoint returned %s for key %s",
                    resp.status_code,
                    key_id[:8],
                )
                return None
            return BudgetApprovalLensInsights.model_validate(resp.json())
        except (httpx.HTTPError, ValueError) as exc:
            verbose_proxy_logger.debug("budget_approval: failed to fetch Lens insights: %s", exc)
            return None


def format_lens_slack_line(insights: BudgetApprovalLensInsights) -> str:
    """Compact Slack mrkdwn summary of Lens SpendInsights for a budget approval card."""
    suggestion_label: Final = (
        "Approve increase" if insights.recommendation == "approve" else "Assign Autorouter before raising cap"
    )
    top_model: Final = f"{insights.model_mix[0].model} ({insights.model_mix[0].pct}%)" if insights.model_mix else "n/a"
    difficulty_part: Final = (
        f" · Avg Difficulty: `{insights.avg_difficulty:.1f}/10`" if insights.avg_difficulty is not None else ""
    )
    return (
        f"*Lens AI Utilization: {insights.ai_utilization_score}/100* · *Suggestion:* {suggestion_label}\n"
        f"{insights.recommendation_reason}\n"
        f"Sessions: `{insights.sessions:,}` · Avoidable Waste: `{insights.avoidable_waste_pct}% (${insights.avoidable_waste_usd:,.2f})` · "
        f"Cache: `{insights.cache_hit_pct}%` · Top Model: `{top_model}`{difficulty_part}"
    )
