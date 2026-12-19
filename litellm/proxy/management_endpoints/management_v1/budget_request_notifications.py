import base64
import json
import os
import struct
import zlib
from collections.abc import Mapping, Sequence
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue

from litellm._logging import verbose_proxy_logger
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # legacy client factory has untyped options
)

DEFAULT_BUDGET_APPROVAL_THRESHOLD_PCT: Final = 90
DEFAULT_BUDGET_APPROVAL_MULTIPLIER: Final = 2.0


class DailySpendPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    date: str
    spend: float = 0.0
    requests: int = 0


class ModelSpendSlice(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    spend: float = 0.0


class UsageChartData(BaseModel):
    model_config = ConfigDict(frozen=True)

    entity_label: str
    current_spend: float
    current_max_budget: float
    threshold_pct: int = DEFAULT_BUDGET_APPROVAL_THRESHOLD_PCT
    daily_points: tuple[DailySpendPoint, ...] = ()
    model_slices: tuple[ModelSpendSlice, ...] = ()


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc: Final = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _render_png_row(
    *,
    y: int,
    width: int,
    bar_left: int,
    bar_right: int,
    bar_end: int,
    threshold_x: int,
    bar_color: bytes,
) -> bytes:
    in_bar_y: Final = 64 <= y <= 116
    in_marker_y: Final = 52 <= y <= 128
    marker: Final = b"\xf5\x9e\x0b"
    track: Final = b"\xe2\xe8\xf0"
    bg: Final = b"\xff\xff\xff"
    return b"\x00" + b"".join(
        marker
        if in_marker_y and abs(x - threshold_x) <= 1
        else bar_color
        if in_bar_y and bar_left <= x < bar_end
        else track
        if in_bar_y and bar_left <= x < bar_right
        else bg
        for x in range(width)
    )


def render_usage_chart_png(data: UsageChartData) -> bytes:
    """Render a compact zero-dependency PNG spend-vs-cap chart on the fly (never stored in Postgres)."""
    width: Final = 560
    height: Final = 180
    bar_left: Final = 40
    bar_right: Final = width - 40
    bar_span: Final = bar_right - bar_left
    ratio: Final = min(1.0, data.current_spend / data.current_max_budget) if data.current_max_budget > 0 else 0.0
    bar_end: Final = bar_left + int(bar_span * ratio)
    threshold_x: Final = bar_left + int(bar_span * min(1.0, data.threshold_pct / 100.0))
    bar_color: Final = b"\xdc\x26\x26" if ratio >= (data.threshold_pct / 100.0) else b"\x25\x63\xeb"
    raw: Final = b"".join(
        _render_png_row(
            y=y,
            width=width,
            bar_left=bar_left,
            bar_right=bar_right,
            bar_end=bar_end,
            threshold_x=threshold_x,
            bar_color=bar_color,
        )
        for y in range(height)
    )
    ihdr: Final = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat: Final = zlib.compress(raw, level=6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def _format_usd(amount: float) -> str:
    if amount == 0:
        return "$0.00"
    if amount < 0.01:
        return f"${amount:.5f}"
    return f"${amount:,.2f}"


def _utilization_bar(spend: float, cap: float, width: int = 12) -> str:
    ratio: Final = min(1.0, spend / cap) if cap > 0 else 0.0
    filled: Final = round(ratio * width)
    pct: Final = (spend / cap * 100.0) if cap > 0 else 0.0
    return f"`{'█' * filled}{'░' * (width - filled)}` *{pct:.1f}%*"


def _format_lens_insights_section(insights: JsonValue) -> str | None:
    if not isinstance(insights, Mapping):
        return None
    score: Final = insights.get("ai_utilization_score")
    recommendation: Final = insights.get("recommendation")
    reason: Final = insights.get("recommendation_reason")
    sessions: Final = insights.get("sessions")
    waste_pct: Final = insights.get("avoidable_waste_pct")
    waste_usd: Final = insights.get("avoidable_waste_usd")
    cache_pct: Final = insights.get("cache_hit_pct")
    model_mix: Final = insights.get("model_mix")
    top_model: Final = (
        f"{model_mix[0].get('model', 'n/a')} ({model_mix[0].get('pct', 0)}%)"
        if isinstance(model_mix, Sequence) and model_mix and isinstance(model_mix[0], Mapping)
        else "n/a"
    )
    suggestion: Final = "Approve increase" if recommendation == "approve" else "Assign Autorouter before raising cap"
    score_str: Final = f"{score}/100" if isinstance(score, (int, float)) else "n/a"
    reason_line: Final = f"\n{reason}" if isinstance(reason, str) and reason.strip() else ""
    waste_usd_str: Final = f"${float(waste_usd):,.2f}" if isinstance(waste_usd, (int, float)) else "$0.00"
    return (
        f"*Lens AI Utilization: {score_str}* · *Suggestion:* {suggestion}{reason_line}\n"
        f"Sessions: `{sessions}` · Avoidable Waste: `{waste_pct}% ({waste_usd_str})` · "
        f"Cache: `{cache_pct}%` · Top Model: `{top_model}`"
    )


def build_liteadmin_card_payload(
    *,
    request_id: str,
    entity_type: str,
    entity_label: str,
    submitted_by: str,
    justification: str,
    current_spend: float,
    current_max_budget: float,
    requested_max_budget: float,
    lens_insights: JsonValue = None,
) -> Mapping[str, object]:
    """Build a lean Slack Block Kit approval card for LiteAdmin delivery."""
    bump_50: Final = round(current_max_budget * 1.5, 6) if current_max_budget > 0 else requested_max_budget
    bump_2x: Final = round(current_max_budget * 2.0, 6) if current_max_budget > 0 else requested_max_budget
    summary: Final = (
        f"*Budget Approval* · {entity_type}: `{entity_label}`\n"
        f"*Requested by:* `{submitted_by}` · *Spend:* {_format_usd(current_spend)} / "
        f"{_format_usd(current_max_budget)}  {_utilization_bar(current_spend, current_max_budget)}\n"
        f"*Justification:* {justification}"
    )
    lens_text: Final = _format_lens_insights_section(lens_insights)
    lens_blocks: Final[tuple[Mapping[str, object], ...]] = (
        ({"type": "section", "text": {"type": "mrkdwn", "text": lens_text}},) if lens_text is not None else ()
    )
    return {
        "text": f"Budget approval · {entity_label}: {_format_usd(current_spend)} / {_format_usd(current_max_budget)}",
        "blocks": [
            {"type": "section", "text": {"type": "mrkdwn", "text": summary}},
            *lens_blocks,
            {
                "type": "actions",
                "block_id": f"budget_approval_actions_{request_id}",
                "elements": [
                    {
                        "type": "button",
                        "style": "primary",
                        "text": {"type": "plain_text", "text": f"+50% ({_format_usd(bump_50)})"},
                        "action_id": "budget_approval_approve_50pct",
                        "value": json.dumps({"request_id": request_id, "new_max_budget": bump_50}),
                    },
                    {
                        "type": "button",
                        "style": "primary",
                        "text": {"type": "plain_text", "text": f"2x ({_format_usd(bump_2x)})"},
                        "action_id": "budget_approval_approve_2x",
                        "value": json.dumps({"request_id": request_id, "new_max_budget": bump_2x}),
                    },
                    {
                        "type": "button",
                        "style": "danger",
                        "text": {"type": "plain_text", "text": "Deny"},
                        "action_id": "budget_approval_reject",
                        "value": json.dumps({"request_id": request_id}),
                    },
                ],
            },
            {
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": f"LiteLLM Admin · `{request_id[:8]}`"}],
            },
        ],
    }


def _safe_env(name: str) -> str | None:
    val: Final = os.getenv(name)
    return val.strip() if isinstance(val, str) and val.strip() else None


async def notify_liteadmin(
    *,
    channel: str | None,
    request_id: str,
    payload: Mapping[str, object],
    chart_png: bytes | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> bool:
    """Forward a budget approval card to the existing LiteAdmin Slackbot if configured."""
    base_url: Final = _safe_env("LITELLM_ADMIN_AGENT_URL")
    service_token: Final = _safe_env("ADMIN_AGENT_SERVICE_TOKEN")
    if not base_url or not service_token or not channel:
        return False
    body: Final[Mapping[str, object]] = {
        "channel": channel,
        "request_id": request_id,
        "payload": payload,
        **({"chart_png_base64": base64.b64encode(chart_png).decode("ascii")} if chart_png else {}),
    }
    url: Final = f"{base_url.rstrip('/')}/internal/liteadmin/budget-approvals"
    headers: Final = {"X-LiteLLM-Admin-Agent-Token": service_token}
    client: Final = http_client or get_async_httpx_client("liteadmin-budget-approvals").client
    try:
        resp: Final = await client.post(url, json=dict(body), headers=headers, timeout=5.0)
    except httpx.HTTPError as exc:
        verbose_proxy_logger.debug("budget_increase_requests: LiteAdmin notification failed: %s", exc)
        return False
    return 200 <= resp.status_code < 300
