import json
from collections.abc import Mapping
from typing import Final

from litellm.proxy.budget_approval.lens_insights import format_lens_slack_line
from litellm.proxy.budget_approval.models import KeyBudgetApprovalRequest


def _format_usd(amount: float) -> str:
    if amount >= 1.0:
        return f"${amount:,.2f}"
    if amount >= 0.01:
        return f"${amount:.4f}"
    return f"${amount:.6f}"


def _utilization_bar(current_spend: float, max_budget: float, width: int = 12) -> str:
    pct: Final = (current_spend / max_budget) * 100.0 if max_budget > 0 else 0.0
    filled: Final = min(width, round((min(pct, 100.0) / 100.0) * width))
    return f"`{'█' * filled}{'░' * (width - filled)}` *{pct:.1f}%*"


def _action_value(request_id: str, new_max_budget: float | None) -> str:
    return json.dumps({"request_id": request_id, "new_max_budget": new_max_budget})


class SlackBudgetApprovalBlocks:
    """Builds lean Slack Block Kit payloads for the LiteLLM Slack bot."""

    APPROVE_HALF_ACTION_ID: Final = "budget_approval_approve_50pct"
    APPROVE_DOUBLE_ACTION_ID: Final = "budget_approval_approve_2x"
    REJECT_ACTION_ID: Final = "budget_approval_reject"

    def build_pending_payload(
        self,
        request: KeyBudgetApprovalRequest,
        *,
        chart_url: str,
    ) -> Mapping[str, object]:
        key_label: Final = request.key_alias or f"{request.token[:10]}..."
        team_label: Final = request.team_alias or request.team_id or "Unassigned"
        bump_50: Final = round(request.current_max_budget * 1.5, 6)
        bump_2x: Final = round(request.current_max_budget * 2.0, 6)
        fallback: Final = (
            f"Budget approval · {key_label}: "
            f"{_format_usd(request.current_spend)} / {_format_usd(request.current_max_budget)}"
        )

        requester: Final = request.requested_by or request.user_id or "auto-threshold"
        justification: Final = (
            request.justification or f"Auto-triggered at {request.threshold_pct}% of virtual-key budget cap"
        )
        summary_line: Final = (
            f"*Budget Approval* · Key: `{key_label}` ({team_label})\n"
            f"*Requested by:* `{requester}` · *Spend:* {_format_usd(request.current_spend)} / "
            f"{_format_usd(request.current_max_budget)}  "
            f"{_utilization_bar(request.current_spend, request.current_max_budget)}\n"
            f"*Justification:* {justification}"
        )

        blocks: Final[list[dict[str, object]]] = [  # mutable-ok: optional Lens section appended
            {"type": "section", "text": {"type": "mrkdwn", "text": summary_line}},
        ]

        if request.lens_insights is not None:
            blocks.append(
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": format_lens_slack_line(request.lens_insights)},
                }
            )

        blocks.extend(
            [
                {
                    "type": "image",
                    "image_url": chart_url,
                    "alt_text": f"Usage chart for {key_label}",
                },
                {
                    "type": "actions",
                    "block_id": f"budget_approval_{request.request_id}",
                    "elements": [
                        {
                            "type": "button",
                            "style": "primary",
                            "action_id": self.APPROVE_HALF_ACTION_ID,
                            "text": {"type": "plain_text", "text": f"+50% ({_format_usd(bump_50)})"},
                            "value": _action_value(request.request_id, bump_50),
                        },
                        {
                            "type": "button",
                            "style": "primary",
                            "action_id": self.APPROVE_DOUBLE_ACTION_ID,
                            "text": {"type": "plain_text", "text": f"2x ({_format_usd(bump_2x)})"},
                            "value": _action_value(request.request_id, bump_2x),
                        },
                        {
                            "type": "button",
                            "style": "danger",
                            "action_id": self.REJECT_ACTION_ID,
                            "text": {"type": "plain_text", "text": "Deny"},
                            "value": _action_value(request.request_id, None),
                        },
                    ],
                },
                {
                    "type": "context",
                    "elements": [
                        {
                            "type": "mrkdwn",
                            "text": (
                                f"LiteLLM Bot · {request.approver_slack_target or 'team lead'} · "
                                f"`{request.request_id[:8]}`"
                            ),
                        },
                    ],
                },
            ]
        )
        return {"text": fallback, "blocks": blocks}

    def build_resolved_payload(
        self,
        request: KeyBudgetApprovalRequest,
        *,
        chart_url: str,
        audit_log_id: str | None = None,
    ) -> Mapping[str, object]:
        key_label: Final = request.key_alias or f"{request.token[:10]}..."
        reviewer: Final = request.reviewed_by or "Unknown reviewer"

        new_cap: Final = request.approved_max_budget or request.requested_max_budget
        status_line: Final = (
            f"*Approved* · `{key_label}` · "
            f"{_format_usd(request.current_max_budget)} -> *{_format_usd(new_cap)}* by {reviewer}"
            if request.status == "approved"
            else f"*Denied* · `{key_label}` · cap unchanged at {_format_usd(request.current_max_budget)} by {reviewer}"
        )

        audit_part: Final = f" · Audit `{audit_log_id[:8]}`" if audit_log_id else ""
        blocks: Final[tuple[Mapping[str, object], ...]] = (
            {"type": "section", "text": {"type": "mrkdwn", "text": status_line}},
            {
                "type": "image",
                "image_url": chart_url,
                "alt_text": f"Usage chart for {key_label}",
            },
            {
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": f"LiteLLM Bot · via `{request.reviewed_by_source or 'slack'}`{audit_part}",
                    },
                ],
            },
        )
        return {"replace_original": True, "text": status_line, "blocks": list(blocks)}
