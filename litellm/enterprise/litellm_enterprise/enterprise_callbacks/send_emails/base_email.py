"""
Base class for sending emails to user after creating keys or invite links

"""

import html
import json
import os
import re
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from decimal import Decimal
from typing import Final, List, Literal, Optional

from litellm_enterprise.types.enterprise_callbacks.send_emails import (
    EmailEvent,
    EmailParams,
    SendKeyCreatedEmailEvent,
    SendKeyRotatedEmailEvent,
)

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.constants import (
    EMAIL_BUDGET_ALERT_MAX_SPEND_ALERT_PERCENTAGE,
    EMAIL_BUDGET_ALERT_TTL,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.email_templates.email_footer import EMAIL_FOOTER
from litellm.integrations.email_templates.key_created_email import (
    KEY_CREATED_EMAIL_TEMPLATE,
    KEY_CREATED_INSTRUCTIONS,
    KEY_CREATED_MESSAGE,
)
from litellm.integrations.email_templates.key_expiring_email import KEY_EXPIRING_EMAIL_TEMPLATE
from litellm.integrations.email_templates.key_rotated_email import (
    KEY_ROTATED_EMAIL_TEMPLATE,
    KEY_ROTATED_INSTRUCTIONS,
    KEY_ROTATED_MESSAGE,
)
from litellm.integrations.email_templates.templates import (
    GROUP_MAX_BUDGET_ALERT_EMAIL_TEMPLATE,
    KEY_MAX_BUDGET_ALERT_EMAIL_TEMPLATE,
    KEY_SOFT_BUDGET_ALERT_EMAIL_TEMPLATE,
    TEAM_MEMBER_MAX_BUDGET_ALERT_EMAIL_TEMPLATE,
    TEAM_SOFT_BUDGET_ALERT_EMAIL_TEMPLATE,
)
from litellm.integrations.email_templates.user_invitation_email import (
    USER_INVITATION_EMAIL_TEMPLATE,
    USER_INVITATION_INSTRUCTIONS,
    USER_INVITATION_MESSAGE,
)
from litellm.integrations.SlackAlerting.budget_alert_types import get_budget_alert_type
from litellm.integrations.SlackAlerting.budget_delivery import BudgetDelivery, DeliveryOutcome, RedisDeliveryLease
from litellm.proxy._types import (
    CallInfo,
    InvitationNew,
    Litellm_EntityType,
    UserAPIKeyAuth,
    WebhookEvent,
)
from litellm.proxy.common_utils.budget_alerts import (
    organization_email_key,
    organization_reached_threshold,
    organization_threshold_ttl,
    parse_budget_alert_recipients as _parse_email_list,
    recipient_digest,
)
from litellm.repositories.table_repositories import InvitationLinkRepository
from litellm.repositories.user_repository import UserRepository
from litellm.secret_managers.main import get_secret_bool
from litellm.types.integrations.slack_alerting import LITELLM_LOGO_URL

_BUDGET_ALERT_CLAIMS_TARGET: Final = "budget_alert_claims"


def _organization_email_amount(value: float) -> str:
    # Suppress accumulated float noise without rounding sub-cent charges to zero.
    return f"${Decimal(format(value, '.12g')):f}"


def _render_email_body(
    template: str, default_message: str, default_instructions: str, params: EmailParams, **event_values: str
) -> str:
    values: Final = dict(
        email_logo_url=params.logo_url,
        recipient_email=params.recipient_email,
        base_url=params.base_url,
        email_support_contact=params.support_contact,
        email_footer=params.signature,
        **event_values,
    )

    def render_copy(custom: str | None, default: str) -> str:
        if custom is None:
            return default.format(**values)
        escaped: Final = "<br>".join(html.escape(custom).splitlines())
        return f"<p>{escaped}</p>"

    return template.format(
        **values,
        message=render_copy(params.message, default_message),
        instructions=render_copy(params.instructions, default_instructions),
    )


def _key_budget_identity(event: WebhookEvent) -> str:
    if event.event_group != Litellm_EntityType.KEY:
        return ""
    if event.key_alias and event.key_alias.strip():
        return f"<b>Key alias:</b> {html.escape(event.key_alias)} <br />"
    if event.token and re.fullmatch(r"[a-f0-9]{64}", event.token):
        return f"<b>Key hash prefix:</b> {event.token[:12]} <br />"
    return ""


def _max_budget_alert_id(user_info: CallInfo) -> str:
    if user_info.event_group == Litellm_EntityType.TEAM:
        return f"team:{user_info.team_id}"
    if user_info.event_group == Litellm_EntityType.TEAM_MEMBER:
        return f"team_member:{user_info.user_id}:{user_info.team_id}"
    return user_info.token or user_info.user_id or "default_id"


def _threshold_claim_ttl(user_info: CallInfo) -> int:
    if user_info.event_group != Litellm_EntityType.ORGANIZATION:
        return EMAIL_BUDGET_ALERT_TTL
    return organization_threshold_ttl(user_info.budget_reset_at)


def _soft_budget_alert_id(user_info: CallInfo) -> str:
    if user_info.event_group == Litellm_EntityType.PROJECT and user_info.project_id:
        return f"{get_budget_alert_type('soft_budget').get_id(user_info)}:{user_info.user_email or user_info.user_id}"
    if user_info.event_group == Litellm_EntityType.TEAM:
        return user_info.team_id or "default_id"
    if user_info.event_group == Litellm_EntityType.ORGANIZATION:
        return user_info.organization_id or "default_id"
    if user_info.event_group == Litellm_EntityType.USER:
        return user_info.user_id or "default_id"
    return user_info.token or user_info.user_id or "default_id"


class BaseEmailLogger(CustomLogger):
    DEFAULT_LITELLM_EMAIL = "notifications@alerts.litellm.ai"
    DEFAULT_SUPPORT_EMAIL = "support@berri.ai"
    DEFAULT_SUBJECT_TEMPLATES = {
        EmailEvent.new_user_invitation: "LiteLLM: {event_message}",
        EmailEvent.virtual_key_created: "LiteLLM: {event_message}",
        EmailEvent.virtual_key_rotated: "LiteLLM: {event_message}",
        EmailEvent.virtual_key_expiring: "LiteLLM: Virtual Key Expiring",
    }

    def __init__(
        self,
        internal_usage_cache: Optional[DualCache] = None,
        **kwargs,
    ):
        """
        Initialize BaseEmailLogger

        Args:
            internal_usage_cache: DualCache instance for preventing duplicate alerts
            **kwargs: Additional arguments passed to CustomLogger
        """
        super().__init__(**kwargs)
        self.internal_usage_cache = internal_usage_cache or DualCache()
        self._org_email_delivery: Final = BudgetDelivery(self.internal_usage_cache)

    async def send_user_invitation_email(self, event: WebhookEvent):
        """
        Send email to user after inviting them to the team
        """
        email_params = await self._get_email_params(
            email_event=EmailEvent.new_user_invitation,
            user_id=event.user_id,
            user_email=getattr(event, "user_email", None),
            event_message=event.event_message,
        )

        verbose_proxy_logger.debug(
            f"send_user_invitation_email_event: {json.dumps(event, indent=4, default=str)}"
        )

        email_html_content = _render_email_body(
            USER_INVITATION_EMAIL_TEMPLATE,
            USER_INVITATION_MESSAGE,
            USER_INVITATION_INSTRUCTIONS,
            email_params,
            invitation_link=email_params.base_url,
        )

        await self.send_email(
            from_email=self.DEFAULT_LITELLM_EMAIL,
            to_email=[email_params.recipient_email],
            subject=email_params.subject,
            html_body=email_html_content,
        )

        pass

    async def send_key_created_email(
        self,
        send_key_created_email_event: SendKeyCreatedEmailEvent,
        *,
        await_delivery: bool = False,
    ):
        """
        Send email to user after creating key for the user
        """
        email_params = await self._get_email_params(
            user_id=send_key_created_email_event.user_id,
            user_email=send_key_created_email_event.user_email,
            email_event=EmailEvent.virtual_key_created,
            event_message=send_key_created_email_event.event_message,
        )

        verbose_proxy_logger.debug(
            f"send_key_created_email_event: {json.dumps(send_key_created_email_event, indent=4, default=str)}"
        )

        # Check if API key should be included in email
        include_api_key = get_secret_bool(
            secret_name="EMAIL_INCLUDE_API_KEY", default_value=True
        )
        if include_api_key is None:
            include_api_key = True  # Default to True if not set
        key_token_display = (
            send_key_created_email_event.virtual_key
            if include_api_key
            else "[Key hidden for security - retrieve from dashboard]"
        )

        email_html_content = _render_email_body(
            KEY_CREATED_EMAIL_TEMPLATE,
            KEY_CREATED_MESSAGE,
            KEY_CREATED_INSTRUCTIONS,
            email_params,
            key_budget=self._format_key_budget(send_key_created_email_event.max_budget),
            key_token=key_token_display,
        )

        send = self.send_email_and_confirm if await_delivery else self.send_email
        await send(
            from_email=self.DEFAULT_LITELLM_EMAIL,
            to_email=[email_params.recipient_email],
            subject=email_params.subject,
            html_body=email_html_content,
        )

    async def send_key_expiring_email(
        self,
        *,
        user_id: str,
        user_email: str,
        key_display: str,
        expires: datetime,
        days_remaining: int,
    ) -> None:
        email_params: Final = await self._get_email_params(
            user_id=user_id,
            user_email=user_email,
            email_event=EmailEvent.virtual_key_expiring,
            event_message="Virtual Key Expiring",
        )
        expiry_display: Final = expires.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        body: Final = KEY_EXPIRING_EMAIL_TEMPLATE.format(
            email_logo_url=html.escape(email_params.logo_url, quote=True),
            recipient_email=html.escape(email_params.recipient_email),
            key_display=html.escape(key_display),
            expiry_display=expiry_display,
            days_remaining=days_remaining,
            day_label="day" if days_remaining == 1 else "days",
            base_url=html.escape(email_params.base_url, quote=True),
            email_support_contact=html.escape(email_params.support_contact),
            email_footer=email_params.signature,
        )
        await self.send_email(
            from_email=self.DEFAULT_LITELLM_EMAIL,
            to_email=[email_params.recipient_email],
            subject=email_params.subject,
            html_body=body,
        )

    async def send_key_rotated_email(
        self, send_key_rotated_email_event: SendKeyRotatedEmailEvent
    ):
        """
        Send email to user after rotating key for the user
        """
        email_params = await self._get_email_params(
            user_id=send_key_rotated_email_event.user_id,
            user_email=send_key_rotated_email_event.user_email,
            email_event=EmailEvent.virtual_key_rotated,
            event_message=send_key_rotated_email_event.event_message,
        )

        verbose_proxy_logger.debug(
            f"send_key_rotated_email_event: {json.dumps(send_key_rotated_email_event, indent=4, default=str)}"
        )

        # Check if API key should be included in email
        include_api_key = get_secret_bool(
            secret_name="EMAIL_INCLUDE_API_KEY", default_value=True
        )
        if include_api_key is None:
            include_api_key = True  # Default to True if not set
        key_token_display = (
            send_key_rotated_email_event.virtual_key
            if include_api_key
            else "[Key hidden for security - retrieve from dashboard]"
        )

        email_html_content = _render_email_body(
            KEY_ROTATED_EMAIL_TEMPLATE,
            KEY_ROTATED_MESSAGE,
            KEY_ROTATED_INSTRUCTIONS,
            email_params,
            key_budget=self._format_key_budget(send_key_rotated_email_event.max_budget),
            key_token=key_token_display,
        )

        await self.send_email(
            from_email=self.DEFAULT_LITELLM_EMAIL,
            to_email=[email_params.recipient_email],
            subject=email_params.subject,
            html_body=email_html_content,
        )
        pass

    async def send_soft_budget_alert_email(self, event: WebhookEvent):
        """
        Send email to user when soft budget is crossed
        """
        email_params = await self._get_email_params(
            email_event=EmailEvent.soft_budget_crossed,  # Reuse existing event type for subject template
            user_id=event.user_id,
            user_email=event.user_email,
            event_message=event.event_message,
        )

        verbose_proxy_logger.debug(
            f"send_soft_budget_alert_email_event: {json.dumps(event.model_dump(exclude_none=True), indent=4, default=str)}"
        )

        # Format budget values
        soft_budget_str = (
            f"${event.soft_budget}" if event.soft_budget is not None else "N/A"
        )
        spend_str = f"${event.spend}" if event.spend is not None else "$0.00"
        max_budget_info = ""
        if event.max_budget is not None:
            max_budget_info = f"<b>Maximum Budget:</b> ${event.max_budget} <br />"

        email_html_content = KEY_SOFT_BUDGET_ALERT_EMAIL_TEMPLATE.format(
            key_identity=_key_budget_identity(event),
            email_logo_url=email_params.logo_url,
            recipient_email=email_params.recipient_email,
            soft_budget=soft_budget_str,
            spend=spend_str,
            max_budget_info=max_budget_info,
            base_url=email_params.base_url,
            email_support_contact=email_params.support_contact,
            email_footer=email_params.signature,
        )
        await self.send_email(
            from_email=self.DEFAULT_LITELLM_EMAIL,
            to_email=[email_params.recipient_email],
            subject=email_params.subject,
            html_body=email_html_content,
        )
        pass

    async def send_team_soft_budget_alert_email(self, event: WebhookEvent):
        """
        Send email to team members when team soft budget is crossed
        Supports multiple recipients via alert_emails field from team metadata
        """
        # Collect all recipient emails
        recipient_emails: List[str] = []

        # Add additional alert emails from team metadata.soft_budget_alert_emails
        if hasattr(event, "alert_emails") and event.alert_emails:
            for email in event.alert_emails:
                if email and email not in recipient_emails:  # Avoid duplicates
                    recipient_emails.append(email)

        # If no recipients found, skip sending
        if not recipient_emails:
            verbose_proxy_logger.warning(
                f"No recipient emails found for team soft budget alert. event={event.model_dump(exclude_none=True)}"
            )
            return

        # Validate that we have at least one valid email address
        first_recipient_email = recipient_emails[0]
        if not first_recipient_email or not first_recipient_email.strip():
            verbose_proxy_logger.warning(
                f"Invalid recipient email found for team soft budget alert. event={event.model_dump(exclude_none=True)}"
            )
            return

        verbose_proxy_logger.debug(
            f"send_team_soft_budget_alert_email_event: {json.dumps(event.model_dump(exclude_none=True), indent=4, default=str)}"
        )

        # Get email params using the first recipient email (for template formatting)
        # For team alerts with alert_emails, we don't need user_id lookup since we already have email addresses
        # Pass user_id=None to prevent _get_email_params from trying to look up email from a potentially None user_id
        email_params = await self._get_email_params(
            email_event=EmailEvent.soft_budget_crossed,
            user_id=None,  # Team alerts don't require user_id when alert_emails are provided
            user_email=first_recipient_email,
            event_message=event.event_message,
        )

        # Format budget values
        soft_budget_str = (
            f"${event.soft_budget}" if event.soft_budget is not None else "N/A"
        )
        spend_str = f"${event.spend}" if event.spend is not None else "$0.00"
        max_budget_info = ""
        if event.max_budget is not None:
            max_budget_info = f"<b>Maximum Budget:</b> ${event.max_budget} <br />"

        # Use team alias or generic greeting
        team_alias = event.team_alias or "Team"

        email_html_content = TEAM_SOFT_BUDGET_ALERT_EMAIL_TEMPLATE.format(
            email_logo_url=email_params.logo_url,
            team_alias=team_alias,
            soft_budget=soft_budget_str,
            spend=spend_str,
            max_budget_info=max_budget_info,
            base_url=email_params.base_url,
            email_support_contact=email_params.support_contact,
            email_footer=email_params.signature,
        )

        # Send email to all recipients
        await self.send_email(
            from_email=self.DEFAULT_LITELLM_EMAIL,
            to_email=recipient_emails,
            subject=email_params.subject,
            html_body=email_html_content,
        )
        pass

    async def send_max_budget_alert_email(
        self,
        event: WebhookEvent,
        threshold_pct: Optional[int] = None,
        recipient_emails: Optional[List[str]] = None,
    ):
        """
        Send email to user when max budget alert threshold is reached.

        Args:
            event: The webhook event with spend/budget info
            threshold_pct: Override percentage for multi-threshold alerts (e.g. 50, 75, 100).
                          When None, uses EMAIL_BUDGET_ALERT_MAX_SPEND_ALERT_PERCENTAGE (old behavior).
            recipient_emails: Override recipient list for multi-threshold alerts.
                             When None, resolves single owner email via _get_email_params (old behavior).
        """
        verbose_proxy_logger.debug(
            f"send_max_budget_alert_email_event: {json.dumps(event.model_dump(exclude_none=True), indent=4, default=str)}"
        )

        # Format budget values
        spend_str = f"${event.spend}" if event.spend is not None else "$0.00"
        max_budget_str = (
            f"${event.max_budget}" if event.max_budget is not None else "N/A"
        )

        # Calculate percentage and alert threshold
        percentage = threshold_pct if threshold_pct is not None else int(
            EMAIL_BUDGET_ALERT_MAX_SPEND_ALERT_PERCENTAGE * 100
        )
        threshold_fraction = percentage / 100.0
        alert_threshold_str = (
            f"${event.max_budget * threshold_fraction:.2f}"
            if event.max_budget is not None
            else "N/A"
        )
        if event.event_group == Litellm_EntityType.ORGANIZATION and event.max_budget is not None:
            spend_str = _organization_email_amount(event.spend or 0.0)
            max_budget_str = _organization_email_amount(event.max_budget)
            alert_threshold_str = _organization_email_amount(event.max_budget * threshold_fraction)

        if recipient_emails:
            # Multi-threshold path: batch send with generic key-based greeting
            email_params = await self._get_email_params(
                email_event=EmailEvent.max_budget_alert,
                user_id=event.user_id,
                user_email=event.user_email or recipient_emails[0],
                event_message=event.event_message,
            )
            if event.event_group == Litellm_EntityType.TEAM_MEMBER:
                email_html_content = TEAM_MEMBER_MAX_BUDGET_ALERT_EMAIL_TEMPLATE.format(
                    email_logo_url=email_params.logo_url,
                    member=html.escape(event.user_email or event.user_id or ""),
                    team_alias=html.escape(event.team_alias or event.team_id or ""),
                    percentage=percentage,
                    spend=spend_str,
                    max_budget=max_budget_str,
                    alert_threshold=alert_threshold_str,
                    base_url=email_params.base_url,
                    email_support_contact=email_params.support_contact,
                    email_footer=email_params.signature,
                )
            elif event.event_group in (Litellm_EntityType.TEAM, Litellm_EntityType.ORGANIZATION):
                organization: Final = event.event_group == Litellm_EntityType.ORGANIZATION
                group: Final = "organization" if organization else "team"
                alias: Final = (
                    (event.organization_alias or event.organization_id)
                    if organization
                    else (event.team_alias or event.team_id)
                )
                email_html_content = GROUP_MAX_BUDGET_ALERT_EMAIL_TEMPLATE.format(
                    email_logo_url=email_params.logo_url,
                    group=group,
                    group_title=group.title(),
                    alias=html.escape(alias or ""),
                    period=(f" (period ending {event.budget_reset_at:%Y-%m-%d %H:%M %Z})" if organization and event.budget_reset_at else ""),
                    spend_label="Spend at crossing" if organization else "Current Spend",
                    percentage=percentage,
                    spend=spend_str,
                    max_budget=max_budget_str,
                    alert_threshold=alert_threshold_str,
                    base_url=email_params.base_url,
                    email_support_contact=email_params.support_contact,
                    email_footer=email_params.signature,
                )
            else:
                email_html_content = KEY_MAX_BUDGET_ALERT_EMAIL_TEMPLATE.format(
                    key_identity=_key_budget_identity(event),
                    email_logo_url=email_params.logo_url,
                    recipient_email=html.escape(event.user_email or "there"),
                    percentage=percentage,
                    spend=spend_str,
                    max_budget=max_budget_str,
                    alert_threshold=alert_threshold_str,
                    base_url=email_params.base_url,
                    email_support_contact=email_params.support_contact,
                    email_footer=email_params.signature,
                )
            send: Final = (
                self.send_email_and_confirm if event.event_group == Litellm_EntityType.ORGANIZATION else self.send_email
            )
            await send(
                from_email=self.DEFAULT_LITELLM_EMAIL,
                to_email=recipient_emails,
                subject=email_params.subject,
                html_body=email_html_content,
            )
        else:
            # Old path: single recipient resolved from user_id/user_email
            email_params = await self._get_email_params(
                email_event=EmailEvent.max_budget_alert,
                user_id=event.user_id,
                user_email=event.user_email,
                event_message=event.event_message,
            )
            email_html_content = KEY_MAX_BUDGET_ALERT_EMAIL_TEMPLATE.format(
                key_identity=_key_budget_identity(event),
                email_logo_url=email_params.logo_url,
                recipient_email=email_params.recipient_email,
                percentage=percentage,
                spend=spend_str,
                max_budget=max_budget_str,
                alert_threshold=alert_threshold_str,
                base_url=email_params.base_url,
                email_support_contact=email_params.support_contact,
                email_footer=email_params.signature,
            )
            await self.send_email(
                from_email=self.DEFAULT_LITELLM_EMAIL,
                to_email=[email_params.recipient_email],
                subject=email_params.subject,
                html_body=email_html_content,
            )

    @with_service_target(_BUDGET_ALERT_CLAIMS_TARGET)
    async def budget_alerts(
        self,
        type: Literal[
            "token_budget",
            "soft_budget",
            "max_budget_alert",
            "user_budget",
            "team_budget",
            "organization_budget",
            "proxy_budget",
            "projected_limit_exceeded",
        ],
        user_info: CallInfo,
    ):
        """
        Send a budget alert via email

        Args:
            type: The type of budget alert to send
            user_info: The user info to send the alert for
        """
        ## PREVENTITIVE ALERTING ##
        # - Alert once within 24hr period
        # - Cache this information
        # - Don't re-alert, if alert already sent
        _cache: DualCache = self.internal_usage_cache

        # For soft_budget alerts, check if we've already sent an alert
        if type == "soft_budget":
            # For team soft budget alerts, we only need team soft_budget to be set
            # For other entity types, we need either max_budget or soft_budget
            if user_info.event_group == Litellm_EntityType.TEAM:
                if user_info.soft_budget is None:
                    return
                # For team soft budget alerts, require alert_emails to be configured
                # Team soft budget alerts are sent via metadata.soft_budget_alerting_emails
                if user_info.alert_emails is None or len(user_info.alert_emails) == 0:
                    verbose_proxy_logger.debug(
                        "Skipping team soft budget email alert: no alert_emails configured",
                    )
                    return
            elif user_info.event_group in (Litellm_EntityType.TAG, Litellm_EntityType.MODEL_ACCESS_GROUP):
                verbose_proxy_logger.debug(
                    "Skipping soft budget email alert: a tag or model access group has no recipient",
                )
                return
            else:
                # For non-team alerts, require either max_budget or soft_budget
                if user_info.max_budget is None and user_info.soft_budget is None:
                    return
            if (
                user_info.soft_budget is not None
                and user_info.spend >= user_info.soft_budget
            ):
                soft_budget_id: Final = _soft_budget_alert_id(user_info)
                _cache_key = f"email_budget_alerts:soft_budget_crossed:{soft_budget_id}"

                send_count = await _cache.async_increment_cache(
                    key=_cache_key,
                    value=1,
                    ttl=EMAIL_BUDGET_ALERT_TTL,
                )
                if send_count is None or send_count <= 1:
                    # Create WebhookEvent for soft budget alert
                    event_message = f"Soft Budget Crossed - Total Soft Budget: ${user_info.soft_budget}"
                    webhook_event = WebhookEvent(
                        event="soft_budget_crossed",
                        event_message=event_message,
                        spend=user_info.spend,
                        max_budget=user_info.max_budget,
                        soft_budget=user_info.soft_budget,
                        token=user_info.token,
                        customer_id=user_info.customer_id,
                        user_id=user_info.user_id,
                        team_id=user_info.team_id,
                        team_alias=user_info.team_alias,
                        organization_id=user_info.organization_id,
                        project_id=user_info.project_id,
                        user_email=user_info.user_email,
                        key_alias=user_info.key_alias,
                        projected_exceeded_date=user_info.projected_exceeded_date,
                        projected_spend=user_info.projected_spend,
                        event_group=user_info.event_group,
                        alert_emails=user_info.alert_emails,
                    )

                    try:
                        # Use team-specific function for team alerts, otherwise use standard function
                        if user_info.event_group == Litellm_EntityType.TEAM:
                            await self.send_team_soft_budget_alert_email(webhook_event)
                        else:
                            await self.send_soft_budget_alert_email(webhook_event)
                    except Exception as e:
                        verbose_proxy_logger.error(
                            f"Error sending soft budget alert email: {e}",
                            exc_info=True,
                        )
                        await self._release_budget_alert_claim(_cache, _cache_key)
            return

        # For max_budget_alert, check if we've already sent an alert
        if type == "max_budget_alert":
            if user_info.max_budget is not None and user_info.spend is not None:
                if user_info.max_budget_alert_emails:
                    # New path: multi-threshold alerts
                    delivered: Final = await self._handle_multi_threshold_max_budget_alert(
                        user_info=user_info, _cache=_cache
                    )
                    return delivered if user_info.event_group == Litellm_EntityType.ORGANIZATION else None

                alert_threshold = (
                    user_info.max_budget * EMAIL_BUDGET_ALERT_MAX_SPEND_ALERT_PERCENTAGE
                )

                # Only alert if we've crossed the threshold but haven't exceeded max_budget yet
                if (
                    user_info.spend >= alert_threshold
                    and user_info.spend < user_info.max_budget
                ):
                    # Generate cache key based on event type and identifier
                    _id = user_info.token or user_info.user_id or "default_id"
                    _cache_key = f"email_budget_alerts:max_budget_alert:{_id}"

                    send_count = await _cache.async_increment_cache(
                        key=_cache_key,
                        value=1,
                        ttl=EMAIL_BUDGET_ALERT_TTL,
                    )
                    if send_count is None or send_count <= 1:
                        # Calculate percentage
                        percentage = int(
                            EMAIL_BUDGET_ALERT_MAX_SPEND_ALERT_PERCENTAGE * 100
                        )

                        # Create WebhookEvent for max budget alert
                        event_message = f"Max Budget Alert - {percentage}% of Maximum Budget Reached"
                        webhook_event = WebhookEvent(
                            event="max_budget_alert",
                            event_message=event_message,
                            spend=user_info.spend,
                            max_budget=user_info.max_budget,
                            soft_budget=user_info.soft_budget,
                            token=user_info.token,
                            customer_id=user_info.customer_id,
                            user_id=user_info.user_id,
                            team_id=user_info.team_id,
                            team_alias=user_info.team_alias,
                            organization_id=user_info.organization_id,
                            user_email=user_info.user_email,
                            key_alias=user_info.key_alias,
                            projected_exceeded_date=user_info.projected_exceeded_date,
                            projected_spend=user_info.projected_spend,
                            event_group=user_info.event_group,
                        )

                        try:
                            await self.send_max_budget_alert_email(webhook_event)
                        except Exception as e:
                            verbose_proxy_logger.error(
                                f"Error sending max budget alert email: {e}",
                                exc_info=True,
                            )
                            await self._release_budget_alert_claim(_cache, _cache_key)
            return

    @with_service_target(_BUDGET_ALERT_CLAIMS_TARGET)
    async def _handle_multi_threshold_max_budget_alert(
        self,
        user_info: CallInfo,
        _cache: DualCache,
    ):
        """
        Loop over configured thresholds in max_budget_alert_emails,
        check cache per threshold, and send to configured recipients.
        """
        return all([result async for result in self._threshold_deliveries(user_info, _cache)])

    async def _threshold_deliveries(self, user_info: CallInfo, _cache: DualCache) -> AsyncIterator[bool]:
        if not user_info.max_budget_alert_emails or user_info.max_budget is None:
            return
        ttl: Final = _threshold_claim_ttl(user_info)
        for threshold_str, raw_emails in user_info.max_budget_alert_emails.items():
            try:
                threshold_pct = int(threshold_str)
            except (ValueError, TypeError):
                continue

            threshold_amount = user_info.max_budget * (threshold_pct / 100.0)
            if not (
                organization_reached_threshold(user_info.spend, threshold_amount)
                if user_info.event_group == Litellm_EntityType.ORGANIZATION else user_info.spend >= threshold_amount
            ):
                continue

            _id = _max_budget_alert_id(user_info)

            # Parse emails + auto-include owner
            emails = _parse_email_list(raw_emails)
            if user_info.user_email and user_info.event_group != Litellm_EntityType.ORGANIZATION:
                emails.append(user_info.user_email)
            if not emails:
                verbose_proxy_logger.warning(
                    "No recipients for %d%% threshold on %s, skipping alert",
                    threshold_pct,
                    _id,
                )
                continue
            if user_info.event_group == Litellm_EntityType.TEAM_MEMBER:
                event_message = f"Team Member Budget Alert - {threshold_pct}% of Team Member Budget Reached"
            elif user_info.event_group == Litellm_EntityType.TEAM:
                event_message = f"Team Budget Alert - {threshold_pct}% of Team Budget Reached"
            elif user_info.event_group == Litellm_EntityType.ORGANIZATION:
                event_message = f"Organization Budget Alert - {threshold_pct}% of Organization Budget Reached"
            else:
                event_message = f"Max Budget Alert - {threshold_pct}% of Maximum Budget Reached"
            webhook_event = WebhookEvent(
                event="max_budget_alert",
                event_message=event_message,
                spend=user_info.spend,
                max_budget=user_info.max_budget,
                soft_budget=user_info.soft_budget,
                token=user_info.token,
                customer_id=user_info.customer_id,
                user_id=user_info.user_id,
                team_id=user_info.team_id,
                team_alias=user_info.team_alias,
                organization_id=user_info.organization_id,
                organization_alias=user_info.organization_alias,
                budget_reset_at=user_info.budget_reset_at,
                user_email=user_info.user_email,
                key_alias=user_info.key_alias,
                projected_exceeded_date=user_info.projected_exceeded_date,
                projected_spend=user_info.projected_spend,
                event_group=user_info.event_group,
            )

            if user_info.event_group == Litellm_EntityType.ORGANIZATION:
                for recipient in dict.fromkeys(emails):
                    yield await self._send_organization_threshold(ttl, webhook_event, threshold_pct, recipient)
            else:
                _cache_key = f"email_budget_alerts:max_budget_alert:{threshold_pct}:{_id}"
                await self._send_claimed_threshold(
                    _cache, _cache_key, ttl, webhook_event, threshold_pct, list(set(emails))
                )

    @with_service_target(_BUDGET_ALERT_CLAIMS_TARGET)
    async def _send_claimed_threshold(
        self, cache: DualCache, key: str, ttl: int, event: WebhookEvent, percentage: int, recipients: list[str]
    ) -> bool:
        count: Final = await cache.async_increment_cache(key=key, value=1, ttl=ttl)
        if count is not None and count > 1:
            return True
        try:
            await self.send_max_budget_alert_email(event, threshold_pct=percentage, recipient_emails=recipients)
        except Exception:
            verbose_proxy_logger.exception("Error sending max budget alert email for %d%%", percentage)
            await self._release_budget_alert_claim(cache, key)
            return False
        return True

    async def _send_organization_threshold(
        self, ttl: int, event: WebhookEvent, percentage: int, recipient: str
    ) -> bool:
        async def send() -> DeliveryOutcome:
            await self.send_max_budget_alert_email(event, threshold_pct=percentage, recipient_emails=[recipient])
            return "sent"

        key: Final = organization_email_key(
            event.organization_id, event.budget_reset_at, str(percentage), recipient_digest(recipient)
        )
        redis: Final = self.internal_usage_cache.redis_cache
        outcome: Final = await self._org_email_delivery.deliver(
            key=key, send=send, ttl=ttl, lease=RedisDeliveryLease(redis) if redis is not None else None
        )
        return outcome == "sent" or (outcome == "skipped" and await self._org_email_delivery.already_sent(key))

    @with_service_target(_BUDGET_ALERT_CLAIMS_TARGET)
    async def _release_budget_alert_claim(self, cache: DualCache, cache_key: str) -> None:
        try:
            await cache.async_delete_cache(key=cache_key)
        except Exception:
            verbose_proxy_logger.debug(
                "Failed to release budget alert claim for %s; it expires with the TTL",
                cache_key,
            )

    async def _get_email_params(
        self,
        email_event: EmailEvent,
        user_id: Optional[str] = None,
        user_email: Optional[str] = None,
        event_message: Optional[str] = None,
    ) -> EmailParams:
        """
        Get common email parameters used across different email sending methods

        Args:
            email_event: Type of email event
            user_id: Optional user ID to look up email
            user_email: Optional direct email address
            event_message: Optional message to include in email subject

        Returns:
            EmailParams object containing logo_url, support_contact, base_url, recipient_email, subject, and signature
        """
        # Get email parameters with premium check for custom values
        custom_logo = os.getenv("EMAIL_LOGO_URL", None)
        custom_support = os.getenv("EMAIL_SUPPORT_CONTACT", None)
        custom_signature = os.getenv("EMAIL_SIGNATURE", None)
        custom_subject_invitation = os.getenv("EMAIL_SUBJECT_INVITATION", None)
        custom_subject_key_created = os.getenv("EMAIL_SUBJECT_KEY_CREATED", None)

        # Track which custom values were not applied
        unused_custom_fields: list[str] = []

        # Function to safely get custom value or default
        def get_custom_or_default(
            custom_value: Optional[str], default_value: str, field_name: str
        ) -> str:
            if (
                custom_value is not None
            ):  # Only check premium if trying to use custom value
                from litellm.proxy.proxy_server import premium_user

                if premium_user is not True:
                    unused_custom_fields.append(field_name)
                    return default_value
                return custom_value
            return default_value

        # Get parameters, falling back to defaults if custom values aren't allowed
        logo_url = get_custom_or_default(custom_logo, LITELLM_LOGO_URL, "logo URL")
        support_contact = get_custom_or_default(
            custom_support, self.DEFAULT_SUPPORT_EMAIL, "support contact"
        )
        base_url = os.getenv(
            "PROXY_BASE_URL", "http://0.0.0.0:4000"
        )  # Not a premium feature
        signature = get_custom_or_default(
            custom_signature, EMAIL_FOOTER, "email signature"
        )

        # Get custom subject template based on email event type
        if email_event == EmailEvent.new_user_invitation:
            subject_template = get_custom_or_default(
                custom_subject_invitation,
                self.DEFAULT_SUBJECT_TEMPLATES[EmailEvent.new_user_invitation],
                "invitation subject template",
            )
        elif email_event == EmailEvent.virtual_key_created:
            subject_template = get_custom_or_default(
                custom_subject_key_created,
                self.DEFAULT_SUBJECT_TEMPLATES[EmailEvent.virtual_key_created],
                "key created subject template",
            )
        elif email_event == EmailEvent.virtual_key_rotated:
            custom_subject_key_rotated = os.getenv("EMAIL_SUBJECT_KEY_ROTATED", None)
            subject_template = get_custom_or_default(
                custom_subject_key_rotated,
                self.DEFAULT_SUBJECT_TEMPLATES[EmailEvent.virtual_key_rotated],
                "key rotated subject template",
            )
        else:
            subject_template = self.DEFAULT_SUBJECT_TEMPLATES.get(email_event, "LiteLLM: {event_message}")

        subject = (
            subject_template.format(event_message=event_message)
            if event_message
            else "LiteLLM Notification"
        )

        recipient_email: Optional[str] = (
            user_email or await self._lookup_user_email_from_db(user_id=user_id)
        )
        if recipient_email is None:
            raise ValueError(
                f"User email not found for user_id: {user_id}. User email is required to send email."
            )

        # if user invited event then send invitation link
        if email_event == EmailEvent.new_user_invitation:
            base_url = await self._get_invitation_link(
                user_id=user_id, base_url=base_url
            )

        copy_suffix: Final = {
            EmailEvent.new_user_invitation: "INVITATION",
            EmailEvent.virtual_key_created: "KEY_CREATED",
            EmailEvent.virtual_key_rotated: "KEY_ROTATED",
        }.get(email_event)

        def get_body_copy(field: str) -> str | None:
            if copy_suffix is None:
                return None
            setting: Final = f"EMAIL_{field}_{copy_suffix}"
            value: Final = os.getenv(setting)
            if value is None or not value.strip():
                return None
            return get_custom_or_default(value, "", setting) or None

        message: Final = get_body_copy("MESSAGE")
        instructions: Final = get_body_copy("INSTRUCTIONS")

        # If any custom fields were not applied, log a warning
        if unused_custom_fields:
            fields_str = ", ".join(unused_custom_fields)
            warning_msg = (
                f"Email sent with default values instead of custom values for: {fields_str}. "
                "This is an Enterprise feature. To use custom email fields, please upgrade to LiteLLM Enterprise. "
                "Schedule a meeting here: https://enterprise.litellm.ai/demo"
            )
            verbose_proxy_logger.warning(f"{warning_msg}")

        return EmailParams(
            logo_url=logo_url,
            support_contact=support_contact,
            base_url=base_url,
            recipient_email=recipient_email,
            subject=subject,
            signature=signature,
            message=message,
            instructions=instructions,
        )

    def _format_key_budget(self, max_budget: Optional[float]) -> str:
        """
        Format the key budget to be displayed in the email
        """
        if max_budget is None:
            return "No budget"
        return f"${max_budget}"

    async def _lookup_user_email_from_db(self, user_id: Optional[str]) -> Optional[str]:
        """
        Lookup user email from user_id
        """
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            verbose_proxy_logger.debug(
                f"Prisma client not found. Unable to lookup user email for user_id: {user_id}"
            )
            return None

        user_row = await UserRepository(prisma_client).table.find_unique(
            where={"user_id": user_id}
        )

        if user_row is not None:
            return user_row.user_email
        return None

    async def _get_invitation_link(self, user_id: Optional[str], base_url: str) -> str:
        """
        Get invitation link for the user
        """
        # Early validation
        if not user_id:
            verbose_proxy_logger.warning(
                "No user_id provided for invitation link. Email will link to base URL instead of onboarding page"
            )
            return base_url

        if not await self._is_prisma_client_available():
            verbose_proxy_logger.warning(
                "Prisma client not available. Email will link to base URL instead of onboarding page"
            )
            return base_url

        # Wait for any concurrent invitation creation to complete
        await self._wait_for_invitation_creation()

        # Get or create invitation
        invitation = await self._get_or_create_invitation(user_id)
        if not invitation:
            verbose_proxy_logger.warning(
                f"Failed to get/create invitation for user_id: {user_id}. Email will link to base URL instead of onboarding page"
            )
            return base_url

        invitation_link = self._construct_invitation_link(invitation.id, base_url)
        verbose_proxy_logger.info(
            f"Successfully created invitation link for user_id: {user_id}"
        )
        return invitation_link

    async def _is_prisma_client_available(self) -> bool:
        """Check if Prisma client is available"""
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            verbose_proxy_logger.debug(
                "Prisma client not found. Unable to lookup invitation"
            )
            return False
        return True

    async def _wait_for_invitation_creation(self) -> None:
        """
        Wait for any concurrent invitation creation to complete.

        The UI calls /invitation/new to generate the invitation link.
        We wait to ensure any pending invitation creation is completed.
        """
        import asyncio

        await asyncio.sleep(10)

    async def _get_or_create_invitation(self, user_id: str):
        """
        Get existing invitation or create a new one for the user

        Returns:
            Invitation object with id attribute, or None if failed
        """
        from litellm.proxy.management_helpers.user_invitation import (
            create_invitation_for_user,
        )
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            verbose_proxy_logger.error(
                "Prisma client is None in _get_or_create_invitation"
            )
            return None

        try:
            # Try to get existing invitation
            existing_invitations = (
                await InvitationLinkRepository(prisma_client).table.find_many(
                    where={"user_id": user_id},
                    order={"created_at": "desc"},
                )
            )

            if existing_invitations and len(existing_invitations) > 0:
                verbose_proxy_logger.debug(
                    f"Found existing invitation for user_id: {user_id}"
                )
                return existing_invitations[0]

            # Create new invitation if none exists
            verbose_proxy_logger.debug(
                f"Creating new invitation for user_id: {user_id}"
            )
            return await create_invitation_for_user(
                data=InvitationNew(user_id=user_id),
                user_api_key_dict=UserAPIKeyAuth(user_id=user_id),
            )

        except Exception as e:
            verbose_proxy_logger.error(
                f"Error getting/creating invitation for user_id {user_id}: {e}"
            )
            return None

    def _construct_invitation_link(self, invitation_id: str, base_url: str) -> str:
        """
        Construct invitation link for the user

        # http://localhost:4000/ui/onboarding?invitation_id=7a096b3a-37c6-440f-9dd1-ba22e8043f6b
        """
        base_url = base_url.rstrip("/")
        invitation_link = f"{base_url}/ui/onboarding?invitation_id={invitation_id}"
        return invitation_link

    async def send_email(
        self,
        from_email: str,
        to_email: List[str],
        subject: str,
        html_body: str,
    ):
        pass

    async def send_email_and_confirm(
        self,
        from_email: str,
        to_email: List[str],
        subject: str,
        html_body: str,
    ) -> None:
        """Send and raise when the provider is known to have refused the email."""
        await self.send_email(from_email=from_email, to_email=to_email, subject=subject, html_body=html_body)
