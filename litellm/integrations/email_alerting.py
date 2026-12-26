"""
Functions for sending Email Alerts
"""

import os
from collections.abc import Awaitable, Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_logger
from litellm.repositories.team_repository import TeamRepository
from litellm.types.integrations.slack_alerting import Litellm_EntityType, WebhookEvent

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

# we use this for the email header, please send a test email if you change this. verify it looks good on email
LITELLM_LOGO_URL: Final = "https://litellm-listing.s3.amazonaws.com/litellm_logo.png"
LITELLM_SUPPORT_CONTACT: Final = "support@berri.ai"


def _query_raw_rows(
    client: "PrismaClient", query: str, *args: object
) -> Awaitable[Sequence[Mapping[str, object]] | None]:
    from litellm.proxy.utils import query_raw_rows

    return query_raw_rows(client.db, query, *args)


async def get_all_team_member_emails(team_id: str | None = None) -> tuple[str, ...]:
    verbose_logger.debug("Email Alerting: Getting all team members for team_id=%s", team_id)
    if team_id is None:
        return ()
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise Exception("Not connected to DB!")

    team_row: Final = await TeamRepository(prisma_client).table.find_unique(
        where={
            "team_id": team_id,
        }
    )

    if team_row is None:
        return ()

    _team_members: Final = team_row.members_with_roles
    verbose_logger.debug(
        "Email Alerting: Got team members for team_id=%s Team Members: %s",
        team_id,
        _team_members,
    )
    _team_member_user_ids: Final[list[str]] = []
    for member in _team_members:
        if member and isinstance(member, dict):
            _user_id = member.get("user_id")
            if _user_id and isinstance(_user_id, str):
                _team_member_user_ids.append(_user_id)

    sql_query: Final = """
        SELECT user_email
        FROM "LiteLLM_UserTable"
        WHERE user_id = ANY($1::TEXT[]);
    """

    _result: Final = await _query_raw_rows(prisma_client, sql_query, _team_member_user_ids)

    verbose_logger.debug("Email Alerting: Got all Emails for team, emails=%s", _result)

    if _result is None:
        return ()

    return tuple(email for user in _result if isinstance(email := user.get("user_email"), str) and email)


async def budget_email_recipients(webhook_event: WebhookEvent) -> tuple[str, ...]:
    """Team budget alerts go to every team member with an email; every other budget alert goes to the owner."""
    if webhook_event.event_group == Litellm_EntityType.TEAM:
        return await get_all_team_member_emails(webhook_event.team_id)
    return (webhook_event.user_email,) if webhook_event.user_email else ()


def budget_email_signature(premium_user: bool) -> str | None:
    """The EMAIL_SIGNATURE budget alert emails end with, which only a licensed proxy applies."""
    signature: Final = os.getenv("EMAIL_SIGNATURE")
    if signature is None or premium_user is True:
        return signature
    verbose_logger.warning(
        "Budget alert email sent with the default sign-off instead of EMAIL_SIGNATURE. "
        "This is an Enterprise feature. To use a custom email signature, please upgrade to LiteLLM Enterprise. "
        "Schedule a meeting here: https://enterprise.litellm.ai/demo"
    )
    return None


def _sign_off(signature: str | None, indent: str) -> str:
    return f"Best, <br />\n{indent}The LiteLLM team <br />" if signature is None else signature


def render_budget_email(webhook_event: WebhookEvent, signature: str | None = None) -> tuple[str, str]:
    """Returns the (subject, html) of a budget alert email, signed off with `signature` when one is given."""
    configured_logo: Final = os.getenv("SMTP_SENDER_LOGO", os.getenv("EMAIL_LOGO_URL"))
    configured_support: Final = os.getenv("EMAIL_SUPPORT_CONTACT")
    email_logo_url: Final = LITELLM_LOGO_URL if configured_logo is None else configured_logo
    email_support_contact: Final = LITELLM_SUPPORT_CONTACT if configured_support is None else configured_support
    max_budget: Final = webhook_event.max_budget
    if webhook_event.event_group == Litellm_EntityType.TEAM:
        team_alias: Final = webhook_event.team_alias
        return (
            f"LiteLLM {webhook_event.event_message} for Team {team_alias}",
            f"""
    <img src="{email_logo_url}" alt="LiteLLM Logo" width="150" height="50" /> <br/><br/><br/>

    Budget Crossed for Team <b> {team_alias} </b> <br/> <br/>

    Your Teams LLM API usage has crossed it's <b> budget of ${max_budget} </b>, current spend is <b>${webhook_event.spend}</b><br /> <br />

    API requests will be rejected until either (a) you increase your budget or (b) your budget gets reset <br /> <br />

    If you have any questions, please send an email to {email_support_contact} <br /> <br />

    {_sign_off(signature, "    ")}
    """,
        )
    if webhook_event.event != "budget_crossed":
        return f"LiteLLM: {webhook_event.event_message}", "Alert from LiteLLM Server"
    return (
        f"LiteLLM: {webhook_event.event_message}",
        f"""
            <img src="{email_logo_url}" alt="LiteLLM Logo" width="150" height="50" />

            <p> Hi {webhook_event.user_id}, <br/>

            Your LLM API usage this month has reached your account's <b> monthly budget of ${max_budget} </b> <br /> <br />

            API requests will be rejected until either (a) you increase your monthly budget or (b) your monthly usage resets at the beginning of the next calendar month. <br /> <br />

            If you have any questions, please send an email to {email_support_contact} <br /> <br />

            {_sign_off(signature, "            ")}
            """,
    )
