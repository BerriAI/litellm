from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import pytest

from litellm.integrations.email_alerting import get_all_team_member_emails, render_budget_email
from litellm.proxy import proxy_server
from litellm.proxy._types import CallInfo, Litellm_EntityType, WebhookEvent


@pytest.mark.asyncio
async def test_team_member_emails_are_the_set_emails_of_the_members_with_a_user_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    team: Final = SimpleNamespace(
        members_with_roles=[{"user_id": "u-1", "role": "admin"}, {"role": "user"}, {"user_id": "u-2", "role": "user"}]
    )
    query_raw: Final = AsyncMock(
        return_value=[{"user_email": "a@example.com"}, {"user_email": None}, {}, {"user_email": "b@example.com"}]
    )
    prisma_client: Final = SimpleNamespace(
        db=SimpleNamespace(
            litellm_teamtable=SimpleNamespace(find_unique=AsyncMock(return_value=team)),
            query_raw=query_raw,
        )
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)

    emails: Final = await get_all_team_member_emails("team-1")

    assert emails == ("a@example.com", "b@example.com")
    assert query_raw.await_args is not None
    assert query_raw.await_args.args[1] == ["u-1", "u-2"]


@pytest.mark.parametrize("event", ["threshold_crossed", "budget_crossed"])
def test_team_budget_emails_name_the_team_spend_and_budget_at_every_stage(event: str) -> None:
    team: Final = CallInfo(team_alias="eng", spend=0.9, max_budget=1.0, event_group=Litellm_EntityType.TEAM)
    subject, html = render_budget_email(WebhookEvent(**team.model_dump(), event=event, event_message="Team Budget"))
    assert subject == "LiteLLM Team Budget for Team eng"
    assert all(detail in html for detail in ("<b> eng </b>", "budget of $1.0", "<b>$0.9</b>"))


_BUDGET_EVENTS: Final = (
    CallInfo(team_alias="eng", spend=2.0, max_budget=1.0, event_group=Litellm_EntityType.TEAM),
    CallInfo(user_id="owner", spend=2.0, max_budget=1.0, event_group=Litellm_EntityType.USER),
)
_DEFAULT_SIGN_OFF: Final = ("Best, <br />", "The LiteLLM team <br />")
_SUPPORT_LINE: Final = "please send an email to support@berri.ai <br /> <br />"


@pytest.mark.parametrize("info", _BUDGET_EVENTS, ids=("team", "user"))
@pytest.mark.parametrize("signature", ["<p>Regards,<br/>Platform Operations</p>", ""], ids=("custom", "empty"))
def test_budget_emails_end_with_the_given_signature_in_place_of_the_default_sign_off(
    info: CallInfo, signature: str
) -> None:
    _, html = render_budget_email(
        WebhookEvent(**info.model_dump(), event="budget_crossed", event_message="Budget"), signature
    )
    assert html.rstrip().endswith(signature or _SUPPORT_LINE)
    assert not any(line in html for line in _DEFAULT_SIGN_OFF)


@pytest.mark.parametrize("info", _BUDGET_EVENTS, ids=("team", "user"))
def test_budget_emails_without_a_signature_keep_the_default_sign_off(info: CallInfo) -> None:
    _, html = render_budget_email(WebhookEvent(**info.model_dump(), event="budget_crossed", event_message="Budget"))
    assert html.rstrip().endswith("The LiteLLM team <br />")
    assert all(line in html for line in _DEFAULT_SIGN_OFF)
