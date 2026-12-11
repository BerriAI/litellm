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


def test_user_budget_email_keeps_the_max_budget_body_and_escapes_the_user_id() -> None:
    subject, html = render_budget_email(
        WebhookEvent(
            spend=100,
            max_budget=100,
            user_id='<a href="https://evil.example">click</a>',
            event="budget_crossed",
            event_group=Litellm_EntityType.USER,
            event_message="Budget crossed",
        )
    )

    assert subject == "LiteLLM: Budget crossed"
    assert "monthly budget of $100" in html
    assert "<a href" not in html
    assert "&lt;a href=&quot;https://evil.example&quot;&gt;click&lt;/a&gt;" in html
