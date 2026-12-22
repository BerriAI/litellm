from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, cast

import pytest
from fastapi import HTTPException

from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints import team_grant
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.team_grant import MEMBERSHIP_REQUIRED, TeamIdentity, access_of_author

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

_CREATED: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
_CLIENT: Final = cast("PrismaClient", object())


class _BrokenClient:
    @property
    def db(self) -> object:
        raise RuntimeError("bug")


def _team_answers(monkeypatch: pytest.MonkeyPatch, answer: LiteLLM_TeamTable | Exception) -> None:
    async def read(*args: object, **kwargs: object) -> LiteLLM_TeamTable:
        assert kwargs["check_db_only"] is True
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(team_grant, "get_team_object", read)


def _team(created_at: datetime | None = _CREATED) -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(
        team_id="team", created_at=created_at, members_with_roles=[{"user_id": "alice", "role": "user"}]
    )


def _alice(**fields: object) -> UserAPIKeyAuth:
    return UserAPIKeyAuth.model_validate({"user_id": "alice", "team_id": "team", **fields})


async def _answer(auth: UserAPIKeyAuth, team_id: str = "team", *, creating: bool = True) -> TeamIdentity | Refused:
    return await access_of_author(_CLIENT, auth, team_id, "agent", creating=creating)


@pytest.mark.parametrize(
    ("auth", "team_id"),
    [
        (_alice(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY), "team"),
        (_alice(user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY), "team"),
        (_alice(team_id="another"), "team"),
        (_alice(team_id=None), "team"),
        (_alice(user_id=None), "team"),
        (_alice(user_id=""), "team"),
        (_alice(team_id=UI_TEAM_ID), UI_TEAM_ID),
    ],
    ids=["view_only_admin", "view_only_user", "another_team", "no_team", "no_user", "empty_user", "dashboard_team"],
)
@pytest.mark.asyncio
async def test_a_key_that_cannot_speak_for_the_team_is_refused(
    monkeypatch: pytest.MonkeyPatch, auth: UserAPIKeyAuth, team_id: str
) -> None:
    _team_answers(monkeypatch, _team())
    assert await _answer(auth, team_id) == MEMBERSHIP_REQUIRED


@pytest.mark.parametrize(
    "auth",
    [_alice(agent_id="own"), _alice().model_copy(update={"impersonated_by": "service"})],
    ids=["agent_key", "impersonation"],
)
@pytest.mark.asyncio
async def test_an_agent_key_or_an_impersonating_token_is_refused(
    monkeypatch: pytest.MonkeyPatch, auth: UserAPIKeyAuth
) -> None:
    _team_answers(monkeypatch, _team())
    answer: Final = await _answer(auth)
    assert isinstance(answer, Refused) and answer.code == "forbidden"


@pytest.mark.asyncio
async def test_a_member_proposes_a_new_agent_for_their_team_also_from_the_dashboard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _team_answers(monkeypatch, _team())
    assert await _answer(_alice()) == TeamIdentity("team", _CREATED)
    assert await _answer(_alice(team_id=UI_TEAM_ID)) == TeamIdentity("team", _CREATED)


@pytest.mark.parametrize(
    "team",
    [HTTPException(503, "Team policy is unavailable"), _team(created_at=None)],
    ids=["read_failed", "no_creation_time"],
)
@pytest.mark.asyncio
async def test_a_team_that_cannot_be_read_is_refused(
    monkeypatch: pytest.MonkeyPatch, team: LiteLLM_TeamTable | Exception
) -> None:
    _team_answers(monkeypatch, team)
    answer: Final = await _answer(_alice())
    assert isinstance(answer, Refused) and answer.code == "membership_unavailable"


@pytest.mark.asyncio
async def test_a_key_whose_permission_did_not_load_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _team_answers(monkeypatch, _team())
    answer: Final = await _answer(_alice(object_permission_id="key"), creating=False)
    assert isinstance(answer, Refused) and answer.code == "access_unavailable"


@pytest.mark.asyncio
async def test_a_grant_that_cannot_be_read_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unreadable(*args: object, **kwargs: object) -> None:
        raise HTTPException(503, "Agent invocation policy is unavailable")

    _team_answers(monkeypatch, _team())
    monkeypatch.setattr(team_grant, "_call_refusal", unreadable)
    answer: Final = await _answer(_alice(), creating=False)
    assert isinstance(answer, Refused) and answer.code == "access_unavailable"


@pytest.mark.asyncio
async def test_a_bug_while_reading_grants_is_raised_and_allows_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    async def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bug")

    _team_answers(monkeypatch, _team())
    monkeypatch.setattr(team_grant, "_call_refusal", broken)
    with pytest.raises(RuntimeError, match="bug"):
        await _answer(_alice(), creating=False)


@pytest.mark.asyncio
async def test_an_agent_that_cannot_be_read_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _team_answers(monkeypatch, _team())
    client: Final = cast("PrismaClient", _BrokenClient())
    answer: Final = await access_of_author(client, _alice(), "team", "agent", creating=False)
    assert isinstance(answer, Refused) and answer.code == "access_unavailable"
