from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, cast

import pytest
from fastapi import HTTPException

from litellm.proxy._types import UI_TEAM_ID, LiteLLM_ObjectPermissionTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints import team_grant
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.team_grant import MEMBERSHIP_REQUIRED, TeamAccess, access_of_author, check_key

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

_TEAM: Final = {
    "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
    "blocked": False,
    "members_with_roles": [{"user_id": "alice", "role": "user"}],
    "access_group_ids": None,
    "object_permission_id": "permission",
}


class _Rows:
    """The row each query finds, in the order they are read. None finds no row, and an exception is raised."""

    def __init__(self, answers: Sequence[object]) -> None:
        self._answers: Final = iter(answers)

    async def query_raw(self, query: str, *values: object) -> Sequence[object]:
        answer: Final = next(self._answers)
        if isinstance(answer, BaseException):
            raise answer
        return () if answer is None else (answer,)


async def _access(*answers: object) -> TeamAccess | Refused:
    tx: Final = cast("PrismaTransaction", _Rows(answers))
    return await access_of_author(tx, "team", "alice", "agent", creating=False)


def _key(*agents: str, **fields: object) -> UserAPIKeyAuth:
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="p", agents=list(agents))
    return UserAPIKeyAuth(
        team_id="team", object_permission_id="p", object_permission=permission if agents else None, **fields
    )


@pytest.mark.parametrize(
    ("answers", "code"),
    [
        ((asyncio.TimeoutError(),), "membership_unavailable"),
        (({**_TEAM, "created_at": "yesterday"},), "membership_unavailable"),
        ((_TEAM, asyncio.TimeoutError()), "access_unavailable"),
        ((_TEAM, None), "access_unavailable"),
        ((_TEAM, {"agents": 7}), "access_unavailable"),
    ],
    ids=["team_timeout", "team_shape", "permission_timeout", "permission_missing", "permission_shape"],
)
@pytest.mark.asyncio
async def test_access_data_that_cannot_be_read_refuses(answers: tuple[object, ...], code: str) -> None:
    answer: Final = await _access(*answers)
    assert isinstance(answer, Refused) and answer.code == code


@pytest.mark.parametrize("answers", [(RuntimeError("bug"),), (_TEAM, RuntimeError("bug"))], ids=["team", "access"])
@pytest.mark.asyncio
async def test_a_bug_while_reading_access_is_raised_and_grants_nothing(answers: tuple[object, ...]) -> None:
    with pytest.raises(RuntimeError, match="bug"):
        await _access(*answers)


@pytest.mark.parametrize(
    "auth",
    [
        UserAPIKeyAuth(team_id="team", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY),
        UserAPIKeyAuth(team_id="team", user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY),
        UserAPIKeyAuth(team_id="another"),
        UserAPIKeyAuth(),
    ],
    ids=["view_only_admin", "view_only_user", "another_team", "no_team"],
)
@pytest.mark.asyncio
async def test_a_key_that_cannot_speak_for_the_team_is_refused(auth: UserAPIKeyAuth) -> None:
    assert await check_key(auth, "team", None) == MEMBERSHIP_REQUIRED


@pytest.mark.asyncio
async def test_the_dashboard_and_delegated_tokens_may_speak_for_a_team_but_nobody_for_the_dashboard() -> None:
    assert await check_key(UserAPIKeyAuth(team_id=UI_TEAM_ID), "team", None) is None
    delegated: Final = UserAPIKeyAuth().model_copy(update={"impersonated_by": "admin"})
    assert await check_key(delegated, "team", None) is None
    assert await check_key(UserAPIKeyAuth(team_id=UI_TEAM_ID), UI_TEAM_ID, None) == MEMBERSHIP_REQUIRED


@pytest.mark.asyncio
async def test_a_restricted_key_reaches_only_its_agents() -> None:
    assert await check_key(_key("agent"), "team", "agent") is None
    outside: Final = await check_key(_key("agent"), "team", "elsewhere")
    assert isinstance(outside, Refused) and outside.code == "agent_not_allowed"
    assert await check_key(UserAPIKeyAuth(team_id="team"), "team", "elsewhere") is None


@pytest.mark.asyncio
async def test_a_key_whose_permission_did_not_load_reaches_nothing() -> None:
    answer: Final = await check_key(_key(), "team", "agent")
    assert isinstance(answer, Refused) and answer.code == "access_unavailable"


@pytest.mark.asyncio
async def test_a_key_policy_that_cannot_be_read_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unreadable(auth: UserAPIKeyAuth, *, strict: bool) -> None:
        assert strict
        raise HTTPException(503, "Agent invocation policy is unavailable")

    monkeypatch.setattr(AgentRequestHandler, "get_allowed_agents_for_key", unreadable)
    answer: Final = await team_grant.check_key(UserAPIKeyAuth(team_id="team"), "team", "agent")
    assert isinstance(answer, Refused) and answer.code == "access_unavailable"
