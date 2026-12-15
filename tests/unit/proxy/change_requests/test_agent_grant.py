from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock

import pytest

from litellm.proxy._types import LiteLLM_ObjectPermissionTable
from litellm.proxy.agent_endpoints.agent_registry import AgentDeploy
from litellm.proxy.change_requests.agent_grant import grant_agent_to_restricted_team, team_restricts_agents
from litellm.proxy.change_requests.types import Refusal


def test_a_positional_deploy_note_does_not_grant_a_team_access() -> None:
    decided_at: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert AgentDeploy("proposal", "test-note") == AgentDeploy("proposal", note="test-note")
    assert AgentDeploy("proposal", "test-note", decided_at) == AgentDeploy(
        "proposal", note="test-note", decided_at=decided_at, grant_team_id=None
    )


@pytest.mark.parametrize(
    ("agents", "agent_access_groups", "access_group_ids", "restricts"),
    [
        (None, None, None, False),
        ([], [], [], False),
        (["agent-a"], None, None, True),
        (None, ["group-a"], None, True),
        (None, None, ["access-group-a"], True),
        ([], [], ["access-group-a"], True),
    ],
)
def test_a_team_restricts_agents_when_it_declares_agents_or_agent_groups_or_has_access_groups(
    agents: Sequence[str] | None,
    agent_access_groups: Sequence[str] | None,
    access_group_ids: Sequence[str] | None,
    restricts: bool,
) -> None:
    permission: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="permission-1",
        agents=None if agents is None else list(agents),
        agent_access_groups=None if agent_access_groups is None else list(agent_access_groups),
    )
    assert team_restricts_agents(permission, access_group_ids) is restricts


def test_a_team_without_an_object_permission_restricts_agents_only_through_access_groups() -> None:
    assert team_restricts_agents(None, None) is False
    assert team_restricts_agents(None, ["access-group-a"]) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("locked", "reviewer", "expected"),
    [
        (False, None, Refusal(status_code=400, detail="Team t no longer exists")),
        (True, None, Refusal(status_code=400, detail="Team t no longer exists")),
        (False, "ben", Refusal(status_code=403, detail="The reviewer no longer administers the proposing team")),
    ],
)
async def test_a_missing_team_or_reviewer_returns_a_refusal(
    locked: bool, reviewer: str | None, expected: Refusal
) -> None:
    update: Final = AsyncMock()
    tx: Final = AsyncMock(
        query_raw=AsyncMock(return_value=[1] if locked else []),
        litellm_teamtable=AsyncMock(find_unique=AsyncMock(return_value=None), update=update),
        litellm_objectpermissiontable=AsyncMock(update=update),
    )
    assert await grant_agent_to_restricted_team(tx, "t", "a", "p", reviewer) == expected
    update.assert_not_awaited()
