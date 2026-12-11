from collections.abc import Sequence
from typing import Final

import pytest

from litellm.proxy._types import LiteLLM_ObjectPermissionTable
from litellm.proxy.change_requests.agent_grant import team_restricts_agents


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
