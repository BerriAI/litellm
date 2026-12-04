from typing import Final

import pytest

from litellm.integrations.SlackAlerting.budget_alert_types import (
    OrganizationBudgetAlert,
    ProjectBudgetAlert,
    SoftBudgetAlert,
    TeamBudgetAlert,
    TokenBudgetAlert,
    UserBudgetAlert,
)
from litellm.proxy._types import CallInfo, Litellm_EntityType


@pytest.mark.parametrize("alert", (ProjectBudgetAlert(), SoftBudgetAlert()))
@pytest.mark.parametrize("project", ("project-a", "project-b"))
@pytest.mark.parametrize("token", ("key-a", "key-b", None))
def test_project_alert_id(alert: ProjectBudgetAlert | SoftBudgetAlert, project: str, token: str | None) -> None:
    assert (
        alert.get_id(CallInfo(spend=10, token=token, project_id=project, event_group=Litellm_EntityType.PROJECT))
        == f"project:{project}"
    )


class TestSoftBudgetAlert:
    def test_get_id_with_token(self):
        """Test that get_id returns user_info.token when token is provided"""
        token_value = "test_token_123"
        alert = SoftBudgetAlert()
        user_info = CallInfo(
            spend=120.0,
            token=token_value,
            event_group=Litellm_EntityType.KEY,
        )

        result = alert.get_id(user_info)
        assert result == token_value

    def test_get_id_without_token(self):
        """Test that get_id returns 'default_id' when token is None"""
        alert = SoftBudgetAlert()
        user_info = CallInfo(
            spend=100.0,
            token=None,
            event_group=Litellm_EntityType.KEY,
        )

        result = alert.get_id(user_info)
        assert result == "default_id"

    def test_get_id_returns_team_id_for_team_event_group(self):
        """Team soft budget alerts dedupe by team, not by the calling key's token"""
        alert = SoftBudgetAlert()
        user_info = CallInfo(
            spend=120.0,
            token="test_token_123",
            team_id="team_456",
            event_group=Litellm_EntityType.TEAM,
        )

        result = alert.get_id(user_info)
        assert result == "team:team_456"

    @pytest.mark.parametrize(
        ("team_id", "colliding"),
        [
            ("tag:shared", CallInfo(spend=1.0, tag="shared", event_group=Litellm_EntityType.TAG)),
            (
                "model_access_group:shared",
                CallInfo(spend=1.0, model_access_group="shared", event_group=Litellm_EntityType.MODEL_ACCESS_GROUP),
            ),
            ("project:shared", CallInfo(spend=1.0, project_id="shared", event_group=Litellm_EntityType.PROJECT)),
        ],
    )
    def test_get_id_keeps_team_apart_from_same_named_entity(self, team_id: str, colliding: CallInfo) -> None:
        alert: Final = SoftBudgetAlert()
        team: Final = CallInfo(spend=1.0, team_id=team_id, event_group=Litellm_EntityType.TEAM)

        assert alert.get_id(team) != alert.get_id(colliding)

    def test_team_over_max_budget_dedupes_soft_and_max_alerts_on_one_id(self) -> None:
        team: Final = CallInfo(
            spend=12.0, max_budget=10.0, soft_budget=5.0, team_id="team_456", event_group=Litellm_EntityType.TEAM
        )

        assert SoftBudgetAlert().get_id(team) == TeamBudgetAlert().get_id(team)

    @pytest.mark.parametrize("entity_id", ["shared", "team:shared", "user:shared", "organization:shared"])
    def test_max_budget_ids_keep_team_user_and_organization_apart(self, entity_id: str) -> None:
        team: Final = TeamBudgetAlert().get_id(
            CallInfo(spend=1.0, team_id="shared", event_group=Litellm_EntityType.TEAM)
        )
        same_name_team: Final = TeamBudgetAlert().get_id(
            CallInfo(spend=1.0, team_id=entity_id, event_group=Litellm_EntityType.TEAM)
        )
        user: Final = UserBudgetAlert().get_id(
            CallInfo(spend=1.0, user_id=entity_id, event_group=Litellm_EntityType.USER)
        )
        organization: Final = OrganizationBudgetAlert().get_id(
            CallInfo(spend=1.0, organization_id=entity_id, event_group=Litellm_EntityType.ORGANIZATION)
        )

        assert len({team, same_name_team, user, organization}) == (3 if entity_id == "shared" else 4)

    def test_get_id_returns_default_id_for_team_event_group_without_team_id(self):
        alert = SoftBudgetAlert()
        user_info = CallInfo(
            spend=120.0,
            token="test_token_123",
            team_id=None,
            event_group=Litellm_EntityType.TEAM,
        )

        result = alert.get_id(user_info)
        assert result == "default_id"

    def test_get_id_with_empty_token(self):
        """Test that get_id returns 'default_id' when token is empty string"""
        alert = SoftBudgetAlert()
        user_info = CallInfo(
            spend=100.0,
            token="",
            event_group=Litellm_EntityType.KEY,
        )

        result = alert.get_id(user_info)
        assert result == "default_id"


class TestTokenBudgetAlert:
    def test_get_id_dedupes_team_member_alerts_per_member_and_team(self):
        alert = TokenBudgetAlert()
        team_a = CallInfo(
            spend=8.0, max_budget=10.0, user_id="member_1", team_id="team_a", event_group=Litellm_EntityType.TEAM_MEMBER
        )
        team_b = CallInfo(
            spend=8.0, max_budget=10.0, user_id="member_1", team_id="team_b", event_group=Litellm_EntityType.TEAM_MEMBER
        )

        assert alert.get_id(team_a) == "team_member:member_1:team_a"
        assert alert.get_id(team_b) == "team_member:member_1:team_b"

    def test_get_id_uses_token_for_key_alerts(self):
        alert = TokenBudgetAlert()
        user_info = CallInfo(
            spend=8.0,
            max_budget=10.0,
            token="hashed_key",
            user_id="member_1",
            team_id="team_a",
            event_group=Litellm_EntityType.KEY,
        )

        assert alert.get_id(user_info) == "hashed_key"
        assert alert.get_event_message() == "Key Budget: "
