from datetime import datetime, timezone
from typing import Final

import pytest

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.proxy._types import LiteLLM_OrganizationTableWithMembers, LiteLLM_TeamTable, UpdateTeamRequest
from litellm.proxy.management_helpers.team_secret_manager_settings import (
    MaskedSecretsInChangedSettings,
    organization_without_team_secrets,
    team_update_with_stored_secrets,
    team_without_secrets,
)

ACCESS_KEY_ID: Final = "AKIAEXAMPLE000000000"
SECRET_ACCESS_KEY: Final = "stored-secret-access-key"
STORED_SETTINGS: Final = {
    "aws_access_key_id": ACCESS_KEY_ID,
    "aws_secret_access_key": SECRET_ACCESS_KEY,
    "aws_session_token": None,
    "aws_region_name": "us-gov-west-1",
    "aws_assume_role": {"aws_role_name": "team-role", "aws_web_identity_token": "stored-identity-token"},
    "secret_manager_settings": {"namespace": "team-ns", "mount": "team-mount"},
    "headers": [{"name": "x-team"}, {"name": "x-auth", "client_secret": "stored-client-secret"}],
}
STORED_METADATA: Final = {"team_purpose": "billing", "secret_manager_settings": STORED_SETTINGS}


def _team() -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(team_id="team-1", metadata=STORED_METADATA)


def _metadata(model: object) -> object:
    return attribute_or_none(model, "metadata")


def _settings(model: object) -> object:
    return attribute_or_none(model, "secret_manager_settings")


def _settings_in_metadata(model: object) -> object:
    return (as_str_mapping(_metadata(model)) or {}).get("secret_manager_settings")


def test_a_team_row_hides_every_credential_and_keeps_the_rest_readable() -> None:
    team: Final = _team()

    shown: Final = team_without_secrets(team)

    assert _metadata(shown) == {
        "team_purpose": "billing",
        "secret_manager_settings": {
            "aws_access_key_id": "***REDACTED***",
            "aws_secret_access_key": "***REDACTED***",
            "aws_session_token": None,
            "aws_region_name": "us-gov-west-1",
            "aws_assume_role": {"aws_role_name": "team-role", "aws_web_identity_token": "***REDACTED***"},
            "secret_manager_settings": "***REDACTED***",
            "headers": [{"name": "x-team"}, {"name": "x-auth", "client_secret": "***REDACTED***"}],
        },
    }
    assert _metadata(team) == STORED_METADATA


def _nested(depth: int, leaf: dict[str, object]) -> dict[str, object]:
    return leaf if depth == 0 else {"nested": _nested(depth - 1, leaf)}


def test_settings_nested_past_the_depth_limit_are_hidden_whole_and_restored_on_save() -> None:
    stored_settings: Final = _nested(DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER + 1, {"region": "deep-region"})
    team: Final = LiteLLM_TeamTable(team_id="team-1", metadata={"secret_manager_settings": stored_settings})

    shown_settings: Final = _settings_in_metadata(team_without_secrets(team))
    restored: Final = team_update_with_stored_secrets(
        UpdateTeamRequest(team_id="team-1", secret_manager_settings=shown_settings), team
    )

    assert "deep-region" not in str(shown_settings)
    assert _settings(restored) == stored_settings


@pytest.mark.parametrize("metadata", [None, {}, {"team_purpose": "billing"}])
def test_a_team_without_secret_manager_settings_comes_back_unchanged(metadata: dict[str, object] | None) -> None:
    team: Final = LiteLLM_TeamTable(team_id="team-1", metadata=metadata)

    assert _metadata(team_without_secrets(team)) == metadata


def test_an_organization_hides_the_credentials_of_each_of_its_teams() -> None:
    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    organization: Final = LiteLLM_OrganizationTableWithMembers(
        organization_id="org-1",
        budget_id="budget-1",
        models=[],
        created_by="admin",
        updated_by="admin",
        created_at=now,
        updated_at=now,
        teams=[_team(), LiteLLM_TeamTable(team_id="team-2")],
    )

    shown: Final = organization_without_team_secrets(organization)

    assert [_metadata(team) for team in shown.teams] == [_metadata(team_without_secrets(_team())), None]
    assert SECRET_ACCESS_KEY not in shown.model_dump_json()


@pytest.mark.parametrize("field", ["metadata", "secret_manager_settings"])
def test_saving_the_settings_a_read_returned_keeps_the_stored_credentials(field: str) -> None:
    shown_settings: Final = _settings_in_metadata(team_without_secrets(_team()))
    resent: Final = (
        {"metadata": {"team_purpose": "billing", "secret_manager_settings": shown_settings}}
        if field == "metadata"
        else {"secret_manager_settings": shown_settings}
    )

    restored: Final = team_update_with_stored_secrets(
        UpdateTeamRequest.model_validate({"team_id": "team-1", **resent}), _team()
    )

    restored_settings: Final = _settings_in_metadata(restored) if field == "metadata" else _settings(restored)
    assert restored_settings == STORED_SETTINGS
    assert isinstance(restored, UpdateTeamRequest)
    assert field in restored.model_fields_set


def _shown_settings() -> dict[str, object]:
    shown: Final = as_str_mapping(_settings_in_metadata(team_without_secrets(_team())))
    assert shown is not None
    return dict(shown)


@pytest.mark.parametrize(
    "changes",
    [
        {"aws_sts_endpoint": "https://sts.example.test"},
        {"aws_region_name": "us-gov-east-1"},
        {"aws_secret_access_key": "rotated-secret-access-key"},
        {"vault_token": "***REDACTED***"},
        {"headers": [{"name": "x-auth", "client_secret": "***REDACTED***"}]},
    ],
)
@pytest.mark.parametrize("field", ["metadata", "secret_manager_settings"])
def test_changed_settings_that_still_hold_a_masked_credential_are_refused(
    changes: dict[str, object], field: str
) -> None:
    sent: Final = {**_shown_settings(), **changes}
    request: Final = UpdateTeamRequest.model_validate(
        {"team_id": "team-1", "metadata": {"secret_manager_settings": sent}}
        if field == "metadata"
        else {"team_id": "team-1", "secret_manager_settings": sent}
    )

    assert isinstance(team_update_with_stored_secrets(request, _team()), MaskedSecretsInChangedSettings)


def test_changed_settings_sent_with_every_credential_are_stored_as_sent() -> None:
    sent: Final = {
        "aws_access_key_id": "AKIAROTATED000000000",
        "aws_secret_access_key": "rotated-secret-access-key",
        "aws_region_name": "us-gov-east-1",
    }

    restored: Final = team_update_with_stored_secrets(
        UpdateTeamRequest(team_id="team-1", secret_manager_settings=sent), _team()
    )

    assert isinstance(restored, UpdateTeamRequest)
    assert _settings(restored) == sent


def test_an_update_without_secret_manager_settings_is_left_alone() -> None:
    request: Final = UpdateTeamRequest(team_id="team-1", metadata={"team_purpose": "support"})

    restored: Final = team_update_with_stored_secrets(request, _team())

    assert _metadata(restored) == {"team_purpose": "support"}
    assert _settings(restored) is None
    assert isinstance(restored, UpdateTeamRequest)
    assert restored.model_fields_set == request.model_fields_set
