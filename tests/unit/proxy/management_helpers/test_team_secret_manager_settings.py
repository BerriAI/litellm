import functools
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Final

import pytest

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.proxy._types import (
    LiteLLM_OrganizationTableWithMembers,
    LiteLLM_TeamTable,
    NewTeamRequest,
    UpdateTeamRequest,
)
from litellm.proxy.management_helpers.team_secret_manager_settings import (
    adds_masked_secrets,
    organization_without_team_secrets,
    team_request_with_stored_secrets,
    team_without_secrets,
)

ACCESS_KEY_ID: Final = "stored-access-key-id"
SECRET_ACCESS_KEY: Final = "stored-secret-access-key"
STORED_SETTINGS: Final = {
    "aws_access_key_id": ACCESS_KEY_ID,
    "aws_secret_access_key": SECRET_ACCESS_KEY,
    "aws_session_token": None,
    "aws_web_identity_token": "",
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
            "aws_web_identity_token": "",
            "aws_region_name": "us-gov-west-1",
            "aws_assume_role": {"aws_role_name": "team-role", "aws_web_identity_token": "***REDACTED***"},
            "secret_manager_settings": "***REDACTED***",
            "headers": [{"name": "x-team"}, {"name": "x-auth", "client_secret": "***REDACTED***"}],
        },
    }
    assert _metadata(team) == STORED_METADATA


def test_a_credential_that_points_at_where_it_lives_stays_readable() -> None:
    team: Final = LiteLLM_TeamTable(
        team_id="team-1",
        metadata={
            "secret_manager_settings": {
                "aws_secret_access_key": "os.environ/TEAM_A_SECRET",
                "aws_web_identity_token": "oidc/google/https://team-a.example.com",
                "aws_session_token": "token-mentioning-os.environ/TEAM_A_SECRET",
            }
        },
    )

    assert _settings_in_metadata(team_without_secrets(team)) == {
        "aws_secret_access_key": "os.environ/TEAM_A_SECRET",
        "aws_web_identity_token": "oidc/google/https://team-a.example.com",
        "aws_session_token": "***REDACTED***",
    }


def test_settings_stored_as_a_json_string_are_hidden_whole_and_kept_on_an_echoed_save() -> None:
    stored: Final = '{"aws_secret_access_key": "stored-secret-access-key", "aws_region_name": "us-gov-west-1"}'
    team: Final = LiteLLM_TeamTable(team_id="team-1", metadata={"secret_manager_settings": stored})

    shown_settings: Final = _settings_in_metadata(team_without_secrets(team))
    restored: Final = team_request_with_stored_secrets(_request("metadata", shown_settings), team)

    assert shown_settings == "***REDACTED***"
    assert _settings_in_metadata(restored) == stored
    assert not adds_masked_secrets(restored, team)


SESSION_TAGS: Final = [{"Key": "team", "Value": "shared"}, {"Key": "cost_center", "Value": "shared"}]


def _tagged_team() -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(
        team_id="team-1",
        metadata={"secret_manager_settings": {"aws_secret_access_key": SECRET_ACCESS_KEY, "aws_session_tags": SESSION_TAGS}},
    )


def test_session_tags_read_back_as_stored_while_the_credentials_stay_hidden() -> None:
    assert _settings_in_metadata(team_without_secrets(_tagged_team())) == {
        "aws_secret_access_key": "***REDACTED***",
        "aws_session_tags": SESSION_TAGS,
    }


def _with_first_value_changed(tags: list[object]) -> list[object]:
    first: Final = as_str_mapping(tags[0]) or {}
    return [{**first, "Value": "ml"}, *tags[1:]]


@pytest.mark.parametrize(
    "edit",
    [_with_first_value_changed, lambda tags: [*tags, {"Key": "env", "Value": "prod"}], lambda tags: tags[1:]],
    ids=["value_changed", "tag_added", "tag_removed"],
)
def test_a_session_tag_edit_made_on_the_read_saves_with_the_stored_credentials(
    edit: Callable[[list[object]], list[object]],
) -> None:
    shown: Final = as_str_mapping(_settings_in_metadata(team_without_secrets(_tagged_team())))
    shown_tags: Final = (shown or {}).get("aws_session_tags")
    assert shown is not None and isinstance(shown_tags, list)

    restored: Final = team_request_with_stored_secrets(
        _request("metadata", {**shown, "aws_session_tags": edit(shown_tags)}), _tagged_team()
    )

    assert _settings_in_metadata(restored) == {
        "aws_secret_access_key": SECRET_ACCESS_KEY,
        "aws_session_tags": edit(list(SESSION_TAGS)),
    }
    assert not adds_masked_secrets(restored, _tagged_team())


def _nested(depth: int, leaf: dict[str, object]) -> dict[str, object]:
    return functools.reduce(lambda inner, _: {"nested": inner}, range(depth), leaf)


def _at_depth(settings: object, depth: int) -> object:
    return functools.reduce(lambda node, _: (as_str_mapping(node) or {}).get("nested"), range(depth), settings)


def test_settings_nested_past_the_depth_limit_are_hidden_whole_and_restored_on_save() -> None:
    stored_settings: Final = _nested(DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER + 1, {"region": "deep-region"})
    team: Final = LiteLLM_TeamTable(team_id="team-1", metadata={"secret_manager_settings": stored_settings})

    shown_settings: Final = _settings_in_metadata(team_without_secrets(team))
    restored: Final = team_request_with_stored_secrets(
        UpdateTeamRequest(team_id="team-1", secret_manager_settings=shown_settings), team
    )

    assert "deep-region" not in str(shown_settings)
    assert _settings(restored) == stored_settings


def test_settings_sent_deeper_than_python_recursion_allows_are_saved_as_sent() -> None:
    depth: Final = sys.getrecursionlimit() + 100
    team: Final = LiteLLM_TeamTable(team_id="team-1", metadata={"secret_manager_settings": STORED_SETTINGS})

    restored: Final = team_request_with_stored_secrets(
        UpdateTeamRequest(team_id="team-1", secret_manager_settings=_nested(depth, {"region": "sent-region"})), team
    )

    assert _at_depth(_settings(restored), depth) == {"region": "sent-region"}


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

    restored: Final = team_request_with_stored_secrets(
        UpdateTeamRequest.model_validate({"team_id": "team-1", **resent}), _team()
    )

    restored_settings: Final = _settings_in_metadata(restored) if field == "metadata" else _settings(restored)
    assert restored_settings == STORED_SETTINGS
    assert field in restored.model_fields_set


def _shown_settings() -> dict[str, object]:
    shown: Final = as_str_mapping(_settings_in_metadata(team_without_secrets(_team())))
    assert shown is not None
    return dict(shown)


def _request(field: str, settings: object) -> UpdateTeamRequest:
    return UpdateTeamRequest.model_validate(
        {"team_id": "team-1", "metadata": {"secret_manager_settings": settings}}
        if field == "metadata"
        else {"team_id": "team-1", "secret_manager_settings": settings}
    )


def _sent_settings(field: str, request: UpdateTeamRequest) -> object:
    return _settings_in_metadata(request) if field == "metadata" else _settings(request)


@pytest.mark.parametrize(
    "changes",
    [
        {"aws_sts_endpoint": "https://sts.us-gov-west-1.amazonaws.com"},
        {"aws_region_name": "us-gov-east-1"},
        {"aws_secret_access_key": "rotated-secret-access-key"},
    ],
)
@pytest.mark.parametrize("field", ["metadata", "secret_manager_settings"])
def test_masked_values_in_changed_settings_take_the_stored_credentials(changes: dict[str, object], field: str) -> None:
    restored: Final = team_request_with_stored_secrets(_request(field, {**_shown_settings(), **changes}), _team())

    assert _sent_settings(field, restored) == {**STORED_SETTINGS, **changes}


@pytest.mark.parametrize(
    "changes",
    [
        {"vault_token": "***REDACTED***"},
        {"headers": [{"name": "x-team"}, {"name": "x-auth-v2", "client_secret": "***REDACTED***"}]},
    ],
)
@pytest.mark.parametrize("field", ["metadata", "secret_manager_settings"])
def test_a_masked_value_with_no_stored_credential_in_its_place_is_still_flagged(
    changes: dict[str, object], field: str
) -> None:
    restored: Final = team_request_with_stored_secrets(_request(field, {**_shown_settings(), **changes}), _team())

    assert adds_masked_secrets(restored, _team())


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"aws_region_name": "us-gov-east-1"},
        {"headers": [{"name": "x-team"}, {"name": "x-auth", "client_secret": "***REDACTED***"}]},
        {"headers": [{"name": "x-auth", "client_secret": "***REDACTED***"}, {"name": "x-team"}]},
        {"headers": [{"name": "x-team", "value": "v2"}, {"name": "x-auth", "client_secret": "***REDACTED***"}]},
    ],
)
def test_masked_values_with_a_stored_credential_in_their_place_are_not_flagged(changes: dict[str, object]) -> None:
    restored: Final = team_request_with_stored_secrets(
        _request("metadata", {**_shown_settings(), **changes}), _team()
    )

    assert not adds_masked_secrets(restored, _team())


@pytest.mark.parametrize(
    "headers",
    [
        [{"name": "x-team", "value": "v2"}, {"name": "x-auth", "client_secret": "***REDACTED***"}],
        [{"name": "x-auth", "client_secret": "***REDACTED***"}, {"name": "x-team"}, {"name": "x-new"}],
    ],
)
def test_a_list_edit_keeps_the_stored_credentials_of_the_entries_it_left_unchanged(
    headers: list[dict[str, object]],
) -> None:
    restored: Final = team_request_with_stored_secrets(
        _request("secret_manager_settings", {**_shown_settings(), "headers": headers}), _team()
    )

    restored_headers: Final = (as_str_mapping(_settings(restored)) or {}).get("headers")
    assert {"name": "x-auth", "client_secret": "stored-client-secret"} in (restored_headers or [])
    assert "***REDACTED***" not in str(restored_headers)


def test_a_list_entry_matching_two_stored_entries_gets_neither_credential() -> None:
    stored_headers: Final = [{"name": "x-auth", "client_secret": "first"}, {"name": "x-auth", "client_secret": "second"}]
    team: Final = LiteLLM_TeamTable(team_id="team-1", metadata={"secret_manager_settings": {"headers": stored_headers}})
    masked_entry: Final = {"name": "x-auth", "client_secret": "***REDACTED***"}

    restored: Final = team_request_with_stored_secrets(
        UpdateTeamRequest(
            team_id="team-1", secret_manager_settings={"headers": [masked_entry, masked_entry, {"name": "x-new"}]}
        ),
        team,
    )

    assert adds_masked_secrets(restored, team)


def test_masks_already_stored_on_the_team_do_not_block_a_save() -> None:
    stored_settings: Final = {"aws_secret_access_key": "***REDACTED***", "aws_region_name": "us-gov-west-1"}
    team: Final = LiteLLM_TeamTable(team_id="team-1", metadata={"secret_manager_settings": stored_settings})
    shown_settings: Final = _settings_in_metadata(team_without_secrets(team))

    region_change: Final = team_request_with_stored_secrets(
        UpdateTeamRequest(
            team_id="team-1",
            secret_manager_settings={**(as_str_mapping(shown_settings) or {}), "aws_region_name": "us-gov-east-1"},
        ),
        team,
    )
    added_mask: Final = team_request_with_stored_secrets(
        UpdateTeamRequest(
            team_id="team-1",
            secret_manager_settings={**(as_str_mapping(shown_settings) or {}), "vault_token": "***REDACTED***"},
        ),
        team,
    )

    assert not adds_masked_secrets(region_change, team)
    assert adds_masked_secrets(added_mask, team)


@pytest.mark.parametrize(
    ("settings", "flagged"),
    [
        ({"aws_secret_access_key": "***REDACTED***", "aws_region_name": "us-gov-west-1"}, True),
        ("***REDACTED***", True),
        ({"headers": [{"name": "x-auth", "client_secret": "***REDACTED***"}]}, True),
        ({"aws_secret_access_key": "new-secret", "aws_region_name": "us-gov-west-1"}, False),
    ],
)
def test_a_new_team_is_flagged_for_any_masked_value(settings: object, flagged: bool) -> None:
    assert adds_masked_secrets(NewTeamRequest(metadata={"secret_manager_settings": settings}), None) is flagged


def test_changed_settings_sent_with_every_credential_are_stored_as_sent() -> None:
    sent: Final = {
        "aws_access_key_id": "rotated-access-key-id",
        "aws_secret_access_key": "rotated-secret-access-key",
        "aws_region_name": "us-gov-east-1",
    }

    restored: Final = team_request_with_stored_secrets(
        UpdateTeamRequest(team_id="team-1", secret_manager_settings=sent), _team()
    )

    assert _settings(restored) == sent


def test_an_update_without_secret_manager_settings_is_left_alone() -> None:
    request: Final = UpdateTeamRequest(team_id="team-1", metadata={"team_purpose": "support"})

    restored: Final = team_request_with_stored_secrets(request, _team())

    assert _metadata(restored) == {"team_purpose": "support"}
    assert _settings(restored) is None
    assert restored.model_fields_set == request.model_fields_set
