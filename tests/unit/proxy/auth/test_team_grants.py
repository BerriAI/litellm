from types import SimpleNamespace
from typing import Final

import pytest

from litellm.models.team import LiteLLM_ModelTable, LiteLLM_TeamRebuiltFromToken, LiteLLM_TeamTableCachedObj
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LiteLLM_BudgetTable,
    LiteLLM_ObjectPermissionTable,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_VerificationTokenView,
    Member,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.team_grants import (
    in_loaded_team_organization,
    in_team_organization,
    team_grants,
    team_model_aliases,
    with_organization_fields,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from tests.unit.proxy.rust_auth_stores import (
    FakeOrganizationStore,
    FakeTeamStore,
    RustAuthStores,
    install_rust_auth_stores,
)

TEAM_ID = "team-grants"
USER_ID = "user-in-team"
ALIASES = {"fast": "gpt-4o-mini", "smart": "gpt-4o"}


def _alias_table(model_aliases) -> LiteLLM_ModelTable:
    return LiteLLM_ModelTable(model_aliases=model_aliases, created_by="admin", updated_by="admin")


def _full_team(model_aliases=ALIASES) -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(
        team_id=TEAM_ID,
        team_alias="grants-team",
        tpm_limit=1000,
        rpm_limit=10,
        tpd_limit=200000,
        max_budget=50.0,
        soft_budget=25.0,
        spend=12.5,
        model_max_budget={"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}},
        models=["gpt-4o", "gpt-4o-mini"],
        blocked=True,
        metadata={"tier": "gold"},
        litellm_model_table=_alias_table(model_aliases),
        object_permission_id="op-1",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-1", mcp_servers=["mcp-a"]),
        members_with_roles=[
            Member(user_id="someone-else", role="user"),
            Member(user_id=USER_ID, role="admin"),
        ],
    )


def _membership() -> LiteLLM_TeamMembership:
    return LiteLLM_TeamMembership(
        user_id=USER_ID,
        team_id=TEAM_ID,
        spend=3.25,
        litellm_budget_table=LiteLLM_BudgetTable(tpm_limit=500, rpm_limit=5),
    )


def test_team_grants_cover_every_team_field_the_key_path_gets():
    """Class guard for LIT-5858 and its siblings: every ``team_*`` column the combined-view SQL hands the
    virtual-key path must come out of the projection too, with the team's actual value, so adding a column
    to ``LiteLLM_VerificationTokenView`` without teaching ``team_grants`` fails here instead of in prod."""
    team = _full_team()
    grants = team_grants(team_object=team, team_membership=_membership(), user_id=USER_ID)
    token = UserAPIKeyAuth(team_id=TEAM_ID, **grants)

    view_team_fields = {name for name in LiteLLM_VerificationTokenView.model_fields if name.startswith("team_")}
    assert view_team_fields - {"team_id"} <= set(grants)
    assert all(grants[name] is not None for name in view_team_fields - {"team_id"})

    assert token.team_alias == "grants-team"
    assert token.team_tpm_limit == 1000
    assert token.team_rpm_limit == 10
    assert token.team_tpd_limit == 200000
    assert token.team_max_budget == 50.0
    assert token.team_soft_budget == 25.0
    assert token.team_spend == 12.5
    assert token.team_model_max_budget == {"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}}
    assert token.team_models == ["gpt-4o", "gpt-4o-mini"]
    assert token.team_blocked is True
    assert token.team_metadata == {"tier": "gold"}
    assert token.team_model_aliases == ALIASES
    assert token.team_object_permission_id == "op-1"
    assert token.team_object_permission is not None
    assert token.team_object_permission.mcp_servers == ["mcp-a"]
    assert token.team_member == Member(user_id=USER_ID, role="admin")
    assert token.team_member_spend == 3.25
    assert token.team_member_tpm_limit == 500
    assert token.team_member_rpm_limit == 5


def test_team_grants_without_team_leave_token_defaults():
    token = UserAPIKeyAuth(**team_grants(team_object=None, team_membership=None, user_id=USER_ID))
    assert token == UserAPIKeyAuth()


@pytest.mark.parametrize(
    "stored_aliases",
    [ALIASES, '{"fast": "gpt-4o-mini", "smart": "gpt-4o"}'],
    ids=["json-object", "json-string-as-written-by-team-new"],
)
def test_team_model_aliases_decode_both_storage_shapes(stored_aliases):
    team = _full_team(model_aliases=stored_aliases)
    assert team_model_aliases(team) == ALIASES
    assert team_grants(team_object=team, team_membership=None, user_id=None)["team_model_aliases"] == ALIASES


@pytest.mark.parametrize("stored_aliases", [None, "not json", '["a", "b"]', {"fast": 3}], ids=str)
def test_team_model_aliases_treat_unusable_column_as_no_aliases(stored_aliases):
    team = _full_team(model_aliases=stored_aliases)
    assert team_model_aliases(team) is None
    assert team_grants(team_object=team, team_membership=None, user_id=None)["team_model_aliases"] is None


def test_team_model_aliases_none_without_relation_loaded():
    team = _full_team()
    team.litellm_model_table = None
    assert team_model_aliases(team) is None
    assert team_model_aliases(None) is None


def test_team_member_is_the_callers_row_only():
    team = _full_team()
    assert team_grants(team_object=team, team_membership=None, user_id="someone-else")["team_member"] == Member(
        user_id="someone-else", role="user"
    )
    assert team_grants(team_object=team, team_membership=None, user_id="stranger")["team_member"] is None
    assert team_grants(team_object=team, team_membership=None, user_id=None)["team_member"] is None


def test_membership_limits_absent_without_membership_row():
    grants = team_grants(team_object=_full_team(), team_membership=None, user_id=USER_ID)
    assert grants["team_member_spend"] is None
    assert grants["team_member_tpm_limit"] is None
    assert grants["team_member_rpm_limit"] is None


def _key_in_an_organization(team_id: str | None = TEAM_ID) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        token="hashed",
        team_id=team_id,
        org_id="keys-org",
        organization_alias="Keys",
        organization_metadata={"region": "eu"},
        organization_max_budget=1.0,
        organization_tpm_limit=2,
        organization_rpm_limit=3,
    )


def _organization_fields(key: UserAPIKeyAuth) -> dict[str, object]:
    return {
        name: getattr(key, name) for name in UserAPIKeyAuth.model_fields if name == "org_id" or "organization_" in name
    }


def _in_organization_without_its_fields(org_id: str | None) -> dict[str, object]:
    return _organization_fields(UserAPIKeyAuth(org_id=org_id))


@pytest.mark.parametrize("teams_organization", ["teams-org", None])
def test_a_key_takes_its_teams_organization_and_drops_the_fields_of_its_own(
    monkeypatch: pytest.MonkeyPatch, teams_organization: str | None
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)
    team: Final = LiteLLM_TeamTable(team_id=TEAM_ID, organization_id=teams_organization)

    moved: Final = in_team_organization(_key_in_an_organization(), team)

    assert _organization_fields(moved) == _in_organization_without_its_fields(teams_organization)
    assert (moved.token, moved.team_id) == ("hashed", TEAM_ID)


@pytest.mark.parametrize(
    ("strict", "team"),
    [
        pytest.param(False, LiteLLM_TeamTable(team_id=TEAM_ID, organization_id="teams-org"), id="setting-off"),
        pytest.param(True, LiteLLM_TeamTable(team_id=TEAM_ID, organization_id="keys-org"), id="same-organization"),
        pytest.param(True, LiteLLM_TeamRebuiltFromToken(team_id=TEAM_ID), id="stand-in-for-an-unreadable-team"),
    ],
)
def test_a_key_keeps_its_own_organization_and_its_fields(
    monkeypatch: pytest.MonkeyPatch, strict: bool, team: LiteLLM_TeamTable
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", strict)
    key: Final = _key_in_an_organization()

    assert _organization_fields(in_team_organization(key, team)) == _organization_fields(key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strict", "team_id", "follows"),
    [
        pytest.param(True, TEAM_ID, True, id="readable-team"),
        pytest.param(False, TEAM_ID, False, id="setting-off"),
        pytest.param(True, "unreadable", False, id="unreadable-team"),
        pytest.param(True, "deleted", False, id="team-gone"),
        pytest.param(True, None, False, id="no-team"),
        pytest.param(True, "litellm-dashboard", False, id="dashboard-login-key"),
    ],
)
async def test_a_key_read_without_its_team_loads_the_team_to_take_its_organization(
    monkeypatch: pytest.MonkeyPatch, strict: bool, team_id: str | None, follows: bool
) -> None:
    in_teams_org: Final = {"organization_id": "teams-org"}
    teams: Final = FakeTeamStore(
        rows={
            TEAM_ID: LiteLLM_TeamTableCachedObj(team_id=TEAM_ID, **in_teams_org),
            "litellm-dashboard": LiteLLM_TeamTableCachedObj(team_id="litellm-dashboard", **in_teams_org),
            "unreadable": ConnectionError("could not reach database server"),
        }
    )
    install_rust_auth_stores(monkeypatch, RustAuthStores(team=teams))
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", strict)
    key: Final = _key_in_an_organization(team_id)

    loaded: Final = await in_loaded_team_organization(key)

    assert _organization_fields(loaded) == (
        _in_organization_without_its_fields("teams-org") if follows else _organization_fields(key)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strict", "key", "expected_alias"),
    [
        pytest.param(True, UserAPIKeyAuth(team_id=TEAM_ID, org_id="org"), "Loaded", id="loaded"),
        pytest.param(False, UserAPIKeyAuth(team_id=TEAM_ID, org_id="org"), None, id="setting-off"),
        pytest.param(True, UserAPIKeyAuth(org_id="org"), None, id="no-team"),
        pytest.param(True, UserAPIKeyAuth(team_id="litellm-dashboard", org_id="org"), None, id="dashboard-login-key"),
        pytest.param(True, UserAPIKeyAuth(team_id=TEAM_ID), None, id="no-organization"),
        pytest.param(True, UserAPIKeyAuth(team_id=TEAM_ID, org_id="unreadable"), None, id="unreadable-organization"),
        pytest.param(
            True,
            UserAPIKeyAuth(team_id=TEAM_ID, org_id="org", organization_alias="Its own"),
            "Its own",
            id="already-there",
        ),
    ],
)
async def test_a_team_key_is_given_its_organizations_fields_under_strict_membership(
    monkeypatch: pytest.MonkeyPatch, strict: bool, key: UserAPIKeyAuth, expected_alias: str | None
) -> None:
    organization: Final = {
        "organization_id": "org",
        "organization_alias": "Loaded",
        "budget_id": "b",
        "models": [],
        "created_by": "a",
        "updated_by": "a",
    }
    unreadable: Final = ConnectionError("could not reach database server")
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(organization=FakeOrganizationStore(rows={"org": organization, "unreadable": unreadable})),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", strict)

    filled: Final = await with_organization_fields(key)

    assert (filled.org_id, filled.organization_alias) == (key.org_id, expected_alias)
