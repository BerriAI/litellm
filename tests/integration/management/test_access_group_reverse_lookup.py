from itertools import chain
from typing import Final
from uuid import uuid4

import pytest

from tests.integration._support.client import Gateway, Scenario
from tests.integration._support.database import write_rows


def _team_ids(gateway: Gateway, params: dict[str, str], key: str | None = None) -> tuple[tuple[str, ...], int]:
    response: Final = gateway.request("GET", "/v2/team/list", key=key, params={"page_size": "100", **params})
    assert response.status_code == 200, response.text
    body: Final = response.json()
    return tuple(team["team_id"] for team in body["teams"]), body["total"]


def _key_aliases(gateway: Gateway, params: dict[str, str], key: str | None = None) -> tuple[frozenset[str], int]:
    response: Final = gateway.request(
        "GET", "/key/list", key=key, params={"size": "100", "return_full_object": "true", **params}
    )
    assert response.status_code == 200, response.text
    body: Final = response.json()
    return frozenset(entry["key_alias"] for entry in body["keys"]), body["total_count"]


def test_team_list_returns_only_teams_that_name_the_access_group(gateway: Gateway, scenario: Scenario) -> None:
    group: Final = f"group-{uuid4().hex}"
    only_group: Final = scenario.team(models=[group])
    group_and_model: Final = scenario.team(models=["some-model", group])
    scenario.team(models=[f"{group}-eu"])
    scenario.team(models=[group.upper()])
    scenario.team(models=["all-proxy-models"])
    scenario.team(models=[])

    teams, total = _team_ids(gateway, {"access_group": group})
    assert set(teams) == {only_group, group_and_model}
    assert total == 2
    assert _team_ids(gateway, {"access_group": group, "search": only_group}) == ((only_group,), 1)
    assert _team_ids(gateway, {"access_group": f"missing-{group}"}) == ((), 0)


@pytest.mark.parametrize("sort_by", ("members", "models", "keys_count", "organization_alias", "team_alias"))
@pytest.mark.parametrize("sort_order", ("asc", "desc"))
def test_team_list_sorts_and_pages_within_the_access_group(
    sort_by: str, sort_order: str, gateway: Gateway, scenario: Scenario
) -> None:
    group: Final = f"group-{uuid4().hex}"
    prefix: Final = f"lookup-{uuid4().hex}"
    teams: Final = tuple(
        scenario.team(
            team_id=f"{prefix}-{index}",
            team_alias=f"{prefix}-{index}",
            models=[group, *(f"model-{extra}" for extra in range(index))],
        )
        for index in range(3)
    )
    scenario.team(team_id=f"{prefix}-outside", team_alias=f"{prefix}-outside", models=["some-model"])
    for index, team_id in enumerate(teams):
        for _ in range(index):
            scenario.member(team_id)
            scenario.key(team_id=team_id)

    pages: Final = tuple(
        gateway.request(
            "GET",
            "/v2/team/list",
            params={
                "access_group": group,
                "sort_by": sort_by,
                "sort_order": sort_order,
                "page_size": "2",
                "page": page,
            },
        )
        for page in ("1", "2")
    )
    assert all(page.status_code == 200 for page in pages), [page.text for page in pages]
    returned: Final = tuple(team["team_id"] for team in chain.from_iterable(page.json()["teams"] for page in pages))
    descends: Final = sort_order == "desc" and sort_by != "organization_alias"
    assert returned == (tuple(reversed(teams)) if descends else teams)
    assert [page.json()["total"] for page in pages] == [3, 3]


def test_deleted_team_list_filters_by_access_group(gateway: Gateway) -> None:
    group: Final = f"group-{uuid4().hex}"
    ids: Final = (f"{group}-named", f"{group}-other")
    for team_id, models in zip(ids, ([group], ["some-model"]), strict=True):
        gateway.post("/team/new", {"team_id": team_id, "models": models})
    gateway.post("/team/delete", {"team_ids": list(ids)})

    assert _team_ids(gateway, {"access_group": group}) == ((), 0)
    assert _team_ids(gateway, {"access_group": group, "status": "deleted"}) == ((ids[0],), 1)


@pytest.mark.parametrize("sort_by", ("created_at", "keys_count"))
def test_access_group_never_widens_the_teams_a_member_can_list(
    sort_by: str, gateway: Gateway, scenario: Scenario
) -> None:
    group: Final = f"group-{uuid4().hex}"
    member: Final = scenario.user(user_role="internal_user")
    member_key: Final = scenario.key(user_id=member)
    own: Final = scenario.team(models=[group], members_with_roles=[{"user_id": member, "role": "user"}])
    scenario.team(models=["some-model"], members_with_roles=[{"user_id": member, "role": "user"}])
    scenario.team(models=[group])

    query: Final = {"access_group": group, "sort_by": sort_by}
    unscoped: Final = gateway.request("GET", "/v2/team/list", key=member_key, params=query)
    assert unscoped.status_code == 401, unscoped.text
    assert _team_ids(gateway, {**query, "user_id": member}, member_key) == ((own,), 1)


@pytest.mark.parametrize("sort_by", ("created_at", "keys_count"))
def test_access_group_never_widens_the_teams_an_org_admin_can_list(
    sort_by: str, gateway: Gateway, scenario: Scenario
) -> None:
    group: Final = f"group-{uuid4().hex}"
    admin: Final = scenario.user(user_role="internal_user")
    budget: Final = scenario.budget(max_budget=10)
    managed, managed_other_model, outside = (
        scenario.team(models=models) for models in ([group], ["some-model"], [group])
    )
    organizations: Final = {f"{group}-managed": (managed, managed_other_model), f"{group}-outside": (outside,)}
    try:
        for organization_id, teams in organizations.items():
            write_rows(
                'INSERT INTO "LiteLLM_OrganizationTable" '
                "(organization_id, organization_alias, budget_id, created_by, updated_by, updated_at) "
                "VALUES (%s, %s, %s, 'lookup-test', 'lookup-test', NOW())",
                (organization_id, organization_id, budget),
            )
            for team_id in teams:
                write_rows(
                    'UPDATE "LiteLLM_TeamTable" SET organization_id = %s WHERE team_id = %s', (organization_id, team_id)
                )
        write_rows(
            'INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id, user_role) '
            "VALUES (%s, %s, 'org_admin')",
            (admin, f"{group}-managed"),
        )
        admin_key: Final = scenario.key(user_id=admin)
        assert _team_ids(gateway, {"access_group": group, "sort_by": sort_by}, admin_key) == ((managed,), 1)
    finally:
        for organization_id, teams in organizations.items():
            for team_id in teams:
                write_rows('UPDATE "LiteLLM_TeamTable" SET organization_id = NULL WHERE team_id = %s', (team_id,))
            write_rows('DELETE FROM "LiteLLM_OrganizationMembership" WHERE organization_id = %s', (organization_id,))
            write_rows('DELETE FROM "LiteLLM_OrganizationTable" WHERE organization_id = %s', (organization_id,))


def test_key_list_returns_only_keys_that_name_the_access_group(gateway: Gateway, scenario: Scenario) -> None:
    group: Final = f"group-{uuid4().hex}"
    team: Final = scenario.team(models=[group])
    aliases: Final = {
        name: f"{name}-{uuid4().hex}" for name in ("direct", "mixed", "similar", "all-team-models", "empty")
    }
    scenario.key(key_alias=aliases["direct"], models=[group])
    scenario.key(key_alias=aliases["mixed"], models=["some-model", group])
    scenario.key(key_alias=aliases["similar"], models=[f"{group}-eu"])
    scenario.key(key_alias=aliases["all-team-models"], models=["all-team-models"], team_id=team)
    scenario.key(key_alias=aliases["empty"], models=[], team_id=team)

    assert _key_aliases(gateway, {"access_group": group}) == (frozenset({aliases["direct"], aliases["mixed"]}), 2)
    assert _key_aliases(gateway, {"access_group": group, "key_alias": aliases["mixed"]}) == (
        frozenset({aliases["mixed"]}),
        1,
    )
    assert _key_aliases(gateway, {"access_group": f"missing-{group}"}) == (frozenset(), 0)


def test_access_group_never_widens_the_keys_a_caller_can_list(gateway: Gateway, scenario: Scenario) -> None:
    group: Final = f"group-{uuid4().hex}"
    admin: Final = scenario.user(user_role="internal_user")
    member: Final = scenario.user(user_role="internal_user")
    team: Final = scenario.team(
        models=[group, "some-model"],
        members_with_roles=[{"user_id": admin, "role": "admin"}, {"user_id": member, "role": "user"}],
    )
    aliases: Final = {name: f"{name}-{uuid4().hex}" for name in ("admin", "member", "other-model", "outsider")}
    admin_key: Final = scenario.key(key_alias=aliases["admin"], user_id=admin, models=[group])
    member_key: Final = scenario.key(key_alias=aliases["member"], user_id=member, team_id=team, models=[group])
    scenario.key(key_alias=aliases["other-model"], user_id=member, team_id=team, models=["some-model"])
    scenario.key(key_alias=aliases["outsider"], models=[group])

    query: Final = {"access_group": group, "include_team_keys": "true"}
    assert _key_aliases(gateway, query, member_key) == (frozenset({aliases["member"]}), 1)
    assert _key_aliases(gateway, query, admin_key) == (frozenset({aliases["admin"], aliases["member"]}), 2)


def test_deleted_key_list_filters_by_access_group(gateway: Gateway) -> None:
    group: Final = f"group-{uuid4().hex}"
    named: Final = f"named-{group}"
    tokens: Final = [
        gateway.post("/key/generate", {"key_alias": alias, "models": models})["key"]
        for alias, models in ((named, [group]), (f"other-{group}", ["some-model"]))
    ]
    gateway.post("/key/delete", {"keys": tokens})

    assert _key_aliases(gateway, {"access_group": group}) == (frozenset(), 0)
    assert _key_aliases(gateway, {"access_group": group, "status": "deleted"}) == (frozenset({named}), 1)


def test_key_list_sorted_by_owner_stays_within_the_access_group(gateway: Gateway, scenario: Scenario) -> None:
    group: Final = f"group-{uuid4().hex}"
    owned: Final = f"owned-{group}"
    ownerless: Final = f"ownerless-{group}"
    team: Final = scenario.team(models=[group, "some-model"])
    scenario.key(key_alias=owned, user_id=scenario.user(), models=[group])
    created: Final = gateway.post(
        "/key/service-account/generate", {"key_alias": ownerless, "team_id": team, "models": [group]}
    )
    scenario.cleanups.callback(scenario.delete_key, str(created["key"]))
    scenario.key(key_alias=f"outside-{group}", models=["some-model"])

    pages: Final = tuple(
        gateway.get(
            "/key/list",
            {"access_group": group, "sort_by": "user_id", "return_full_object": "true", "size": "1", "page": page},
        )
        for page in ("1", "2", "3")
    )
    assert [[entry["key_alias"] for entry in page["keys"]] for page in pages] == [[owned], [ownerless], []]
    assert [page["total_count"] for page in pages] == [2, 2, 2]
