import os
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final

import httpx
import psycopg
import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, held, object_value, string_value
from integration._support.database import read_rows, write_rows
from integration._support.process import OwnedProxy, OwnedState, owned_proxy_process
from psycopg import sql
from pydantic import JsonValue

CONCURRENT_CREATES: Final = 8


def _membership_rows(organization_id: str) -> list[dict[str, JsonValue]]:
    return read_rows(
        'SELECT user_id, user_role FROM "LiteLLM_OrganizationMembership" WHERE organization_id = %s',
        (organization_id,),
    )


def _listed(gateway: Gateway, organization_id: str) -> dict[str, JsonValue]:
    response: Final = gateway.request("GET", "/organization/list")
    assert response.status_code == 200, response.text
    entries: Final = response.json()
    assert isinstance(entries, list)
    matches: Final = [entry for entry in entries if entry["organization_id"] == organization_id]
    assert len(matches) == 1, f"{organization_id} listed {len(matches)} times"
    return object_value(matches[0])


def test_concurrent_creates_with_one_alias_each_persist_a_distinct_organization(gateway: Gateway) -> None:
    alias: Final = f"integration-{uuid.uuid4().hex}"

    def create(_: int) -> httpx.Response:
        return gateway.request("POST", "/organization/new", {"organization_alias": alias})

    with ThreadPoolExecutor(max_workers=CONCURRENT_CREATES) as pool:
        responses: Final = tuple(pool.map(create, range(CONCURRENT_CREATES)))
    created: Final = tuple(response.json() for response in responses if response.status_code == 200)
    with gateway.scenario() as scenario:
        for body in created:
            scenario.cleanups.callback(
                scenario.delete_organization, string_value(body["organization_id"]), string_value(body["budget_id"])
            )
        assert [response.status_code for response in responses] == [200] * CONCURRENT_CREATES, [
            response.text for response in responses
        ]
        identities: Final = {string_value(body["organization_id"]) for body in created}
        assert len(identities) == CONCURRENT_CREATES
        rows: Final = read_rows(
            'SELECT organization_id FROM "LiteLLM_OrganizationTable" WHERE organization_alias = %s', (alias,)
        )
        assert {string_value(row["organization_id"]) for row in rows} == identities


def test_list_returns_each_organization_with_its_budget_and_members(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        organization_id: Final = scenario.organization(max_budget=3.5, tpm_limit=120)
        member: Final = scenario.org_member(organization_id, role="internal_user")
        listed: Final = _listed(gateway, organization_id)
        budget: Final = object_value(listed["litellm_budget_table"])
        assert (budget["max_budget"], budget["tpm_limit"]) == (3.5, 120)
        members: Final = listed["members"]
        assert isinstance(members, list)
        assert [(object_value(entry)["user_id"], object_value(entry)["user_role"]) for entry in members] == [
            (member, "internal_user")
        ]


def test_member_role_update_and_removal_persist_and_read_back(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        organization_id: Final = scenario.organization()
        member: Final = scenario.org_member(organization_id, role="internal_user")
        assert _membership_rows(organization_id) == [{"user_id": member, "user_role": "internal_user"}]
        updated: Final = gateway.request(
            "PATCH",
            "/organization/member_update",
            {"organization_id": organization_id, "user_id": member, "role": "org_admin"},
        )
        assert updated.status_code == 200, updated.text
        assert _membership_rows(organization_id) == [{"user_id": member, "user_role": "org_admin"}]
        info_members: Final = gateway.get("/organization/info", {"organization_id": organization_id})["members"]
        assert isinstance(info_members, list)
        assert [object_value(entry)["user_role"] for entry in info_members] == ["org_admin"]
        removed: Final = gateway.request(
            "DELETE", "/organization/member_delete", {"organization_id": organization_id, "user_id": member}
        )
        assert removed.status_code == 200, removed.text
        assert _membership_rows(organization_id) == []
        assert _listed(gateway, organization_id)["members"] == []


def _add_members(
    gateway: Gateway, organization_id: str, member: JsonValue, max_budget: float | None = None
) -> httpx.Response:
    budget: Final = {} if max_budget is None else {"max_budget_in_organization": max_budget}
    return gateway.request(
        "POST", "/organization/member_add", {"organization_id": organization_id, "member": member, **budget}
    )


def _membership_details(organization_id: str) -> list[dict[str, JsonValue]]:
    return read_rows(
        "SELECT m.user_id, m.user_role, m.budget_id, b.max_budget "
        'FROM "LiteLLM_OrganizationMembership" m LEFT JOIN "LiteLLM_BudgetTable" b ON b.budget_id = m.budget_id '
        "WHERE m.organization_id = %s ORDER BY m.user_id",
        (organization_id,),
    )


def _assert_already_member(response: httpx.Response) -> None:
    assert response.status_code == 400, response.text
    error: Final = object_value(response.json()["error"])
    assert (error["type"], error["param"], error["code"]) == (
        "organization_member_already_in_organization",
        "member",
        "400",
    )


@pytest.mark.parametrize("max_budget", (None, 5.0), ids=("without a budget", "with a budget"))
def test_adding_an_existing_member_is_a_400_that_leaves_the_membership_alone(
    gateway: Gateway, max_budget: float | None
) -> None:
    with gateway.scenario() as scenario:
        organization_id: Final = scenario.organization()
        user_id: Final = scenario.user(user_role="internal_user")
        added: Final = _add_members(gateway, organization_id, {"user_id": user_id, "role": "internal_user"}, max_budget)
        assert added.status_code == 200, added.text
        before: Final = _membership_details(organization_id)
        for row in before:
            if row["budget_id"] is not None:
                scenario.cleanups.callback(scenario.delete_budget, string_value(row["budget_id"]))
        assert [(row["user_id"], row["user_role"], row["max_budget"]) for row in before] == [
            (user_id, "internal_user", max_budget)
        ]

        repeated: Final = _add_members(
            gateway,
            organization_id,
            {"user_id": user_id, "role": "org_admin"},
            None if max_budget is None else max_budget * 2,
        )

        _assert_already_member(repeated)
        assert _membership_details(organization_id) == before


def test_a_member_list_stops_at_an_existing_member_and_keeps_those_before_them(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        organization_id: Final = scenario.organization()
        existing: Final = scenario.org_member(organization_id, role="internal_user")
        before: Final = scenario.user(user_role="internal_user")
        after: Final = scenario.user(user_role="internal_user")

        response: Final = _add_members(
            gateway,
            organization_id,
            [{"user_id": user_id, "role": "org_admin"} for user_id in (before, existing, after)],
        )

        _assert_already_member(response)
        assert existing in string_value(object_value(response.json()["error"])["message"])
        roles: Final = {row["user_id"]: row["user_role"] for row in _membership_rows(organization_id)}
        assert roles == {existing: "internal_user", before: "org_admin"}


def test_concurrent_adds_of_one_user_create_one_membership_and_refuse_the_rest(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        organization_id: Final = scenario.organization()
        user_id: Final = scenario.user(user_role="internal_user")

        def add(_: int) -> httpx.Response:
            return _add_members(gateway, organization_id, {"user_id": user_id, "role": "internal_user"})

        with ThreadPoolExecutor(max_workers=CONCURRENT_CREATES) as pool:
            responses: Final = tuple(pool.map(add, range(CONCURRENT_CREATES)))

        refused: Final = tuple(response for response in responses if response.status_code != 200)
        assert len(refused) == CONCURRENT_CREATES - 1, [response.text for response in responses]
        for response in refused:
            _assert_already_member(response)
        assert _membership_rows(organization_id) == [{"user_id": user_id, "user_role": "internal_user"}]


def _observed(upstream: httpx.Client) -> list[dict[str, JsonValue]]:
    response: Final = upstream.get("/__observations")
    response.raise_for_status()
    requests: Final = response.json()["requests"]
    assert isinstance(requests, list)
    return requests


def _chat(proxy: Gateway, model: str, key: str, text: str) -> httpx.Response:
    return proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": text}]},
        key=key,
    )


def _observation(text: str) -> dict[str, JsonValue]:
    return {
        "path": "/v1/chat/completions",
        "authorization": "Bearer integration-provider-key",
        "body": {"messages": [{"role": "user", "content": text}], "model": "gpt-4o-mini"},
        "method": "POST",
        "api_key": "",
    }


def _token_not_found_error() -> dict[str, JsonValue]:
    return {
        "error": {
            "message": "Authentication Error, Invalid API key provided.",
            "type": "token_not_found_in_db",
            "param": "key",
            "code": "401",
        }
    }


def _new_key(gateway: Gateway, **fields: JsonValue) -> str:
    created: Final = gateway.post("/key/generate", fields)
    return string_value(created["key"])


def _key_rows(*hashes: str) -> list[dict[str, JsonValue]]:
    return read_rows(
        'SELECT token FROM "LiteLLM_VerificationToken" WHERE token = ANY(%s)',
        (list(hashes),),
    )


def test_organization_delete_revokes_org_and_team_keys_on_gateway_and_peer(gateway: Gateway, peer: Gateway) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        model: Final = scenario.model()
        created_org: Final = gateway.post(
            "/organization/new", {"organization_alias": f"integration-{uuid.uuid4().hex}"}
        )
        scenario.cleanups.callback(scenario.delete_budget, string_value(created_org["budget_id"]))
        organization_id: Final = string_value(created_org["organization_id"])
        other_organization_id: Final = scenario.organization()
        member: Final = scenario.user()
        membership: Final = gateway.request(
            "POST",
            "/organization/member_add",
            {"organization_id": organization_id, "member": {"role": "internal_user", "user_id": member}},
        )
        assert membership.status_code == 200, membership.text
        assert _membership_rows(organization_id) == [{"user_id": member, "user_role": "internal_user"}]
        team_id: Final = string_value(
            gateway.post(
                "/team/new",
                {"team_alias": f"integration-{uuid.uuid4().hex}", "organization_id": organization_id},
            )["team_id"]
        )
        organization_key: Final = _new_key(gateway, organization_id=organization_id)
        team_key: Final = _new_key(gateway, team_id=team_id)
        other_key: Final = _new_key(gateway, organization_id=other_organization_id)
        warmed_info: Final = peer.request("GET", "/organization/info", params={"organization_id": organization_id})
        assert warmed_info.status_code == 200, warmed_info.text

        assert _observed(upstream) == []
        for proxy in (gateway, peer):
            for key in (organization_key, team_key, other_key):
                text: Final = f"warm {uuid.uuid4().hex}"
                response: Final = _chat(proxy, model, key, text)
                assert response.status_code == 200, response.text
                assert _observed(upstream) == [_observation(text)]
                upstream.delete("/__observations").raise_for_status()

        deleted: Final = gateway.request("DELETE", "/organization/delete", {"organization_ids": [organization_id]})
        assert deleted.status_code == 200, deleted.text

        for key in (organization_key, team_key):
            refused: Final = _chat(gateway, model, key, f"refused {uuid.uuid4().hex}")
            assert refused.status_code == 401, refused.text
            assert refused.json() == _token_not_found_error(), refused.text
        for key in (organization_key, team_key):
            refused_peer: Final = eventually(
                lambda k=key: _chat(peer, model, k, f"refused {uuid.uuid4().hex}"),
                lambda response: response.status_code == 401,
                seconds=10,
            )
            assert refused_peer.json() == _token_not_found_error(), refused_peer.text
        refused_observations: Final = _observed(upstream)
        assert refused_observations == [], refused_observations
        for proxy in (gateway, peer):
            for key in (organization_key, team_key):
                refused_again: Final = _chat(proxy, model, key, f"refused {uuid.uuid4().hex}")
                assert refused_again.status_code == 401, refused_again.text
        assert _observed(upstream) == []

        for proxy in (gateway, peer):
            text: Final = f"served {uuid.uuid4().hex}"
            response: Final = _chat(proxy, model, other_key, text)
            assert response.status_code == 200, response.text
            assert _observed(upstream) == [_observation(text)]
            upstream.delete("/__observations").raise_for_status()

        hashed: Final = tuple(sha256(key.encode()).hexdigest() for key in (organization_key, team_key))
        assert _key_rows(*hashed) == []
        assert read_rows('SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,)) == []
        assert _membership_rows(organization_id) == []
        assert (
            read_rows(
                'SELECT organization_id FROM "LiteLLM_OrganizationTable" WHERE organization_id = %s',
                (organization_id,),
            )
            == []
        )
        info: Final = gateway.request("GET", "/organization/info", params={"organization_id": organization_id})
        assert info.status_code == 404, info.text
        assert info.json() == {"detail": {"error": "Organization not found"}}, info.text
        peer_info: Final = eventually(
            lambda: peer.request("GET", "/organization/info", params={"organization_id": organization_id}),
            lambda response: response.status_code == 404,
            seconds=10,
        )
        assert peer_info.json() == {"detail": {"error": "Organization not found"}}, peer_info.text
        alive: Final = gateway.request("GET", "/organization/info", params={"organization_id": other_organization_id})
        assert alive.status_code == 200, alive.text


def _team_member_ids(team_id: str) -> list[JsonValue]:
    rows: Final = read_rows('SELECT members_with_roles FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,))
    members: Final = rows[0]["members_with_roles"]
    assert isinstance(members, list)
    return [object_value(member)["user_id"] for member in members]


def _user_teams(user_id: str) -> list[JsonValue]:
    teams: Final = read_rows('SELECT teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,))[0]["teams"]
    assert isinstance(teams, list)
    return teams


def _team_membership_rows(user_id: str) -> list[dict[str, JsonValue]]:
    return read_rows('SELECT team_id FROM "LiteLLM_TeamMembership" WHERE user_id = %s ORDER BY team_id', (user_id,))


def test_member_delete_takes_the_user_off_the_organization_teams_on_gateway_and_peer(
    gateway: Gateway, peer: Gateway
) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        model: Final = scenario.model()
        organization_id: Final = scenario.organization()
        member: Final = scenario.org_member(organization_id, role="internal_user")
        organization_team: Final = scenario.team(organization_id=organization_id)
        outside_team: Final = scenario.team()
        for team_id in (organization_team, outside_team):
            added: Final = gateway.request(
                "POST",
                "/team/member_add",
                {"team_id": team_id, "member": {"role": "user", "user_id": member}, "max_budget_in_team": 10},
            )
            assert added.status_code == 200, added.text
        organization_team_key: Final = _new_key(gateway, user_id=member, team_id=organization_team)
        outside_team_key: Final = _new_key(gateway, user_id=member, team_id=outside_team)
        personal_key: Final = _new_key(gateway, user_id=member)
        for proxy in (gateway, peer):
            for key in (organization_team_key, outside_team_key, personal_key):
                warmed: Final = _chat(proxy, model, key, f"warm {uuid.uuid4().hex}")
                assert warmed.status_code == 200, warmed.text
        upstream.delete("/__observations").raise_for_status()

        removed: Final = gateway.request(
            "DELETE", "/organization/member_delete", {"organization_id": organization_id, "user_id": member}
        )
        assert removed.status_code == 200, removed.text

        assert _membership_rows(organization_id) == []
        assert member not in _team_member_ids(organization_team)
        assert member in _team_member_ids(outside_team)
        assert _user_teams(member) == [outside_team]
        assert _team_membership_rows(member) == [{"team_id": outside_team}]
        assert _key_rows(sha256(organization_team_key.encode()).hexdigest()) == []
        for proxy in (gateway, peer):
            refused: Final = eventually(
                lambda p=proxy: _chat(p, model, organization_team_key, f"refused {uuid.uuid4().hex}"),
                lambda response: response.status_code == 401,
                seconds=10,
            )
            assert refused.json() == _token_not_found_error(), refused.text
        upstream.delete("/__observations").raise_for_status()
        for proxy in (gateway, peer):
            refused_again: Final = _chat(proxy, model, organization_team_key, f"refused {uuid.uuid4().hex}")
            assert refused_again.status_code == 401, refused_again.text
        assert _observed(upstream) == []
        for proxy in (gateway, peer):
            for key in (outside_team_key, personal_key):
                text: Final = f"served {uuid.uuid4().hex}"
                served: Final = _chat(proxy, model, key, text)
                assert served.status_code == 200, served.text
                assert _observed(upstream) == [_observation(text)]
                upstream.delete("/__observations").raise_for_status()


def test_org_removal_clears_legacy_team_references(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        member: Final = scenario.org_member(organization, role="internal_user")
        inside: Final = scenario.team(organization_id=organization)
        outside: Final = scenario.team()
        write_rows(
            'UPDATE "LiteLLM_UserTable" SET teams = ARRAY[%s, %s] WHERE user_id = %s',
            (inside, outside, member),
        )

        removed: Final = gateway.request(
            "DELETE", "/organization/member_delete", {"organization_id": organization, "user_id": member}
        )

        assert removed.status_code == 200, removed.text
        assert _user_teams(member) == [outside]


_STRICT_SELF_JOIN_TEAM: Final = f"integration-strict-self-join-{uuid.uuid4().hex}"


def _strict_membership_config(directory: Path) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["general_settings"]["strict_organization_membership"] = True
    config["litellm_settings"]["store_audit_logs"] = True
    config["litellm_settings"]["default_internal_user_params"] = {"available_teams": [_STRICT_SELF_JOIN_TEAM]}
    path: Final = directory / "strict-org-membership.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


_STRICT_GROUP: Final = pytest.mark.xdist_group("strict_org_membership")


@pytest.fixture(scope="module")
def strict_membership_proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[OwnedProxy]:
    """A second proxy with general_settings.strict_organization_membership on, sharing the worker's database."""
    directory: Final = tmp_path_factory.mktemp("strict-org-membership")
    with owned_proxy_process(
        session_gateway,
        directory,
        {},
        config=_strict_membership_config(directory),
        state=OwnedState.SHARED_WITH_WORKER,
    ) as owned:
        yield owned


@pytest.fixture(scope="module")
def strict_membership_gateway(strict_membership_proxy: OwnedProxy) -> Gateway:
    return strict_membership_proxy.gateway


@dataclass(frozen=True, slots=True)
class _OrgTeamActors:
    org_a: str
    org_b: str
    team_in_org_a: str
    org_admin_a_key: str
    team_admin_key: str
    newcomer: str
    member_of_org_b: str


def _seed_org_team_actors(scenario: Scenario) -> _OrgTeamActors:
    """An org-A team whose team admin is not an org member, plus a newcomer and a user who belongs to org B."""
    org_a: Final = scenario.organization()
    org_b: Final = scenario.organization()
    org_admin_a: Final = scenario.org_member(org_a, "org_admin")
    team_in_org_a: Final = scenario.team(organization_id=org_a)
    team_admin: Final = scenario.member(team_in_org_a, role="admin")
    return _OrgTeamActors(
        org_a=org_a,
        org_b=org_b,
        team_in_org_a=team_in_org_a,
        org_admin_a_key=scenario.key(user_id=org_admin_a),
        team_admin_key=scenario.key(user_id=team_admin),
        newcomer=scenario.user(user_role="internal_user"),
        member_of_org_b=scenario.org_member(org_b, "internal_user"),
    )


def _team_membership_user_ids(team_id: str) -> set[str]:
    rows: Final = read_rows('SELECT user_id FROM "LiteLLM_TeamMembership" WHERE team_id = %s', (team_id,))
    return {string_value(row["user_id"]) for row in rows}


def _org_member_ids(organization_id: str) -> set[str]:
    return {string_value(row["user_id"]) for row in _membership_rows(organization_id)}


@_STRICT_GROUP
def test_strict_team_admin_cannot_add_a_non_org_member_to_an_org_team(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": actors.team_in_org_a, "member": {"role": "user", "user_id": actors.newcomer}},
            key=actors.team_admin_key,
        )
        assert response.status_code == 403, response.text
        assert actors.newcomer not in _team_membership_user_ids(actors.team_in_org_a)
        assert actors.newcomer not in _org_member_ids(actors.org_a)


@_STRICT_GROUP
def test_strict_org_admin_add_to_org_team_creates_the_org_membership(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": actors.team_in_org_a, "member": {"role": "user", "user_id": actors.newcomer}},
            key=actors.org_admin_a_key,
        )
        assert response.status_code == 200, response.text
        assert actors.newcomer in _team_membership_user_ids(actors.team_in_org_a)
        created: Final = [row for row in _membership_rows(actors.org_a) if row["user_id"] == actors.newcomer]
        assert created == [{"user_id": actors.newcomer, "user_role": "internal_user"}]


@_STRICT_GROUP
def test_strict_org_admin_cannot_pull_a_user_who_belongs_to_another_org(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        response: Final = strict_membership_gateway.request(
            "POST",
            "/organization/member_add",
            {
                "organization_id": actors.org_a,
                "member": {"role": "internal_user", "user_id": actors.member_of_org_b},
            },
            key=actors.org_admin_a_key,
        )
        assert response.status_code == 403, response.text
        assert "organization you do not administer" in response.text
        assert actors.member_of_org_b not in _org_member_ids(actors.org_a)


@_STRICT_GROUP
def test_strict_flag_off_leaves_team_admin_org_team_add_unchanged(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        response: Final = gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": actors.team_in_org_a, "member": {"role": "user", "user_id": actors.newcomer}},
            key=actors.team_admin_key,
        )
        assert response.status_code == 200, response.text
        assert actors.newcomer in _team_membership_user_ids(actors.team_in_org_a)
        assert actors.newcomer not in _org_member_ids(actors.org_a)


@_STRICT_GROUP
def test_strict_flag_leaves_a_standalone_team_add_working(gateway: Gateway, strict_membership_gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        standalone_team: Final = scenario.team()
        team_admin: Final = scenario.member(standalone_team, role="admin")
        newcomer: Final = scenario.user(user_role="internal_user")
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": standalone_team, "member": {"role": "user", "user_id": newcomer}},
            key=scenario.key(user_id=team_admin),
        )
        assert response.status_code == 200, response.text
        assert newcomer in _team_membership_user_ids(standalone_team)


@_STRICT_GROUP
def test_strict_new_team_in_org_makes_a_listed_member_an_org_member(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        newcomer: Final = scenario.user(user_role="internal_user")
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/new",
            {
                "team_alias": f"integration-{uuid.uuid4().hex}",
                "organization_id": organization,
                "members_with_roles": [{"role": "user", "user_id": newcomer}],
            },
        )
        assert response.status_code == 200, response.text
        team_id: Final = string_value(response.json()["team_id"])
        scenario.cleanups.callback(scenario.delete_team, team_id)
        assert newcomer in _team_membership_user_ids(team_id)
        assert [row for row in _membership_rows(organization) if row["user_id"] == newcomer] == [
            {"user_id": newcomer, "user_role": "internal_user"}
        ]


@_STRICT_GROUP
@pytest.mark.parametrize("deprecated_list", ("admins", "members"))
def test_strict_new_team_in_org_makes_a_user_in_a_deprecated_list_an_org_member(
    gateway: Gateway, strict_membership_gateway: Gateway, deprecated_list: str
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        newcomer: Final = scenario.user(user_role="internal_user")
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/new",
            {
                "team_alias": f"integration-{uuid.uuid4().hex}",
                "organization_id": organization,
                deprecated_list: [newcomer],
            },
        )
        assert response.status_code == 200, response.text
        scenario.cleanups.callback(scenario.delete_team, string_value(response.json()["team_id"]))
        assert [row for row in _membership_rows(organization) if row["user_id"] == newcomer] == [
            {"user_id": newcomer, "user_role": "internal_user"}
        ]


@_STRICT_GROUP
def test_strict_bulk_create_into_an_org_team_adds_the_org_membership(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        user_id: Final = f"integration-{uuid.uuid4().hex}"
        scenario.cleanups.callback(scenario.delete_user, user_id)
        response: Final = strict_membership_gateway.request(
            "POST",
            "/management/v1/users/bulk",
            {"users": [{"user_id": user_id, "user_role": "internal_user", "auto_create_key": False, "teams": [team]}]},
        )
        assert response.status_code == 200, response.text
        result: Final = object_value(response.json()["data"][0])
        assert result["success"] is True, result
        assert user_id in _team_membership_user_ids(team)
        assert user_id in _org_member_ids(organization)


@contextmanager
def _refusing_organization_memberships_for(user_id: str) -> Iterator[None]:
    name: Final = sql.Identifier(f"integration_refuse_org_membership_{uuid.uuid4().hex}")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        _ = connection.execute(
            sql.SQL(
                "CREATE FUNCTION {}() RETURNS trigger LANGUAGE plpgsql AS "
                "$$ BEGIN RAISE EXCEPTION 'integration refused this organization membership'; END $$"
            ).format(name)
        )
        _ = connection.execute(
            sql.SQL(
                'CREATE TRIGGER {} BEFORE INSERT ON "LiteLLM_OrganizationMembership" FOR EACH ROW '
                "WHEN (NEW.user_id = {}) EXECUTE FUNCTION {}()"
            ).format(name, sql.Literal(user_id), name)
        )
        try:
            yield
        finally:
            _ = connection.execute(sql.SQL('DROP TRIGGER {} ON "LiteLLM_OrganizationMembership"').format(name))
            _ = connection.execute(sql.SQL("DROP FUNCTION {}()").format(name))


def _bulk_row(user_id: str, team_id: str, *organization_ids: str) -> dict[str, JsonValue]:
    return {
        "user_id": user_id,
        "user_role": "internal_user",
        "auto_create_key": True,
        "team_id": team_id,
        "organizations": list(organization_ids),
    }


def _bulk_create(gateway: Gateway, *rows: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
    response: Final = gateway.request("POST", "/management/v1/users/bulk", {"users": list(rows)})
    assert response.status_code == 200, response.text
    return [object_value(result) for result in response.json()["data"]]


def _key_teams(user_id: str) -> list[JsonValue]:
    rows: Final = read_rows('SELECT team_id FROM "LiteLLM_VerificationToken" WHERE user_id = %s', (user_id,))
    return [row["team_id"] for row in rows]


def _user_exists(user_id: str) -> bool:
    return read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,)) != []


@_STRICT_GROUP
def test_strict_bulk_create_refuses_only_the_row_that_names_an_unknown_organization(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        team_org: Final = scenario.organization()
        other_org: Final = scenario.organization()
        team: Final = scenario.team(organization_id=team_org)
        refused_user: Final = f"integration-{uuid.uuid4().hex}"
        created_user: Final = f"integration-{uuid.uuid4().hex}"
        unknown_org: Final = f"org-does-not-exist-{uuid.uuid4().hex}"
        for user_id in (refused_user, created_user):
            scenario.cleanups.callback(gateway.request, "POST", "/user/delete", {"user_ids": [user_id]})
        refused, created = _bulk_create(
            strict_membership_gateway,
            _bulk_row(refused_user, team, unknown_org),
            _bulk_row(created_user, team, other_org),
        )
        assert (refused["success"], refused.get("key"), refused.get("error")) == (
            False,
            None,
            f"Organization id={unknown_org} does not exist",
        ), refused
        assert not _user_exists(refused_user)
        assert _key_teams(refused_user) == []
        assert refused_user not in _team_membership_user_ids(team) | _org_member_ids(team_org)
        assert (created["success"], created["teams"], created.get("error")) == (True, [team], None), created
        assert _key_teams(created_user) == [team]
        assert created_user in _team_membership_user_ids(team) & _org_member_ids(team_org) & _org_member_ids(other_org)


@_STRICT_GROUP
def test_strict_bulk_create_saves_no_user_whose_organization_membership_the_database_refuses(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        refused_user: Final = f"integration-{uuid.uuid4().hex}"
        created_user: Final = f"integration-{uuid.uuid4().hex}"
        for user_id in (refused_user, created_user):
            scenario.cleanups.callback(gateway.request, "POST", "/user/delete", {"user_ids": [user_id]})
        with _refusing_organization_memberships_for(refused_user):
            refused, created = _bulk_create(
                strict_membership_gateway, _bulk_row(refused_user, team), _bulk_row(created_user, team)
            )
        assert (refused["success"], refused.get("key")) == (False, None), refused
        assert refused.get("error"), refused
        assert not _user_exists(refused_user)
        assert _key_teams(refused_user) == []
        assert (created["success"], created["teams"], created.get("error")) == (True, [team], None), created
        assert created_user in _team_membership_user_ids(team) & _org_member_ids(organization)
        (resent,) = _bulk_create(strict_membership_gateway, _bulk_row(refused_user, team))
        assert (resent["success"], resent["teams"], resent.get("error")) == (True, [team], None), resent
        assert _key_teams(refused_user) == [team]
        assert refused_user in _team_membership_user_ids(team) & _org_member_ids(organization)


@_STRICT_GROUP
@pytest.mark.parametrize("user_exists", [True, False])
def test_strict_concurrent_adds_of_one_user_to_teams_of_one_org_all_succeed(
    gateway: Gateway, strict_membership_gateway: Gateway, user_exists: bool
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        teams: Final = [scenario.team(organization_id=organization) for _ in range(6)]
        newcomer: Final = scenario.user(user_role="internal_user") if user_exists else f"integration-{uuid.uuid4().hex}"
        if not user_exists:
            scenario.cleanups.callback(scenario.delete_user, newcomer)

        def add(team_id: str) -> httpx.Response:
            return strict_membership_gateway.request(
                "POST", "/team/member_add", {"team_id": team_id, "member": {"role": "user", "user_id": newcomer}}
            )

        with ThreadPoolExecutor(max_workers=len(teams)) as pool:
            responses: Final = list(pool.map(add, teams))

        assert [response.status_code for response in responses] == [200] * len(teams), [r.text for r in responses]
        assert all(newcomer in _team_membership_user_ids(team_id) for team_id in teams)
        assert [row for row in _membership_rows(organization) if row["user_id"] == newcomer] == [
            {"user_id": newcomer, "user_role": "internal_user"}
        ]


@_STRICT_GROUP
def test_strict_refused_member_list_adds_nobody_to_the_organization(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {
                "team_id": actors.team_in_org_a,
                "member": [
                    {"role": "user", "user_id": actors.newcomer},
                    {"role": "user", "user_id": actors.member_of_org_b},
                ],
            },
            key=actors.org_admin_a_key,
        )
        assert response.status_code == 403, response.text
        assert _org_member_ids(actors.org_a).isdisjoint({actors.newcomer, actors.member_of_org_b})
        assert _team_membership_user_ids(actors.team_in_org_a).isdisjoint({actors.newcomer, actors.member_of_org_b})


@_STRICT_GROUP
def test_strict_org_admin_of_both_orgs_can_add_the_other_orgs_member_to_a_team(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        org_a: Final = scenario.organization()
        org_b: Final = scenario.organization()
        admin_of_both: Final = scenario.org_member(org_a, "org_admin")
        gateway.post(
            "/organization/member_add",
            {"organization_id": org_b, "member": {"role": "org_admin", "user_id": admin_of_both}},
        )
        team_in_org_a: Final = scenario.team(organization_id=org_a)
        member_of_org_b: Final = scenario.org_member(org_b, "internal_user")
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": team_in_org_a, "member": {"role": "user", "user_id": member_of_org_b}},
            key=scenario.key(user_id=admin_of_both),
        )
        assert response.status_code == 200, response.text
        assert member_of_org_b in _team_membership_user_ids(team_in_org_a)
        assert member_of_org_b in _org_member_ids(org_a)


@_STRICT_GROUP
def test_strict_self_join_to_an_available_org_team_is_refused(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(team_id=_STRICT_SELF_JOIN_TEAM, organization_id=organization)
        joiner: Final = scenario.user(user_role="internal_user")
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": team, "member": {"role": "user", "user_id": joiner}},
            key=scenario.key(user_id=joiner),
        )
        assert response.status_code == 403, response.text
        assert "not a member of the organization" in response.text
        assert joiner not in _team_membership_user_ids(team)
        assert joiner not in _org_member_ids(organization)


@_STRICT_GROUP
def test_strict_proxy_admin_add_of_a_user_id_that_does_not_exist_creates_both_memberships(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        user_id: Final = f"integration-{uuid.uuid4().hex}"
        scenario.cleanups.callback(scenario.delete_user, user_id)
        response: Final = strict_membership_gateway.request(
            "POST", "/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": user_id}}
        )
        assert response.status_code == 200, response.text
        assert user_id in _team_membership_user_ids(team)
        assert user_id in _org_member_ids(organization)


@_STRICT_GROUP
def test_strict_new_user_with_an_organization_and_its_team_joins_both_and_logs_no_failed_add(
    gateway: Gateway, strict_membership_proxy: OwnedProxy
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        user_id: Final = f"integration-{uuid.uuid4().hex}"
        scenario.cleanups.callback(scenario.delete_user, user_id)
        logged_before: Final = len(strict_membership_proxy.log.read_text(errors="replace"))
        response: Final = strict_membership_proxy.gateway.request(
            "POST",
            "/user/new",
            {"user_id": user_id, "auto_create_key": False, "organizations": [organization], "teams": [team]},
        )
        assert response.status_code == 200, response.text
        assert _membership_rows(organization) == [{"user_id": user_id, "user_role": "internal_user"}]
        assert user_id in _team_membership_user_ids(team)
        logged: Final = strict_membership_proxy.log.read_text(errors="replace")[logged_before:]
        assert "Error adding member to organization" not in logged, logged


@contextmanager
def _holding_team_lock(team_id: str) -> Iterator[Callable[[int], None]]:
    """Holds the team's lock and yields a wait for the given number of requests to queue behind it."""
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        _ = connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (team_id,))
        holder: Final = str(connection.info.backend_pid)

        def _queued() -> int:
            return len(
                read_rows(
                    "SELECT waiting.pid FROM pg_locks held JOIN pg_locks waiting "
                    "USING (locktype, database, classid, objid, objsubid) "
                    "WHERE held.pid = %s::int AND held.locktype = 'advisory' AND held.granted AND NOT waiting.granted",
                    (holder,),
                )
            )

        def _wait_for(requests: int) -> None:
            _ = eventually(_queued, lambda queued: queued == requests)

        yield _wait_for


def _team_organization(team_id: str) -> JsonValue:
    (row,) = read_rows('SELECT organization_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,))
    return row["organization_id"]


@_STRICT_GROUP
def test_strict_member_add_to_a_team_that_moves_before_the_write_is_refused_and_lands_when_sent_again(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        team: Final = actors.team_in_org_a
        add: Final = {"team_id": team, "member": {"role": "user", "user_id": actors.newcomer}}
        with ThreadPoolExecutor(max_workers=2) as pool:
            with _holding_team_lock(team) as wait_for_queued:
                racing: Final = pool.submit(strict_membership_gateway.request, "POST", "/team/member_add", add)
                wait_for_queued(1)
                move: Final = pool.submit(
                    gateway.request, "POST", "/team/update", {"team_id": team, "organization_id": actors.org_b}
                )
                _ = eventually(lambda: _team_organization(team), lambda organization: organization == actors.org_b)
            refused: Final = racing.result()
            assert move.result().status_code == 200, move.result().text
        assert refused.status_code == 409, refused.text
        assert "moved to another organization" in refused.text
        assert actors.newcomer not in _team_membership_user_ids(team)

        again: Final = strict_membership_gateway.request("POST", "/team/member_add", add)
        assert again.status_code == 200, again.text
        assert actors.newcomer in _team_membership_user_ids(team)
        assert actors.newcomer in _org_member_ids(actors.org_b)


@_STRICT_GROUP
def test_strict_team_move_brings_along_somebody_who_joined_after_it_was_checked(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        team: Final = actors.team_in_org_a
        with ThreadPoolExecutor(max_workers=2) as pool:
            with _holding_team_lock(team) as wait_for_queued:
                add: Final = pool.submit(
                    gateway.request,
                    "POST",
                    "/team/member_add",
                    {"team_id": team, "member": {"role": "user", "user_id": actors.newcomer}},
                )
                wait_for_queued(1)
                move: Final = pool.submit(
                    strict_membership_gateway.request,
                    "POST",
                    "/team/update",
                    {"team_id": team, "organization_id": actors.org_b},
                )
                wait_for_queued(2)
            assert add.result().status_code == 200, add.result().text
            assert move.result().status_code == 200, move.result().text
        assert _team_organization(team) == actors.org_b
        assert actors.newcomer in _org_member_ids(actors.org_b)


def _sessions_waiting_for(blocker: int) -> bool:
    return bool(
        read_rows("SELECT pid FROM pg_stat_activity WHERE %s::int = ANY(pg_blocking_pids(pid))", (str(blocker),))
    )


@_STRICT_GROUP
def test_strict_team_update_finishes_while_a_members_organization_spend_is_still_being_saved(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    """The spend ledger updates organization memberships before user rows, which the update has locked by the time it
    adds memberships, so an update that waited here for a member's row would deadlock with it."""
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        member: Final = scenario.org_member(actors.org_a, "org_admin")
        gateway.post(
            "/team/member_add", {"team_id": actors.team_in_org_a, "member": {"role": "user", "user_id": member}}
        )
        with ThreadPoolExecutor(max_workers=1) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as ledger:
            _ = ledger.execute(
                'UPDATE "LiteLLM_OrganizationMembership" SET spend = spend + 1 '
                "WHERE user_id = %s AND organization_id = %s",
                (member, actors.org_a),
            )
            update: Final = pool.submit(
                strict_membership_gateway.request,
                "POST",
                "/team/update",
                {"team_id": actors.team_in_org_a, "organization_id": actors.org_a},
            )
            _ = eventually(
                lambda: update.done() or _sessions_waiting_for(ledger.info.backend_pid),
                lambda settled: settled,
                seconds=60,
            )
            finished_first: Final = update.done()
            ledger.rollback()
        assert finished_first, "the update waited for the member's organization spend"
        assert update.result().status_code == 200, update.result().text
        assert {"user_id": member, "user_role": "org_admin"} in _membership_rows(actors.org_a)


@_STRICT_GROUP
def test_strict_team_move_changes_nothing_when_a_member_cannot_join_the_new_organization(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        members: Final = {scenario.member(actors.team_in_org_a), scenario.member(actors.team_in_org_a)}
        in_org_b: Final = _org_member_ids(actors.org_b)
        move: Final = {"team_id": actors.team_in_org_a, "organization_id": actors.org_b}
        with _refusing_organization_memberships_for(max(members)):
            refused: Final = strict_membership_gateway.request("POST", "/team/update", move)
        assert refused.status_code == 500, refused.text
        assert _team_organization(actors.team_in_org_a) == actors.org_a
        assert _org_member_ids(actors.org_b) == in_org_b

        again: Final = strict_membership_gateway.request("POST", "/team/update", move)
        assert again.status_code == 200, again.text
        assert members <= _org_member_ids(actors.org_b)


@_STRICT_GROUP
def test_strict_team_move_keeps_the_role_a_member_already_has_in_the_new_organization(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        org_admin: Final = scenario.org_member(actors.org_b, "org_admin")
        gateway.post(
            "/team/member_add", {"team_id": actors.team_in_org_a, "member": {"role": "user", "user_id": org_admin}}
        )
        moved: Final = strict_membership_gateway.request(
            "POST", "/team/update", {"team_id": actors.team_in_org_a, "organization_id": actors.org_b}
        )
        assert moved.status_code == 200, moved.text
        assert {"user_id": org_admin, "user_role": "org_admin"} in _membership_rows(actors.org_b)


@_STRICT_GROUP
def test_strict_refused_organization_member_list_adds_nobody(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        response: Final = strict_membership_gateway.request(
            "POST",
            "/organization/member_add",
            {
                "organization_id": actors.org_a,
                "member": [
                    {"role": "internal_user", "user_id": actors.newcomer},
                    {"role": "internal_user", "user_id": actors.member_of_org_b},
                ],
            },
            key=actors.org_admin_a_key,
        )
        assert response.status_code == 403, response.text
        assert "organization you do not administer" in response.text
        assert _org_member_ids(actors.org_a).isdisjoint({actors.newcomer, actors.member_of_org_b})


@_STRICT_GROUP
def test_strict_org_admin_adding_a_member_again_who_is_also_in_another_org_gets_the_already_member_400(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        joined: Final = _add_members(
            gateway, actors.org_a, {"user_id": actors.member_of_org_b, "role": "internal_user"}
        )
        assert joined.status_code == 200, joined.text
        before: Final = _membership_details(actors.org_a)
        response: Final = strict_membership_gateway.request(
            "POST",
            "/organization/member_add",
            {"organization_id": actors.org_a, "member": {"role": "org_admin", "user_id": actors.member_of_org_b}},
            key=actors.org_admin_a_key,
        )
        _assert_already_member(response)
        assert _membership_details(actors.org_a) == before


@_STRICT_GROUP
def test_strict_team_add_naming_one_new_email_twice_adds_one_user(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": team, "member": [{"role": "user", "user_email": email}, {"role": "user", "user_email": email}]},
        )
        users: Final = read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_email = %s', (email,))
        for row in users:
            scenario.cleanups.callback(scenario.delete_user, string_value(row["user_id"]))
        assert response.status_code == 200, response.text
        assert len(users) == 1, users
        assert string_value(users[0]["user_id"]) in _org_member_ids(organization)
        assert string_value(users[0]["user_id"]) in _team_membership_user_ids(team)


@_STRICT_GROUP
@pytest.mark.parametrize("second_entry", ["other_letter_case", "with_a_user_id"])
def test_strict_team_add_listing_one_new_email_two_ways_is_refused_before_any_write(
    gateway: Gateway, strict_membership_gateway: Gateway, second_entry: str
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        second: Final[dict[str, JsonValue]] = (
            {"role": "user", "user_email": email.upper()}
            if second_entry == "other_letter_case"
            else {"role": "user", "user_id": f"integration-{uuid.uuid4().hex}", "user_email": email}
        )
        response: Final = strict_membership_gateway.request(
            "POST", "/team/member_add", {"team_id": team, "member": [{"role": "user", "user_email": email}, second]}
        )
        users: Final = read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE lower(user_email) = %s', (email,))
        for row in users:
            scenario.cleanups.callback(scenario.delete_user, string_value(row["user_id"]))
        assert response.status_code == 400, response.text
        assert "listed more than once by email" in response.text
        assert users == []
        assert _org_member_ids(organization) == set()


@_STRICT_GROUP
def test_strict_team_admin_list_naming_a_current_member_outside_the_org_adds_the_org_member(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        current_member: Final = scenario.member(actors.team_in_org_a)
        org_member: Final = scenario.org_member(actors.org_a, "internal_user")
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {
                "team_id": actors.team_in_org_a,
                "member": [{"role": "user", "user_id": current_member}, {"role": "user", "user_id": org_member}],
            },
            key=actors.team_admin_key,
        )
        assert response.status_code == 200, response.text
        assert org_member in _team_membership_user_ids(actors.team_in_org_a)
        assert current_member not in _org_member_ids(actors.org_a)


@_STRICT_GROUP
def test_strict_add_of_a_new_user_id_with_an_email_stores_the_same_user_row_as_with_the_flag_off(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)

        def stored_email(proxy: Gateway) -> list[dict[str, JsonValue]]:
            user_id: Final = f"integration-{uuid.uuid4().hex}"
            scenario.cleanups.callback(scenario.delete_user, user_id)
            response: Final = proxy.request(
                "POST",
                "/team/member_add",
                {
                    "team_id": team,
                    "member": {"role": "user", "user_id": user_id, "user_email": f"{user_id}@example.com"},
                },
            )
            assert response.status_code == 200, response.text
            return read_rows('SELECT user_email FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,))

        assert stored_email(strict_membership_gateway) == stored_email(gateway)


@_STRICT_GROUP
def test_strict_team_admin_cannot_add_a_new_email_to_a_team_whose_roster_has_an_entry_without_a_user_id(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        write_rows(
            'UPDATE "LiteLLM_TeamTable" SET members_with_roles = members_with_roles || %s::jsonb WHERE team_id = %s',
            ('[{"role": "user", "user_id": null, "user_email": "roster-only@example.com"}]', actors.team_in_org_a),
        )
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": actors.team_in_org_a, "member": {"role": "user", "user_email": email}},
            key=actors.team_admin_key,
        )
        users: Final = read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_email = %s', (email,))
        for row in users:
            scenario.cleanups.callback(scenario.delete_user, string_value(row["user_id"]))
        assert response.status_code == 403, response.text
        assert "not a member of the organization" in response.text
        assert users == []


@_STRICT_GROUP
@pytest.mark.parametrize("endpoint", ["/team/new", "/team/member_add"])
def test_strict_team_add_treats_an_underscore_in_a_new_email_literally(
    strict_membership_gateway: Gateway, endpoint: str
) -> None:
    with strict_membership_gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        email: Final = f"integration_{uuid.uuid4().hex}@example.com"
        other: Final = scenario.user(user_role="internal_user", user_email=email.replace("_", "x"))
        member: Final[dict[str, JsonValue]] = {"role": "user", "user_email": email}
        team: Final = scenario.team(
            organization_id=organization, members_with_roles=[member] if endpoint == "/team/new" else []
        )
        if endpoint == "/team/member_add":
            _ = strict_membership_gateway.post(endpoint, {"team_id": team, "member": member})
        users: Final = read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_email = %s', (email,))
        for row in users:
            scenario.cleanups.callback(scenario.delete_user, string_value(row["user_id"]))
        assert other not in _org_member_ids(organization)
        assert other not in _team_membership_user_ids(team)
        assert len(users) == 1
        assert string_value(users[0]["user_id"]) in _org_member_ids(organization)
        assert string_value(users[0]["user_id"]) in _team_membership_user_ids(team)


@_STRICT_GROUP
@pytest.mark.parametrize(("mixed_case", "two_teams"), [(False, False), (True, False), (True, True)])
def test_strict_concurrent_adds_of_one_new_email_create_one_user_on_the_team_and_in_the_organization(
    gateway: Gateway, strict_membership_gateway: Gateway, mixed_case: bool, two_teams: bool
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        other_team: Final = scenario.team(organization_id=organization) if two_teams else team
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"

        def add(team_id: str, address: str) -> httpx.Response:
            return strict_membership_gateway.request(
                "POST", "/team/member_add", {"team_id": team_id, "member": {"role": "user", "user_email": address}}
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            with psycopg.connect(os.environ["DATABASE_URL"]) as barrier:
                _ = barrier.execute('LOCK TABLE "LiteLLM_UserTable" IN SHARE MODE')
                requests: Final = (
                    pool.submit(add, team, email),
                    pool.submit(add, other_team, email.upper() if mixed_case else email),
                )
                _ = eventually(
                    lambda: read_rows(
                        "WITH RECURSIVE waiting(pid) AS (SELECT %s::int UNION "
                        "SELECT a.pid FROM pg_stat_activity a JOIN waiting w ON w.pid = ANY(pg_blocking_pids(a.pid))) "
                        "SELECT pid FROM waiting",
                        (str(barrier.info.backend_pid),),
                    ),
                    lambda rows: len(rows) >= 3,
                )
            responses: Final = tuple(request.result() for request in requests)
        users: Final = read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE lower(user_email) = %s', (email,))
        for row in users:
            scenario.cleanups.callback(scenario.delete_user, string_value(row["user_id"]))
        assert len(users) == 1, users
        assert all(response.status_code == 200 for response in responses), [r.text for r in responses]
        user_id: Final = string_value(users[0]["user_id"])
        assert user_id in _org_member_ids(organization)
        assert user_id in _team_membership_user_ids(team)
        assert user_id in _team_membership_user_ids(other_team)
        creations: Final = held(
            lambda: read_rows(
                """SELECT id FROM "LiteLLM_AuditLog" WHERE object_id = %s AND action = 'created'""", (user_id,)
            ),
            lambda rows: len(rows) == 1,
            holding=0.5,
        )
        assert len(creations) == 1, creations


@_STRICT_GROUP
def test_strict_add_of_a_new_email_with_spaces_around_it_adds_one_user_to_both(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        response: Final = strict_membership_gateway.request(
            "POST", "/team/member_add", {"team_id": team, "member": {"role": "user", "user_email": f" {email} "}}
        )
        users: Final = read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE trim(user_email) = %s', (email,))
        for row in users:
            scenario.cleanups.callback(scenario.delete_user, string_value(row["user_id"]))
        assert response.status_code == 200, response.text
        assert len(users) == 1, users
        assert string_value(users[0]["user_id"]) in _org_member_ids(organization)
        assert string_value(users[0]["user_id"]) in _team_membership_user_ids(team)


@_STRICT_GROUP
@pytest.mark.parametrize(
    "member",
    [
        pytest.param({"user_email": ""}, id="empty_email"),
        pytest.param({"user_email": "   "}, id="spaces_only_email"),
        pytest.param({"user_id": "", "user_email": "nobody@example.com"}, id="empty_user_id"),
    ],
)
def test_strict_team_admin_add_of_a_member_naming_nobody_to_an_org_team_is_refused_and_adds_nobody(
    gateway: Gateway, strict_membership_gateway: Gateway, member: dict[str, JsonValue]
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        members_before: Final = _team_membership_user_ids(actors.team_in_org_a)
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": actors.team_in_org_a, "member": {"role": "user", **member}},
            key=actors.team_admin_key,
        )
        added: Final = _team_membership_user_ids(actors.team_in_org_a) - members_before
        for user_id in added:
            scenario.cleanups.callback(scenario.delete_user, user_id)
        assert response.status_code == 400, response.text
        assert "user_email that is not blank" in response.text
        assert added == set()


@_STRICT_GROUP
def test_strict_new_org_team_listing_a_blank_email_is_refused_and_creates_no_team(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        alias: Final = f"integration-{uuid.uuid4().hex}"
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/new",
            {
                "team_alias": alias,
                "organization_id": organization,
                "members_with_roles": [{"role": "user", "user_email": "   "}],
            },
        )
        teams: Final = read_rows('SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_alias = %s', (alias,))
        for row in teams:
            scenario.cleanups.callback(scenario.delete_team, string_value(row["team_id"]))
            for user_id in _team_membership_user_ids(string_value(row["team_id"])) - {"default_user_id"}:
                scenario.cleanups.callback(scenario.delete_user, user_id)
        assert response.status_code == 400, response.text
        assert "user_email that is not blank" in response.text
        assert teams == []


@_STRICT_GROUP
@pytest.mark.parametrize("caller", ["proxy_admin", "org_admin"])
def test_strict_add_of_an_org_member_by_their_email_with_spaces_around_it_puts_them_on_the_team(
    gateway: Gateway, strict_membership_gateway: Gateway, caller: str
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        org_member: Final = scenario.user(user_role="internal_user", user_email=email)
        gateway.post(
            "/organization/member_add",
            {"organization_id": actors.org_a, "member": {"role": "internal_user", "user_id": org_member}},
        )
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": actors.team_in_org_a, "member": {"role": "user", "user_email": f" {email} "}},
            key=actors.org_admin_a_key if caller == "org_admin" else None,
        )
        users: Final = read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE trim(user_email) = %s', (email,))
        for row in users:
            if row["user_id"] != org_member:
                scenario.cleanups.callback(scenario.delete_user, string_value(row["user_id"]))
        assert response.status_code == 200, response.text
        assert users == [{"user_id": org_member}]
        assert org_member in _team_membership_user_ids(actors.team_in_org_a)


@_STRICT_GROUP
def test_strict_refused_member_list_naming_another_orgs_member_by_a_spaced_email_adds_nobody(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        member_of_org_b: Final = scenario.user(user_role="internal_user", user_email=email)
        gateway.post(
            "/organization/member_add",
            {"organization_id": actors.org_b, "member": {"role": "internal_user", "user_id": member_of_org_b}},
        )
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {
                "team_id": actors.team_in_org_a,
                "member": [
                    {"role": "user", "user_id": actors.newcomer},
                    {"role": "user", "user_email": f" {email} "},
                ],
            },
            key=actors.org_admin_a_key,
        )
        assert response.status_code == 403, response.text
        assert "organization you do not administer" in response.text
        assert _org_member_ids(actors.org_a).isdisjoint({actors.newcomer, member_of_org_b})
        assert _team_membership_user_ids(actors.team_in_org_a).isdisjoint({actors.newcomer, member_of_org_b})


@_STRICT_GROUP
def test_strict_proxy_admin_can_add_another_orgs_member_to_an_organization(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        actors: Final = _seed_org_team_actors(scenario)
        response: Final = strict_membership_gateway.request(
            "POST",
            "/organization/member_add",
            {
                "organization_id": actors.org_a,
                "member": {"role": "internal_user", "user_id": actors.member_of_org_b},
            },
        )
        assert response.status_code == 200, response.text
        assert actors.member_of_org_b in _org_member_ids(actors.org_a)


@_STRICT_GROUP
def test_strict_add_of_a_user_id_sent_with_another_users_spaced_email_leaves_that_user_addable(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        email_owner: Final = scenario.user(user_role="internal_user", user_email=email)
        other_user: Final = scenario.user(user_role="internal_user")
        first: Final = strict_membership_gateway.request(
            "POST",
            "/team/member_add",
            {"team_id": team, "member": {"role": "user", "user_id": other_user, "user_email": f" {email} "}},
        )
        second: Final = strict_membership_gateway.request(
            "POST", "/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": email_owner}}
        )
        assert first.status_code == 200, first.text
        assert second.status_code == 200, second.text
        assert {other_user, email_owner} <= _team_membership_user_ids(team)


@_STRICT_GROUP
@pytest.mark.parametrize("sent_letter_case", ["as_stored", "upper"])
def test_strict_bulk_member_add_by_a_spaced_email_reports_the_user_it_added(
    gateway: Gateway, strict_membership_gateway: Gateway, sent_letter_case: str
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        existing_user: Final = scenario.user(user_role="internal_user", user_email=email)
        sent_email: Final = email.upper() if sent_letter_case == "upper" else email
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/bulk_member_add",
            {"team_id": team, "members": [{"role": "user", "user_email": f" {sent_email} "}]},
        )
        assert response.status_code == 200, response.text
        row: Final = object_value(response.json()["results"][0])
        assert object_value(row["updated_user"])["user_id"] == existing_user, row
        assert object_value(row["updated_team_membership"])["user_id"] == existing_user, row
        assert existing_user in _team_membership_user_ids(team)


@_STRICT_GROUP
def test_strict_bulk_member_add_listing_a_user_by_id_and_by_a_spaced_email_in_another_letter_case_reports_it_twice(
    gateway: Gateway, strict_membership_gateway: Gateway
) -> None:
    with gateway.scenario() as scenario:
        organization: Final = scenario.organization()
        team: Final = scenario.team(organization_id=organization)
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        existing_user: Final = scenario.user(user_role="internal_user", user_email=email)
        response: Final = strict_membership_gateway.request(
            "POST",
            "/team/bulk_member_add",
            {
                "team_id": team,
                "members": [
                    {"role": "user", "user_id": existing_user},
                    {"role": "user", "user_email": f" {email.upper()} "},
                ],
            },
        )
        assert response.status_code == 200, response.text
        rows: Final = [object_value(row) for row in response.json()["results"]]
        assert [object_value(row["updated_user"])["user_id"] for row in rows] == [existing_user, existing_user], rows
        assert existing_user in _team_membership_user_ids(team)


@_STRICT_GROUP
@pytest.mark.parametrize("flag", ["on", "off"])
def test_strict_bulk_member_add_to_a_team_with_no_organization_names_no_user_for_a_skipped_spaced_email(
    gateway: Gateway, strict_membership_gateway: Gateway, flag: str
) -> None:
    proxy: Final = strict_membership_gateway if flag == "on" else gateway
    with gateway.scenario() as scenario:
        team: Final = scenario.team()
        email: Final = f"integration-{uuid.uuid4().hex}@example.com"
        email_owner: Final = scenario.user(user_role="internal_user", user_email=email)
        other_user: Final = scenario.user(user_role="internal_user")
        seeded: Final = proxy.request(
            "POST",
            "/team/member_add",
            {"team_id": team, "member": {"role": "user", "user_id": other_user, "user_email": f" {email} "}},
        )
        response: Final = proxy.request(
            "POST",
            "/team/bulk_member_add",
            {
                "team_id": team,
                "members": [{"role": "user", "user_email": email}, {"role": "user", "user_email": f" {email} "}],
            },
        )
        assert seeded.status_code == 200, seeded.text
        assert response.status_code == 200, response.text
        rows: Final = [object_value(row) for row in response.json()["results"]]
        assert object_value(rows[0]["updated_user"])["user_id"] == email_owner, rows
        assert rows[1]["updated_user"] is None, rows
        assert {other_user, email_owner} <= _team_membership_user_ids(team)


def test_strict_flag_off_bulk_create_keeps_the_team_when_the_org_add_fails(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        standalone_team: Final = scenario.team()
        user_id: Final = f"integration-{uuid.uuid4().hex}"
        scenario.cleanups.callback(scenario.delete_user, user_id)
        response: Final = gateway.request(
            "POST",
            "/management/v1/users/bulk",
            {
                "users": [
                    {
                        "user_id": user_id,
                        "user_role": "internal_user",
                        "auto_create_key": False,
                        "teams": [standalone_team],
                        "organizations": [f"org-does-not-exist-{uuid.uuid4().hex}"],
                    }
                ]
            },
        )
        assert response.status_code == 200, response.text
        result: Final = object_value(response.json()["data"][0])
        assert "Failed to add user to organizations" in string_value(result.get("error") or ""), result
        assert user_id in _team_membership_user_ids(standalone_team)


def test_strict_flag_off_bulk_create_key_keeps_its_team_when_the_org_add_fails(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        standalone_team: Final = scenario.team()
        user_id: Final = f"integration-{uuid.uuid4().hex}"
        scenario.cleanups.callback(scenario.delete_user, user_id)
        response: Final = gateway.request(
            "POST",
            "/management/v1/users/bulk",
            {
                "users": [
                    {
                        "user_id": user_id,
                        "user_role": "internal_user",
                        "auto_create_key": True,
                        "team_id": standalone_team,
                        "organizations": [f"org-does-not-exist-{uuid.uuid4().hex}"],
                    }
                ]
            },
        )
        assert response.status_code == 200, response.text
        result: Final = object_value(response.json()["data"][0])
        assert user_id in _team_membership_user_ids(standalone_team)
        key_rows: Final = read_rows(
            'SELECT team_id FROM "LiteLLM_VerificationToken" WHERE token = %s',
            (sha256(string_value(result["key"]).encode()).hexdigest(),),
        )
        assert key_rows == [{"team_id": standalone_team}]
