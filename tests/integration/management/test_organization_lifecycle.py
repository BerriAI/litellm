import os
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from typing import Final, LiteralString

import httpx
import psycopg
import pytest
from integration._support.client import Gateway, eventually, object_value, string_value
from integration._support.database import read_rows, write_rows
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


def _unique_budget() -> float:
    return float(uuid.uuid4().int % 10**12 + 1)


def _budget_ids(max_budget: float) -> list[JsonValue]:
    rows: Final = read_rows(
        'SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE max_budget = %s::double precision', (str(max_budget),)
    )
    return [row["budget_id"] for row in rows]


def test_concurrent_adds_of_one_user_with_a_budget_keep_only_the_winners_budget(gateway: Gateway) -> None:
    max_budget: Final = _unique_budget()
    with gateway.scenario() as scenario:
        organization_id: Final = scenario.organization()
        user_id: Final = scenario.user(user_role="internal_user")
        member: Final[JsonValue] = {"user_id": user_id, "role": "internal_user"}

        with ThreadPoolExecutor(max_workers=CONCURRENT_CREATES) as pool:
            responses: Final = tuple(
                pool.map(
                    lambda _: _add_members(gateway, organization_id, member, max_budget),
                    range(CONCURRENT_CREATES),
                )
            )
        budget_ids: Final = _budget_ids(max_budget)
        for budget_id in budget_ids:
            scenario.cleanups.callback(scenario.delete_budget, string_value(budget_id))

        refused: Final = tuple(response for response in responses if response.status_code != 200)
        assert len(refused) == CONCURRENT_CREATES - 1, [response.text for response in responses]
        for response in refused:
            _assert_already_member(response)
        linked: Final = read_rows(
            'SELECT user_id, budget_id FROM "LiteLLM_OrganizationMembership" WHERE organization_id = %s',
            (organization_id,),
        )
        assert [row["user_id"] for row in linked] == [user_id]
        assert budget_ids == [linked[0]["budget_id"]]


@pytest.mark.parametrize(
    "conflict",
    (
        """INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id, user_role)
        VALUES (%(user_id)s, %(organization_id)s, 'org_admin')""",
        'DELETE FROM "LiteLLM_OrganizationTable" WHERE organization_id = %(organization_id)s',
    ),
    ids=("the user was added by someone else", "the organization was deleted"),
)
def test_an_add_whose_membership_is_refused_midway_leaves_no_budget(gateway: Gateway, conflict: LiteralString) -> None:
    max_budget: Final = _unique_budget()
    with gateway.scenario() as scenario, ThreadPoolExecutor(max_workers=1) as pool:
        user_id: Final = scenario.user(user_role="internal_user")
        organization: Final = gateway.post(
            "/organization/new", {"organization_alias": f"integration-{uuid.uuid4().hex}"}
        )
        organization_id: Final = string_value(organization["organization_id"])
        scenario.cleanups.callback(scenario.delete_budget, string_value(organization["budget_id"]))
        scenario.cleanups.callback(
            write_rows, 'DELETE FROM "LiteLLM_OrganizationTable" WHERE organization_id = %s', (organization_id,)
        )
        scenario.cleanups.callback(
            write_rows, 'DELETE FROM "LiteLLM_OrganizationMembership" WHERE organization_id = %s', (organization_id,)
        )

        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            holder.execute(conflict, {"user_id": user_id, "organization_id": organization_id})
            added: Final = pool.submit(
                _add_members, gateway, organization_id, {"user_id": user_id, "role": "internal_user"}, max_budget
            )
            eventually(
                lambda: read_rows(
                    "SELECT pid FROM pg_stat_activity WHERE %s::int = ANY(pg_blocking_pids(pid))",
                    (str(holder.info.backend_pid),),
                ),
                bool,
            )
        response: Final = added.result()
        leftover: Final = _budget_ids(max_budget)
        for budget_id in leftover:
            scenario.cleanups.callback(scenario.delete_budget, string_value(budget_id))

        assert response.status_code >= 400, response.text
        assert leftover == []


@pytest.mark.parametrize("already_member", (False, True), ids=("only the user", "the user and the membership"))
def test_a_new_user_another_request_creates_first_gets_one_membership_and_at_most_one_budget(
    gateway: Gateway, already_member: bool
) -> None:
    max_budget: Final = _unique_budget()
    user_id: Final = f"integration-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario, ThreadPoolExecutor(max_workers=1) as pool:
        organization_id: Final = scenario.organization()
        scenario.cleanups.callback(scenario.delete_user, user_id)

        with psycopg.connect(os.environ["DATABASE_URL"]) as first:
            first.execute(
                """INSERT INTO "LiteLLM_UserTable" (user_id, user_role, user_alias)
                   VALUES (%s, 'internal_user', 'the first request')""",
                (user_id,),
            )
            if already_member:
                first.execute(
                    """INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id, user_role)
                       VALUES (%s, %s, 'org_admin')""",
                    (user_id, organization_id),
                )
            added: Final = pool.submit(
                _add_members, gateway, organization_id, {"user_id": user_id, "role": "internal_user"}, max_budget
            )
            eventually(
                lambda: read_rows(
                    "SELECT pid FROM pg_stat_activity WHERE %s::int = ANY(pg_blocking_pids(pid))",
                    (str(first.info.backend_pid),),
                ),
                bool,
            )
        response: Final = added.result()
        budget_ids: Final = _budget_ids(max_budget)
        for budget_id in budget_ids:
            scenario.cleanups.callback(scenario.delete_budget, string_value(budget_id))
        saved: Final = read_rows(
            """SELECT u.user_alias, m.user_role, m.budget_id FROM "LiteLLM_OrganizationMembership" m
               JOIN "LiteLLM_UserTable" u USING (user_id) WHERE m.organization_id = %s""",
            (organization_id,),
        )

        if already_member:
            _assert_already_member(response)
            assert budget_ids == []
            assert saved == [{"user_alias": "the first request", "user_role": "org_admin", "budget_id": None}]
        else:
            assert response.status_code == 200, response.text
            assert len(budget_ids) == 1
            assert saved == [
                {"user_alias": "the first request", "user_role": "internal_user", "budget_id": budget_ids[0]}
            ]


@contextmanager
def _refusing(table: str, column: str, value: str | float) -> Iterator[None]:
    """Postgres refuses to save the one row of this table that holds the value"""
    constraint: Final = sql.Identifier(f"refuse_{uuid.uuid4().hex}")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(
            sql.SQL("ALTER TABLE {} ADD CONSTRAINT {} CHECK ({} <> {}) NOT VALID").format(
                sql.Identifier(table), constraint, sql.Identifier(column), sql.Literal(value)
            )
        )
        try:
            yield
        finally:
            admin.execute(sql.SQL("ALTER TABLE {} DROP CONSTRAINT {}").format(sql.Identifier(table), constraint))


@pytest.mark.parametrize("refused", ("budget", "user", "membership"))
def test_a_new_member_who_cannot_be_saved_leaves_nothing_behind_and_can_be_added_again(
    gateway: Gateway, refused: str
) -> None:
    max_budget: Final = _unique_budget()
    user_id: Final = f"integration-{uuid.uuid4().hex}"
    refusal: Final = {
        "budget": ("LiteLLM_BudgetTable", "max_budget", max_budget),
        "user": ("LiteLLM_UserTable", "user_id", user_id),
        "membership": ("LiteLLM_OrganizationMembership", "user_id", user_id),
    }[refused]
    with gateway.scenario() as scenario:
        organization_id: Final = scenario.organization()
        with _refusing(*refusal):
            response: Final = _add_members(
                gateway, organization_id, {"user_id": user_id, "role": "internal_user"}, max_budget
            )
        leftover: Final = _budget_ids(max_budget)
        users: Final = read_rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,))
        retried: Final = _add_members(
            gateway, organization_id, {"user_id": user_id, "role": "internal_user"}, max_budget
        )
        for budget_id in _budget_ids(max_budget):
            scenario.cleanups.callback(scenario.delete_budget, string_value(budget_id))
        scenario.cleanups.callback(scenario.delete_user, user_id)

        assert response.status_code >= 500, response.text
        assert (leftover, users) == ([], [])
        assert retried.status_code == 200, retried.text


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
