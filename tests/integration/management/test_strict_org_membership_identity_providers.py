"""With ``general_settings.strict_organization_membership`` on, a user a JWT, a SCIM group push or an LDAP sync puts on
an organization's team is made a member of that organization first. With it off the organization is left alone."""

import json
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import jwt
import psycopg
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway, Scenario, eventually, string_value
from integration._support.ldap_directory import GROUP_BASE, PEOPLE_BASE, Directory, ldap_directory
from integration._support.process import OwnedState, owned_proxy
from integration._support.scim import TAKE_TEAM_LOCK_SQL, add_to_group, replace_group
from integration._support.wire import Reply, Request, wire_server
from psycopg import sql
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

_KEY_ID: Final = "integration-strict-org-signing-key"
_LDAP_TICK_SECONDS: Final = 150
_SESSIONS_WAITING_FOR_A_LOCK_SQL: Final = """
SELECT count(*)::text AS waiting FROM pg_stat_activity
WHERE datname = current_database() AND wait_event_type = 'Lock'
"""


@dataclass(frozen=True, slots=True)
class _Identities:
    gateway: Gateway
    directory: Directory
    signing_key: rsa.RSAPrivateKey
    strict: bool

    def token(self, subject: str, team: str) -> str:
        now: Final = int(time.time())
        return jwt.encode(
            {"sub": subject, "team_id": team, "iat": now, "exp": now + 300},
            self.signing_key,
            algorithm="RS256",
            headers={"kid": _KEY_ID},
        )


def _config(directory: Directory, strict: bool, path: Path) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["general_settings"] = {
        **config["general_settings"],
        **({"strict_organization_membership": True} if strict else {}),
        "disable_auto_add_proxy_admin_to_teams": True,
        "enable_jwt_auth": True,
        "litellm_jwtauth": {"user_id_jwt_field": "sub", "user_id_upsert": True, "team_id_jwt_field": "team_id"},
        "ldap_sync": {
            "enabled": True,
            "server_url": directory.url,
            "ca_cert_path": str(directory.ca_cert),
            "group_search_base": GROUP_BASE,
            "group_filter": "(cn=*)",
            "user_search_base": PEOPLE_BASE,
            "user_match_attribute": "uid",
            "litellm_match_field": "user_id",
            "schedule": "* * * * *",
        },
    }
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module", params=[True, False], ids=["strict", "flag-off"])
def identities(
    request: pytest.FixtureRequest, session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[_Identities]:
    strict: Final = request.param is True
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = {**json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key())), "kid": _KEY_ID}
    jwks_reply: Final = Reply(body=json.dumps({"keys": [public_jwk]}).encode())

    def respond(_: Request) -> Reply:
        return jwks_reply

    path: Final = tmp_path_factory.mktemp("strict-org-identity-providers")
    with (
        ldap_directory(path) as directory,
        wire_server(respond) as jwks,
        owned_proxy(
            session_gateway,
            path,
            {"JWT_PUBLIC_KEY_URL": jwks.url},
            config=_config(directory, strict, path / "identity-providers.yaml"),
            state=OwnedState.PRIVATE,
        ) as owned,
    ):
        yield _Identities(owned, directory, signing_key, strict)


@dataclass(frozen=True, slots=True)
class _OrgTeam:
    organization: str
    team: str
    newcomer: str
    member_of_another_org: str
    org_admin_with_a_budget: str
    budget: str

    @property
    def users(self) -> tuple[str, str, str]:
        return (self.newcomer, self.member_of_another_org, self.org_admin_with_a_budget)

    def expected_organization_members(self, strict: bool) -> dict[str, tuple[str, str | None]]:
        kept: Final = {self.org_admin_with_a_budget: ("org_admin", self.budget)}
        added: Final = dict.fromkeys((self.newcomer, self.member_of_another_org), ("internal_user", None))
        return {**kept, **added} if strict else kept


def _org_team(scenario: Scenario) -> _OrgTeam:
    organization: Final = scenario.organization()
    other: Final = scenario.organization()
    org_admin: Final = scenario.user(user_role="internal_user")
    scenario.gateway.post(
        "/organization/member_add",
        {
            "organization_id": organization,
            "member": {"role": "org_admin", "user_id": org_admin},
            "max_budget_in_organization": 7.5,
        },
    )
    members: Final = _organization_members(scenario.gateway, organization)
    _, budget = members[org_admin]
    assert budget is not None, members
    return _OrgTeam(
        organization=organization,
        team=scenario.team(organization_id=organization),
        newcomer=scenario.user(user_role="internal_user"),
        member_of_another_org=scenario.org_member(other, "internal_user"),
        org_admin_with_a_budget=org_admin,
        budget=budget,
    )


def _optional_string(value: JsonValue) -> str | None:
    return None if value is None else string_value(value)


def _organization_members(gateway: Gateway, organization: str) -> dict[str, tuple[str, str | None]]:
    rows: Final = gateway.rows(
        'SELECT user_id, user_role, budget_id FROM "LiteLLM_OrganizationMembership" WHERE organization_id = %s',
        (organization,),
    )
    return {
        string_value(row["user_id"]): (string_value(row["user_role"]), _optional_string(row["budget_id"]))
        for row in rows
    }


def _team_membership_rows(gateway: Gateway, team: str) -> frozenset[str]:
    rows: Final = gateway.rows('SELECT user_id FROM "LiteLLM_TeamMembership" WHERE team_id = %s', (team,))
    return frozenset(string_value(row["user_id"]) for row in rows)


def _team_members(gateway: Gateway, team: str) -> frozenset[str]:
    """The users the roster, the membership table and the users' own rows all agree are on the team."""
    roster: Final = gateway.rows(
        "SELECT member->>'user_id' AS user_id FROM \"LiteLLM_TeamTable\" "
        "CROSS JOIN LATERAL jsonb_array_elements(members_with_roles::jsonb) AS member WHERE team_id = %s",
        (team,),
    )
    users: Final = gateway.rows('SELECT user_id FROM "LiteLLM_UserTable" WHERE %s = ANY(teams)', (team,))
    listed: Final = frozenset(string_value(row["user_id"]) for row in roster)
    assert _team_membership_rows(gateway, team) == listed
    assert frozenset(string_value(row["user_id"]) for row in users) == listed
    return listed


@contextmanager
def _refusing_organization_membership(gateway: Gateway, user_id: str) -> Iterator[None]:
    assert gateway.database_url is not None
    name: Final = sql.Identifier(f"integration_refuse_org_membership_{uuid.uuid4().hex}")
    with psycopg.connect(gateway.database_url, autocommit=True) as connection:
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


def _push(gateway: Gateway, method: str, seeded: _OrgTeam) -> httpx.Response:
    push: Final = replace_group if method == "PUT" else add_to_group
    return push(gateway, seeded.team, seeded.users)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_a_scim_group_push_makes_the_members_it_adds_members_of_the_teams_organization(
    identities: _Identities, method: str
) -> None:
    gateway: Final = identities.gateway
    with gateway.scenario() as scenario:
        seeded: Final = _org_team(scenario)

        response: Final = _push(gateway, method, seeded)

        assert response.status_code == 200, response.text
        assert _team_members(gateway, seeded.team) == frozenset(seeded.users)
        assert _organization_members(gateway, seeded.organization) == seeded.expected_organization_members(
            identities.strict
        )


@pytest.mark.timeout(300)
def test_a_scim_group_push_whose_organization_membership_fails_changes_no_roster_and_lands_when_sent_again(
    identities: _Identities,
) -> None:
    gateway: Final = identities.gateway
    with gateway.scenario() as scenario:
        seeded: Final = _org_team(scenario)
        members_before: Final = _organization_members(gateway, seeded.organization)
        with _refusing_organization_membership(gateway, seeded.member_of_another_org):
            refused: Final = _push(gateway, "PUT", seeded)

        if identities.strict:
            assert refused.status_code == 500, refused.text
            assert _team_members(gateway, seeded.team) == frozenset()
            assert _organization_members(gateway, seeded.organization) == members_before
        else:
            assert refused.status_code == 200, refused.text

        resent: Final = _push(gateway, "PUT", seeded)

        assert resent.status_code == 200, resent.text
        assert _team_members(gateway, seeded.team) == frozenset(seeded.users)
        assert _organization_members(gateway, seeded.organization) == seeded.expected_organization_members(
            identities.strict
        )


@pytest.mark.timeout(300)
@pytest.mark.parametrize("resource", ["Groups", "Users"])
def test_a_scim_write_that_gives_a_listed_member_their_team_back_makes_them_an_organization_member(
    identities: _Identities, resource: str
) -> None:
    gateway: Final = identities.gateway
    assert gateway.database_url is not None
    with gateway.scenario() as scenario:
        seeded: Final = _org_team(scenario)
        assert _push(gateway, "PUT", seeded).status_code == 200
        with psycopg.connect(gateway.database_url, autocommit=True) as connection:
            _ = connection.execute(
                'DELETE FROM "LiteLLM_OrganizationMembership" WHERE user_id = %s AND organization_id = %s',
                (seeded.newcomer, seeded.organization),
            )
            _ = connection.execute(
                'UPDATE "LiteLLM_UserTable" SET teams = %s WHERE user_id = %s', ([], seeded.newcomer)
            )

        response: Final = (
            _push(gateway, "PUT", seeded)
            if resource == "Groups"
            else gateway.request(
                "PATCH",
                f"/scim/v2/Users/{seeded.newcomer}",
                {
                    "schemas": ["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
                    "Operations": [{"op": "add", "path": "groups", "value": [{"value": seeded.team}]}],
                },
            )
        )

        assert response.status_code == 200, response.text
        assert _team_members(gateway, seeded.team) == frozenset(seeded.users)
        assert _organization_members(gateway, seeded.organization) == seeded.expected_organization_members(
            identities.strict
        )


@pytest.mark.timeout(300)
def test_a_jwt_request_makes_the_user_it_puts_on_a_team_a_member_of_the_teams_organization(
    identities: _Identities,
) -> None:
    gateway: Final = identities.gateway
    with gateway.scenario() as scenario:
        seeded: Final = _org_team(scenario)
        provisioned: Final = f"integration-jwt-{uuid.uuid4().hex}"
        model: Final = scenario.model()
        gateway.post("/team/update", {"team_id": seeded.team, "models": [model]})
        scenario.cleanups.callback(scenario.delete_user, provisioned)

        for subject in (*seeded.users, provisioned, provisioned):
            gateway.chat(model, key=identities.token(subject, seeded.team))

        assert _team_members(gateway, seeded.team) == frozenset((*seeded.users, provisioned))
        assert _organization_members(gateway, seeded.organization) == {
            **seeded.expected_organization_members(identities.strict),
            **({provisioned: ("internal_user", None)} if identities.strict else {}),
        }


@pytest.mark.timeout(300)
def test_a_jwt_request_whose_organization_membership_fails_stays_off_the_team_until_the_next_request(
    identities: _Identities,
) -> None:
    gateway: Final = identities.gateway
    with gateway.scenario() as scenario:
        seeded: Final = _org_team(scenario)
        model: Final = scenario.model()
        gateway.post("/team/update", {"team_id": seeded.team, "models": [model]})
        token: Final = identities.token(seeded.newcomer, seeded.team)
        request: Final[dict[str, JsonValue]] = {
            "model": model,
            "messages": [{"role": "user", "content": "strict organization control"}],
        }
        with _refusing_organization_membership(gateway, seeded.newcomer):
            refused: Final = gateway.request("POST", "/v1/chat/completions", request, key=token)

        if identities.strict:
            assert refused.status_code >= 400, refused.text
            assert _team_members(gateway, seeded.team) == frozenset()
        else:
            assert refused.status_code == 200, refused.text

        assert gateway.request("POST", "/v1/chat/completions", request, key=token).status_code == 200
        assert _team_members(gateway, seeded.team) == frozenset((seeded.newcomer,))
        assert (seeded.newcomer in _organization_members(gateway, seeded.organization)) is identities.strict


def _team_organization(gateway: Gateway, team: str) -> str:
    rows: Final = gateway.rows('SELECT organization_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team,))
    return string_value(rows[0]["organization_id"])


def _waiting_sessions(gateway: Gateway) -> int:
    return int(string_value(gateway.rows(_SESSIONS_WAITING_FOR_A_LOCK_SQL, ())[0]["waiting"]))


@pytest.mark.timeout(300)
def test_an_organization_add_during_a_group_push_for_the_same_user_leaves_both_of_them_done(
    identities: _Identities,
) -> None:
    gateway: Final = identities.gateway
    assert gateway.database_url is not None
    with gateway.scenario() as scenario, ThreadPoolExecutor(max_workers=2) as pool:
        seeded: Final = _org_team(scenario)
        with psycopg.connect(gateway.database_url) as holder:
            _ = holder.execute(
                'INSERT INTO "LiteLLM_TeamMembership" (user_id, team_id) VALUES (%s, %s)',
                (seeded.newcomer, seeded.team),
            )
            pushing: Final = pool.submit(replace_group, gateway, seeded.team, (seeded.newcomer,))
            _ = eventually(lambda: _waiting_sessions(gateway), lambda waiting: waiting >= 1, seconds=30)
            adding: Final = pool.submit(
                gateway.request,
                "POST",
                "/organization/member_add",
                {
                    "organization_id": seeded.organization,
                    "member": {"role": "org_admin", "user_id": seeded.newcomer},
                },
            )
            _ = eventually(
                lambda: adding.done() or _waiting_sessions(gateway) >= 2, lambda settled: settled, seconds=30
            )
            holder.rollback()

        assert (pushing.result().status_code, adding.result().status_code) == (200, 200), pushing.result().text
        assert _team_members(gateway, seeded.team) == frozenset((seeded.newcomer,))
        assert _organization_members(gateway, seeded.organization)[seeded.newcomer] == ("org_admin", None)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("first", ["add", "move"])
@pytest.mark.parametrize("route", ["scim", "jwt"])
def test_a_user_added_while_a_team_update_moves_the_team_joins_the_organization_it_moves_to(
    identities: _Identities, route: str, first: str
) -> None:
    gateway: Final = identities.gateway
    assert gateway.database_url is not None
    with gateway.scenario() as scenario, ThreadPoolExecutor(max_workers=2) as pool:
        destination: Final = scenario.organization()
        seeded: Final = _org_team(scenario)
        model: Final = scenario.model()
        gateway.post("/team/update", {"team_id": seeded.team, "models": [model]})
        chat: Final[dict[str, JsonValue]] = {
            "model": model,
            "messages": [{"role": "user", "content": "strict organization control"}],
        }
        token: Final = identities.token(seeded.newcomer, seeded.team)

        def add() -> httpx.Response:
            if route == "scim":
                return replace_group(gateway, seeded.team, (seeded.newcomer,))
            return gateway.request("POST", "/v1/chat/completions", chat, key=token)

        def move() -> httpx.Response:
            return gateway.request("POST", "/team/update", {"team_id": seeded.team, "organization_id": destination})

        with psycopg.connect(gateway.database_url) as holder:
            _ = holder.execute(TAKE_TEAM_LOCK_SQL, (seeded.team,))
            leading: Final = pool.submit(add if first == "add" else move)
            _ = eventually(
                lambda: leading.done() or _waiting_sessions(gateway) >= 1, lambda settled: settled, seconds=30
            )
            trailing: Final = pool.submit(move if first == "add" else add)
            _ = eventually(
                lambda: leading.done() + trailing.done() + _waiting_sessions(gateway) >= 2,
                lambda settled: settled,
                seconds=30,
            )
            # Both moves wait for the team's lock, a strict one before it saves the team and any other one after
            assert _team_organization(gateway, seeded.team) == (
                seeded.organization if identities.strict else destination
            )
            holder.rollback()

        assert leading.result().status_code == 200, leading.result().text
        assert trailing.result().status_code == 200, trailing.result().text
        assert _team_organization(gateway, seeded.team) == destination
        assert _team_members(gateway, seeded.team) == frozenset((seeded.newcomer,))
        assert _organization_members(gateway, destination) == (
            {seeded.newcomer: ("internal_user", None)} if identities.strict else {}
        )
        joined_before_the_move: Final = identities.strict and first == "add"
        assert (seeded.newcomer in _organization_members(gateway, seeded.organization)) is joined_before_the_move


def _waits_for(gateway: Gateway, blocker: int) -> bool:
    waiting: Final = gateway.rows(
        "SELECT count(*)::text AS waiting FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))", (blocker,)
    )
    return string_value(waiting[0]["waiting"]) != "0"


@pytest.mark.timeout(300)
@pytest.mark.parametrize("route", ["scim", "jwt"])
def test_a_team_add_finishes_while_a_members_organization_spend_is_still_being_saved(
    identities: _Identities, route: str
) -> None:
    """The spend ledger updates organization memberships before user rows, which these writes have locked by the time
    they add memberships, so one that waited here for a member's row would deadlock with it."""
    gateway: Final = identities.gateway
    assert gateway.database_url is not None
    with gateway.scenario() as scenario, ThreadPoolExecutor(max_workers=1) as pool:
        seeded: Final = _org_team(scenario)
        member: Final = seeded.org_admin_with_a_budget
        model: Final = scenario.model()
        gateway.post("/team/update", {"team_id": seeded.team, "models": [model]})
        chat: Final[dict[str, JsonValue]] = {
            "model": model,
            "messages": [{"role": "user", "content": "strict organization control"}],
        }
        token: Final = identities.token(member, seeded.team)

        def add() -> httpx.Response:
            if route == "scim":
                return replace_group(gateway, seeded.team, (member,))
            return gateway.request("POST", "/v1/chat/completions", chat, key=token)

        with psycopg.connect(gateway.database_url) as ledger:
            _ = ledger.execute(
                'UPDATE "LiteLLM_OrganizationMembership" SET spend = spend + 1 '
                "WHERE user_id = %s AND organization_id = %s",
                (member, seeded.organization),
            )
            adding: Final = pool.submit(add)
            _ = eventually(
                lambda: adding.done() or _waits_for(gateway, ledger.info.backend_pid),
                lambda settled: settled,
                seconds=60,
            )
            finished_first: Final = adding.done()
            ledger.rollback()

        assert finished_first, "the add waited for the member's organization spend"
        assert adding.result().status_code == 200, adding.result().text
        assert _team_members(gateway, seeded.team) == frozenset((member,))
        assert _organization_members(gateway, seeded.organization) == {member: ("org_admin", seeded.budget)}


@pytest.mark.timeout(400)
def test_an_ldap_sync_makes_the_members_it_adds_members_of_the_teams_organization(identities: _Identities) -> None:
    gateway: Final = identities.gateway
    with gateway.scenario() as scenario:
        seeded: Final = _org_team(scenario)
        identities.directory.groups = {seeded.team: seeded.users}
        try:
            _ = eventually(
                lambda: _team_membership_rows(gateway, seeded.team),
                lambda members: members == frozenset(seeded.users),
                seconds=_LDAP_TICK_SECONDS,
            )
        finally:
            identities.directory.groups = {}
        assert _team_members(gateway, seeded.team) == frozenset(seeded.users)
        assert _organization_members(gateway, seeded.organization) == seeded.expected_organization_members(
            identities.strict
        )
